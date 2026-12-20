import logging
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.fast.ray.test_train_actor import _ActorWithoutReloadSupport, _FakeCuda, _FakeNvml

from miles.backends.fsdp_utils.arguments import build_fsdp_parser
from miles.backends.megatron_utils.megatron_config import (
    compute_trainer_args,
    get_megatron_arg_parser,
    resolve_megatron_config,
)
from miles.ray import train_actor
from miles.ray.specs.train import compute_trainer_env_vars
from miles.ray.train_actor import _available_host_cpus, _cgroup_cpu_quota, resolve_trainer_cpu_threads
from miles.utils.arguments import get_miles_extra_args_provider, miles_validate_args, parse_train_env_vars
from miles.utils.init_once import InitOnce
from miles.utils.workers.worker_spec import WorkerLaunchContext


def _make_actor() -> _ActorWithoutReloadSupport:
    actor = _ActorWithoutReloadSupport.__new__(_ActorWithoutReloadSupport)
    actor._init_once = InitOnce("TrainRayActor")
    actor._heartbeat = SimpleNamespace(bump=lambda: None)
    return actor


def _patch_common_init(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rank: int = 0,
    world_size: int = 4,
    device_type: str = "cuda",
    nvml_numa_affinity: bool = False,
    current_threads: int = 1,
    cgroup_root: Path | None = None,
) -> list[int]:
    recorded_threads: list[int] = []
    monkeypatch.setattr(
        train_actor,
        "current_platform",
        SimpleNamespace(
            bind_device_before_process_group=lambda _rank: None,
            bind_device_after_process_group=lambda: None,
            nvml_numa_affinity=nvml_numa_affinity,
            device_type=device_type,
        ),
    )
    monkeypatch.setattr(train_actor.dist, "init_process_group", lambda **_kwargs: None)
    monkeypatch.setattr(train_actor, "init_gloo_group", lambda: None)
    monkeypatch.setattr(train_actor.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(train_actor.dist, "get_world_size", lambda: world_size)
    monkeypatch.setattr(train_actor.torch, "get_num_threads", lambda: current_threads)
    monkeypatch.setattr(train_actor.torch, "set_num_threads", recorded_threads.append)
    monkeypatch.setattr(
        train_actor,
        "_DEFAULT_CGROUP_ROOT",
        cgroup_root if cgroup_root is not None else Path("/nonexistent-cgroup-root"),
    )
    monkeypatch.setattr(train_actor, "rebind_env_reporting", lambda args: None)
    return recorded_threads


def _parse_cli(*extra: str, backend: str = "fsdp") -> Namespace:
    parser = get_megatron_arg_parser() if backend == "megatron" else build_fsdp_parser(get_miles_extra_args_provider())
    return parser.parse_args(["--train-backend", backend, "--rollout-batch-size", "8", "--num-rollout", "1", *extra])


class TestCgroupAndHostCpuBudget:
    def test_cgroup_v2_cpu_max_limits_available_cpus(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "cpu.max").write_text("1600000 100000\n")
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(192)), raising=False)

        assert _cgroup_cpu_quota(tmp_path) == 16
        assert _available_host_cpus(tmp_path) == 16

    def test_cgroup_v2_unlimited_max_returns_affinity(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "cpu.max").write_text("max 100000\n")
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(192)), raising=False)

        assert _cgroup_cpu_quota(tmp_path) is None
        assert _available_host_cpus(tmp_path) == 192

    def test_cgroup_v1_cfs_quota_fallback(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        v1 = tmp_path / "cpu"
        v1.mkdir()
        (v1 / "cpu.cfs_quota_us").write_text("2400000\n")
        (v1 / "cpu.cfs_period_us").write_text("100000\n")
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda _pid: set(range(192)), raising=False)

        assert _cgroup_cpu_quota(tmp_path) == 24
        assert _available_host_cpus(tmp_path) == 24

        # Unlimited cgroup v1 (-1) falls back to affinity.
        (v1 / "cpu.cfs_quota_us").write_text("-1\n")
        assert _cgroup_cpu_quota(tmp_path) is None
        assert _available_host_cpus(tmp_path) == 192

    def test_cgroup_fractional_sub_cpu_quota_floors_to_one(self, tmp_path: Path) -> None:
        (tmp_path / "cpu.max").write_text("50000 100000\n")
        assert _cgroup_cpu_quota(tmp_path) == 1


class TestResolveTrainerCpuThreads:
    def test_default_without_cpu_offload_leaves_process_threads_untouched(self) -> None:
        """Colocated GPU runs rely on Ray's 1-thread actor default unless CPU offload or explicit threads are set."""
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=False,
                train_env_vars={},
                avail_cpus=128,
                devices_on_node=8,
            )
            is None
        )

    @pytest.mark.parametrize(
        ("avail_cpus", "devices_on_node", "numa_cpus", "expected"),
        [
            (180, 4, None, 45),
            (192, 4, None, 48),
            (256, 4, None, 48),
            (224, 8, None, 28),
            (128, 8, 64, 16),
            (128, 8, 12, 12),
            (2, 8, None, 1),
        ],
    )
    def test_optimizer_cpu_offload_auto_sizes_from_host_affinity_and_node_devices(
        self, avail_cpus: int, devices_on_node: int, numa_cpus: int | None, expected: int
    ) -> None:
        """CPU offload divides available host CPUs across the node's devices and clamps to [1, 48]."""
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars={},
                avail_cpus=avail_cpus,
                devices_on_node=devices_on_node,
                numa_cpus=numa_cpus,
                current_threads=1,
            )
            == expected
        )

    def test_explicit_trainer_cpu_threads_overrides_default_and_auto_sizing(self) -> None:
        """An explicit --trainer-cpu-threads value wins whether --optimizer-cpu-offload is enabled or not."""
        for offload in (False, True):
            assert (
                resolve_trainer_cpu_threads(
                    trainer_cpu_threads=12,
                    optimizer_cpu_offload=offload,
                    train_env_vars={},
                    avail_cpus=192,
                    devices_on_node=4,
                )
                == 12
            )

    @pytest.mark.parametrize("train_env_vars", [{"OMP_NUM_THREADS": "8"}, '{"OMP_NUM_THREADS": "8"}'])
    def test_user_omp_num_threads_in_train_env_vars_is_not_overridden_by_auto_sizing(
        self, train_env_vars: dict[str, str] | str
    ) -> None:
        """Explicit OMP_NUM_THREADS in --train-env-vars (dict or JSON string) suppresses auto-sizing."""
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars=train_env_vars,
                avail_cpus=192,
                devices_on_node=4,
            )
            is None
        )

    @pytest.mark.parametrize("train_env_vars", [{"OMP_NUM_THREADS": "32"}, '{"OMP_NUM_THREADS": "32"}'])
    def test_combining_trainer_cpu_threads_and_omp_num_threads_is_rejected(
        self, train_env_vars: dict[str, str] | str
    ) -> None:
        """Passing both --trainer-cpu-threads and OMP_NUM_THREADS in --train-env-vars fails loudly."""
        with pytest.raises(ValueError, match="Cannot set both --trainer-cpu-threads and OMP_NUM_THREADS"):
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=8,
                optimizer_cpu_offload=True,
                train_env_vars=train_env_vars,
                avail_cpus=192,
                devices_on_node=4,
            )

    def test_single_worker_non_ray_pod_vs_ray_and_multi_rank_host(self) -> None:
        """Auto-sizing grows Ray 1-thread actors, shrinks oversubscribed multi-rank hosts, and does not lower non-Ray 1-worker pods."""
        # 1. Ray 1-worker actor starts at 1 thread -> grows to 48 on a 64-CPU host.
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars={},
                avail_cpus=64,
                devices_on_node=1,
                current_threads=1,
            )
            == 48
        )
        # 2. 8-rank 224-vCPU host starting at 48 threads/rank (oversubscribed) -> shrinks to 224 // 8 = 28.
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars={},
                avail_cpus=224,
                devices_on_node=8,
                current_threads=48,
            )
            == 28
        )
        # 3. Non-Ray single-worker Kubernetes pod with 64 host CPUs and torch already at 64 -> stays 64 (not lowered to 48).
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars={},
                avail_cpus=64,
                devices_on_node=1,
                current_threads=64,
            )
            is None
        )
        # 4. Single-worker pod whose torch pool exceeds its cgroup CPU quota (16) -> still clamps to 16.
        assert (
            resolve_trainer_cpu_threads(
                trainer_cpu_threads=None,
                optimizer_cpu_offload=True,
                train_env_vars={},
                avail_cpus=16,
                devices_on_node=1,
                current_threads=64,
            )
            == 16
        )


class TestTrainerCpuThreadsCliAndEnvVars:
    @pytest.mark.parametrize("backend", ["megatron", "fsdp"])
    def test_cli_threads_propagate_to_trainer_namespace(self, backend: str) -> None:
        args = _parse_cli("--trainer-cpu-threads", "24", backend=backend)
        (config,) = resolve_megatron_config(args).trainers
        assert compute_trainer_args(args, config).trainer_cpu_threads == 24
        assert _parse_cli(backend=backend).trainer_cpu_threads is None

    @pytest.mark.parametrize("bad_value", ["0", "-4"])
    def test_validation_rejects_nonpositive_threads(self, bad_value: str) -> None:
        with pytest.raises(ValueError, match="--trainer-cpu-threads must be >= 1"):
            miles_validate_args(_parse_cli("--trainer-cpu-threads", bad_value))

    @pytest.mark.parametrize("raw_json", [False, True])
    def test_validation_rejects_conflicting_thread_settings(self, raw_json: bool) -> None:
        args = _parse_cli("--trainer-cpu-threads", "8", "--train-env-vars", '{"OMP_NUM_THREADS":"4"}')
        if raw_json:
            args.train_env_vars = '{"OMP_NUM_THREADS":"4"}'
        with pytest.raises(ValueError, match="Cannot set both --trainer-cpu-threads and OMP_NUM_THREADS"):
            miles_validate_args(args)

    @pytest.mark.parametrize("value", ['["non-object"]', "3", []])
    def test_train_env_vars_requires_object(self, value) -> None:
        with pytest.raises(ValueError, match="JSON object"):
            parse_train_env_vars(value)

    @pytest.mark.parametrize(
        "threads,env,expected",
        [
            (None, {}, None),
            (20, {}, "20"),
            (None, {"OMP_NUM_THREADS": "6"}, "6"),
            (None, '{"OMP_NUM_THREADS":"6"}', "6"),
        ],
    )
    def test_render_worker_env(self, threads, env, expected) -> None:
        args = _parse_cli()
        args.trainer_cpu_threads, args.train_env_vars = threads, env
        ctx = WorkerLaunchContext(cell_index=0, worker_in_cell_index=0, gpu_ids=[0])
        rendered = compute_trainer_env_vars(args, ctx, fp8_scales="1")
        assert rendered.get("OMP_NUM_THREADS") == expected

    @pytest.mark.parametrize("env", [{"OMP_NUM_THREADS": "6"}, '{"OMP_NUM_THREADS":"6"}'])
    def test_worker_env_rejects_conflicting_overrides(self, env) -> None:
        args = _parse_cli("--trainer-cpu-threads", "20")
        args.train_env_vars = env
        ctx = WorkerLaunchContext(cell_index=0, worker_in_cell_index=0, gpu_ids=[0])
        with pytest.raises(ValueError, match="Cannot set both --trainer-cpu-threads and OMP_NUM_THREADS"):
            compute_trainer_env_vars(args, ctx, fp8_scales="1")


def _worker_args(**overrides) -> Namespace:
    return Namespace(
        **{
            "distributed_backend": "nccl",
            "distributed_timeout_minutes": 1,
            "debug_deterministic_collective": False,
            "optimizer_cpu_offload": True,
            "num_gpus_per_node": 4,
            **overrides,
        }
    )


class TestTrainRayActorCpuThreadsInit:
    @pytest.mark.parametrize("backend,device_type", [("megatron", "cuda"), ("fsdp", "cuda"), ("torchtitan", "tpu")])
    def test_auto_sizes_by_local_device_count(self, monkeypatch, caplog, backend, device_type):
        recorded = _patch_common_init(monkeypatch, world_size=16, device_type=device_type)
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda pid: set(range(180)), raising=False)
        monkeypatch.setenv("OMP_NUM_THREADS", "1")
        with caplog.at_level(logging.INFO, logger=train_actor.__name__):
            _make_actor()._init_common(args=_worker_args(train_backend=backend), role="actor")
        assert recorded == [45]
        assert "Configured PyTorch intra-op CPU threads to 45" in caplog.text

    @pytest.mark.parametrize("critic_on_cpu", [True, False])
    def test_actor_and_critic_use_their_own_offload_settings(self, monkeypatch, critic_on_cpu):
        flags = [] if critic_on_cpu else ["--no-critic-optimizer-cpu-offload"]
        args = _parse_cli(
            "--actor-num-nodes",
            "2",
            "--actor-num-gpus-per-node",
            "8",
            "--critic-num-nodes",
            "2",
            "--critic-num-gpus-per-node",
            "4",
            "--num-gpus-per-node",
            "8",
            "--advantage-estimator",
            "ppo",
            "--optimizer-cpu-offload",
            *flags,
            backend="megatron",
        )
        miles_validate_args(args)
        actor, critic = [compute_trainer_args(args, cfg) for cfg in resolve_megatron_config(args).trainers]
        recorded = _patch_common_init(monkeypatch, world_size=16)
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda pid: set(range(192)), raising=False)
        _make_actor()._init_common(args=actor, role="actor")
        assert recorded == [24]
        recorded.clear()
        _make_actor()._init_common(args=critic, role="critic")
        assert recorded == ([24] if critic_on_cpu else [])

    def test_honours_cgroup_quota(self, tmp_path, monkeypatch):
        (tmp_path / "cpu.max").write_text("1600000 100000\n")
        recorded = _patch_common_init(monkeypatch, cgroup_root=tmp_path)
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda pid: set(range(192)), raising=False)
        _make_actor()._init_common(args=_worker_args(), role="actor")
        assert recorded == [4]

    @pytest.mark.parametrize("socket_cpus,expected", [(64, 16), (10, 10)])
    def test_samples_host_before_pinning_and_respects_socket(self, monkeypatch, caplog, socket_cpus, expected):
        recorded = _patch_common_init(monkeypatch, rank=1, world_size=8, nvml_numa_affinity=True)
        affinity = set(range(128))
        cuda = _FakeCuda(visible_physical_gpus=list(range(8)))

        class SocketPinningNvml(_FakeNvml):
            def nvmlDeviceSetCpuAffinity(self, handle):
                super().nvmlDeviceSetCpuAffinity(handle)
                affinity.intersection_update(range(socket_cpus))

        monkeypatch.setitem(sys.modules, "pynvml", SocketPinningNvml())
        monkeypatch.setattr(train_actor.torch.version, "hip", None)
        monkeypatch.setattr(train_actor.torch.cuda, "current_device", lambda: 1)
        monkeypatch.setattr(train_actor.torch.cuda, "get_device_properties", cuda.get_device_properties)
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", lambda pid: affinity, raising=False)
        with caplog.at_level(logging.INFO, logger=train_actor.__name__):
            _make_actor()._init_common(args=_worker_args(num_gpus_per_node=8), role="actor")
        assert recorded == [expected]
        assert "Configured PyTorch intra-op CPU threads" not in caplog.text

    @pytest.mark.parametrize(
        "overrides,expected",
        [
            ({}, [16]),
            ({"optimizer_cpu_offload": False}, []),
            ({"trainer_cpu_threads": 12, "optimizer_cpu_offload": False}, [12]),
            ({"train_env_vars": {"OMP_NUM_THREADS": "6"}}, []),
            ({"num_gpus_per_node": 1}, []),
        ],
    )
    def test_affinity_fallback_and_worker_overrides(self, monkeypatch, overrides, expected):
        def unsupported(pid):
            raise OSError("sched_getaffinity unsupported")

        recorded = _patch_common_init(monkeypatch, current_threads=64)
        monkeypatch.setattr(train_actor.os, "sched_getaffinity", unsupported, raising=False)
        monkeypatch.setattr(train_actor.os, "cpu_count", lambda: 64)
        _make_actor()._init_common(args=_worker_args(**overrides), role="actor")
        assert recorded == expected
