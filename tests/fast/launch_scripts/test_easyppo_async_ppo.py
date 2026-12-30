"""Verify the generated async recipe and reject invalid resource budgets offline."""

import base64
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import typer
from examples.easyppo import async_ppo as _recipe
from tests.fast.launch_scripts.py_harness import import_launch_script
from tests.fast.launch_scripts.sh_harness import REPO_ROOT
from typer.testing import CliRunner


@pytest.fixture(autouse=True)
def ray_head_address(monkeypatch):
    monkeypatch.setenv("MASTER_ADDR", "10.0.0.10")
    monkeypatch.delenv("MILES_SCRIPT_EXTERNAL_RAY", raising=False)


@pytest.fixture(params=["frontiersmith", "tmax"])
def launcher(request):
    return import_launch_script(REPO_ROOT / f"examples/easyppo/run_qwen3_5_27b_async_{request.param}.py")


def _recording_backend(monkeypatch, launcher):
    class Backend:
        def __init__(self):
            self.commands = []
            self.conversions = []
            self.training = []

        def exec_command_cpu(self, command):
            self.commands.append(shlex.split(command))

        def convert_checkpoint(self, **kwargs):
            self.conversions.append(kwargs)

        def execute_train(self, **kwargs):
            self.training.append(kwargs)

    backend = Backend()
    monkeypatch.setattr(launcher.ScriptArgs, "create_backend", lambda self: backend)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    return backend


@pytest.mark.parametrize("mode", ["full_detach", "actor-summary"])
@pytest.mark.parametrize("centering", [False, True])
def test_one_step_async_recipe(launcher, monkeypatch, tmp_path, mode, centering):
    captured = {}

    class Backend:
        def execute_train(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(launcher.ScriptArgs, "create_backend", lambda self: Backend())
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    args = launcher.ScriptArgs(
        data_dir=str(tmp_path / "data with spaces"),
        output_dir=str(tmp_path / "runs"),
        critic_context_mode=mode,
        score_centering=centering,
    )
    launcher.execute(args)
    argv = shlex.split(captured["train_args"])

    def value(flag):
        assert argv.count(flag) == 1
        return argv[argv.index(flag) + 1]

    assert captured["train_script"] == "train_async.py"
    assert value("--critic-context-mode") == mode
    assert value("--lr") == "1e-06" and value("--critic-lr") == "5e-06"
    assert value("--adam-beta2") == "0.999" and value("--weight-decay") == "0.01"
    batch, oversample = "32", "35"
    assert value("--rollout-batch-size") == batch and value("--over-sampling-batch-size") == oversample
    assert value("--n-samples-per-prompt") == "16" and value("--global-batch-size") == "512"
    assert value("--terminal-max-total-tokens") == "120000"
    frontier = args.dataset == "frontiersmith"
    assert (
        value("--terminal-max-context-tokens")
        == value("--rollout-max-context-len")
        == ("131072" if frontier else "32768")
    )
    assert (
        value("--terminal-max-new-tokens") == value("--rollout-max-response-len") == ("24576" if frontier else "8192")
    )
    assert value("--terminal-summary-tokens") == ("6144" if frontier else "2048")
    assert value("--terminal-compact-threshold") == ("12000" if frontier else "24576")
    assert ("--terminal-continue-on-length" in argv) == frontier
    assert value("--max-tokens-per-gpu") == "262144"
    assert value("--tensor-model-parallel-size") == "4"
    assert int(value("--actor-num-nodes")) * int(value("--actor-num-gpus-per-node")) == 16
    assert value("--rollout-num-gpus") == "48" and value("--rollout-num-gpus-per-engine") == "4"
    assert args.num_nodes * args.num_gpus_per_node == 64
    assert (
        int(value("--actor-num-nodes")) * int(value("--actor-num-gpus-per-node")) + int(value("--rollout-num-gpus"))
        == 64
    )
    assert value("--update-weights-interval") == "1"
    assert "--offload-train" in argv
    assert value("--prompt-data") == args.train_data
    eval_config = json.loads(base64.b64decode(value("--eval-config").removeprefix("base64:")))
    eval_dataset = eval_config["datasets"][0]
    assert eval_dataset["path"] == args.validation_data
    assert eval_dataset["name"] == ("fcs" if args.dataset == "frontiersmith" else "tb21")
    assert eval_dataset["max_samples"] is None and eval_dataset["sample_seed"] == 42
    assert value("--eval-temperature") == "1.0" and value("--eval-top-p") == "1.0"
    assert value("--eval-top-k") == "-1" and value("--n-samples-per-eval-prompt") == "5"
    assert {"--no-eval-on-epoch", "--no-save-on-epoch"} <= set(argv)
    assert Path(value("--terminal-trials-dir")) == Path(args.output_dir) / args.run_id / "trials"
    assert value("--critic-num-steps-per-rollout") == "4"
    assert value("--critic-return-std-floor") == "0.075"
    assert ("--filter-truncated-in-actor-loss" in argv) == frontier
    assert value("--num-critic-only-steps") == "30"
    assert value("--num-rollout") == "200"
    assert value("--kl-coef") == "0"
    if centering:
        assert value("--loss-type") == "score_centering"
        assert value("--rollout-top-logprobs-num") == "128"
        assert value("--score-centering-is") == "tis"
        assert value("--score-centering-tis-clip") == "2.0"
        assert "--recompute-loss-function" in argv
        assert "--use-rollout-logprobs" in argv and "--sglang-enable-fp32-lm-head" in argv
        assert "--keep-old-actor" not in argv and "--eps-clip" not in argv
        assert "--use-tis" not in argv and "--skip-actor-forward-only" not in argv
    else:
        assert "--loss-type" not in argv and "--rollout-top-logprobs-num" not in argv
        assert "--use-rollout-logprobs" not in argv and "--sglang-enable-fp32-lm-head" not in argv
        assert "--keep-old-actor" in argv and value("--eps-clip") == "0.2"
        assert value("--eps-clip-high") == "0.28"
    assert not {
        "--colocate",
        "--fully-async",
        "--normalize-advantages",
        "--use-kl-loss",
        "--use-dynamic-global-batch-size",
        "--use-rollout-routing-replay",
    } & set(argv)


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_nodes": 1},
        {"rollout_num_gpus": 8},
        {"rollout_gpus_per_engine": 3},
        {"rollout_batch_size": 17, "samples_per_prompt": 12},
        {"over_sampling_batch_size": 15},
        {"samples_per_prompt": 1},
        {"critic_steps_per_rollout": 3},
        {"critic_return_std_floor": 0},
        {"eval_max_tasks": -1},
        {"eval_samples_per_prompt": 0},
        {"eval_samples_per_prompt": -1},
        {"num_critic_only_steps": 201},
        {"num_critic_only_steps": -1},
        {"critic_context_mode": "full_history"},
        {"max_tokens_per_gpu": 100},
        {"eval_interval": 0},
        {"actor_lr": 0},
        {"top_p": 0},
        {"top_k": 0},
        {"max_steps": 0},
        {"compact_threshold": 131072},
        {"weight_decay": -1},
        {"critic_weights_only": True},
        {"score_centering_candidates": 0},
        {"score_centering_is": "custom"},
        {"score_centering_tis_clip": float("inf")},
        {"score_centering_tis_clip": 0},
        {"score_centering_mis_low": 6},
        {"score_centering_mis_high": float("nan")},
        {"score_centering_chunk_size": 0},
        {"temperature": 0.7},
    ],
)
def test_invalid_recipe_fails_before_commands(launcher, overrides):
    with pytest.raises(ValueError):
        _recipe._validate(launcher.ScriptArgs(**overrides))


@pytest.mark.parametrize("nodes,train_nodes,rollout", [(8, 2, 48), (4, 1, 24)])
def test_train_rollout_resource_options(launcher, nodes, train_nodes, rollout):
    args = launcher.ScriptArgs(num_nodes=nodes, trainer_num_nodes=train_nodes)
    _recipe._validate(args)
    assert args.rollout_num_gpus == rollout
    assert args.trainer_num_nodes * args.num_gpus_per_node + rollout == nodes * args.num_gpus_per_node


@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
def test_official_score_centering_weights_reach_the_existing_loss(launcher, mode):
    args = launcher.ScriptArgs(
        score_centering_is=mode,
        score_centering_tis_clip=1.5,
        score_centering_mis_low=0.7,
        score_centering_mis_high=3.0,
    )
    _recipe._validate(args)
    argv = _recipe._algorithm_args(args)
    assert argv[argv.index("--score-centering-is") + 1] == mode
    if mode == "tis":
        assert argv[argv.index("--score-centering-tis-clip") + 1] == "1.5"
    elif mode == "mis":
        assert argv[argv.index("--score-centering-mis-low") + 1] == "0.7"
        assert argv[argv.index("--score-centering-mis-high") + 1] == "3.0"
    assert "--use-tis" not in argv


def test_prepare_selects_the_data_recipe(launcher, monkeypatch, tmp_path):
    calls = []

    class Backend:
        def exec_command_cpu(self, cmd):
            calls.append(shlex.split(cmd))

        def convert_checkpoint(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(launcher.ScriptArgs, "create_backend", lambda self: Backend())
    args = launcher.ScriptArgs(data_dir=str(tmp_path / "data"), model_dir=str(tmp_path / "models"))
    launcher.prepare(args)
    assert calls[1][:2] == ["hf", "download"]
    assert "--revision" in calls[1]
    if args.dataset == "frontiersmith":
        assert calls[2][1].endswith("make_miles_frontiersmith_data.py")
    else:
        assert calls[2][1].endswith("make_miles_terminal_data.py")
        assert "tmax" in calls[2] and "--tokenizer" in calls[2]
    assert calls[3]["megatron_model_type"] == ("qwen3.8-27B" if args.dataset == "frontiersmith" else "qwen3.5-27B")


def test_critic_warmstart_explicitly_resets_training_state(launcher):
    args = launcher.ScriptArgs(critic_load="/shared/warm-critic", critic_weights_only=True)
    _recipe._validate(args)
    argv = _recipe._checkpoint_args(args)
    assert argv[argv.index("--critic-load") + 1] == args.critic_load
    assert {"--finetune", "--no-load-optim", "--no-load-rng"} <= set(argv)


@pytest.mark.parametrize("mode", ["full_detach", "actor-summary"])
@pytest.mark.parametrize("action", ["prepare", "train", "all"])
def test_main_dispatches_real_prepare_and_async_execute(launcher, monkeypatch, mode, action):
    backend = _recording_backend(monkeypatch, launcher)
    launcher.main(action=action, critic_context_mode=mode, run_id="async-main")
    assert bool(backend.commands) == (action in ("prepare", "all"))
    assert bool(backend.conversions) == (action in ("prepare", "all"))
    assert bool(backend.training) == (action in ("train", "all"))
    if backend.training:
        assert backend.training[0]["train_script"] == "train_async.py"


def test_wrapper_and_cli_refuse_the_other_dataset(launcher, monkeypatch):
    backend = _recording_backend(monkeypatch, launcher)
    other = "tmax" if launcher.ScriptArgs().dataset == "frontiersmith" else "frontiersmith"
    with pytest.raises(ValueError, match="requires --dataset"):
        launcher.ScriptArgs(dataset=other)
    for entrypoint in (launcher.prepare, launcher.execute):
        args = launcher.ScriptArgs()
        args.dataset = other
        with pytest.raises(ValueError, match="requires --dataset"):
            entrypoint(args)
    app = typer.Typer(add_completion=False)
    app.command()(launcher.main)
    result = CliRunner().invoke(app, ["--dataset", other, "--action", "train"])
    assert result.exit_code == 2
    assert not backend.commands and not backend.conversions and not backend.training


@pytest.mark.parametrize("maximum,samples", [(0, 5), (16, 1), (7, 3)])
def test_full_and_quick_eval_controls_reach_the_async_argv(launcher, monkeypatch, maximum, samples):
    backend = _recording_backend(monkeypatch, launcher)
    launcher.execute(launcher.ScriptArgs(eval_max_tasks=maximum, eval_samples_per_prompt=samples))
    argv = shlex.split(backend.training[0]["train_args"])
    assert argv[argv.index("--n-samples-per-eval-prompt") + 1] == str(samples)
    config = json.loads(base64.b64decode(argv[argv.index("--eval-config") + 1].removeprefix("base64:")))
    assert config["datasets"][0]["max_samples"] == (maximum or None)
    assert config["datasets"][0]["name"].endswith("_quick") == bool(maximum)


def test_file_invocation_help_without_pythonpath_or_repo_cwd(launcher, tmp_path):
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment.update(NO_COLOR="1", COLUMNS="240")
    result = subprocess.run(
        [sys.executable, launcher.__file__, "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--eval-samples-per-prompt" in result.stdout and "--critic-context-mode" in result.stdout
    assert launcher.ScriptArgs().dataset in result.stdout


def test_cli_eval_sample_override_is_consumed(launcher, monkeypatch):
    backend = _recording_backend(monkeypatch, launcher)
    app = typer.Typer(add_completion=False)
    app.command()(launcher.main)
    result = CliRunner().invoke(app, ["--action", "train", "--eval-samples-per-prompt", "2"])
    assert result.exit_code == 0, result.output
    argv = shlex.split(backend.training[0]["train_args"])
    assert argv[argv.index("--n-samples-per-eval-prompt") + 1] == "2"


def test_episode_batch_divisibility_allows_prompt_groups_to_span_steps_and_ranks(launcher):
    args = launcher.ScriptArgs(
        num_nodes=8,
        trainer_num_nodes=4,
        rollout_batch_size=10,
        samples_per_prompt=16,
        critic_steps_per_rollout=4,
    )
    _recipe._validate(args)
    assert args.trainer_num_nodes * args.num_gpus_per_node // args.tensor_model_parallel_size == 8
    assert args.rollout_batch_size * args.samples_per_prompt == 160
    assert 160 // args.critic_steps_per_rollout == 40


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"rollout_batch_size": 3, "samples_per_prompt": 3, "critic_steps_per_rollout": 1}, "episode batch"),
        ({"rollout_batch_size": 4, "samples_per_prompt": 3, "critic_steps_per_rollout": 4}, "episode count.*trainer DP"),
    ],
)
def test_nondivisible_episode_batches_still_fail(launcher, overrides, message):
    with pytest.raises(ValueError, match=message):
        _recipe._validate(launcher.ScriptArgs(**overrides))


@pytest.mark.parametrize(
    "mode,arch,flash,nodes,train_nodes,trainer_gpus,rollout,eval_gpus",
    [
        ("full_detach", "blackwell", "triton", 1, 1, 4, 3, 1),
        ("full_detach", "blackwell", "triton", 2, 1, 8, 6, 2),
        ("full_detach", "blackwell", "triton", 4, 2, 8, 12, 4),
        ("full_detach", "blackwell", "triton", 8, 4, 8, 24, 8),
        ("actor-summary", "hopper", "fa3", 1, 1, 2, 5, 1),
        ("actor-summary", "hopper", "fa3", 2, 1, 6, 8, 2),
        ("actor-summary", "hopper", "fa3", 4, 2, 6, 16, 4),
        ("actor-summary", "hopper", "fa3", 8, 3, 8, 32, 8),
    ],
)
def test_terminus_launch(monkeypatch, tmp_path, mode, arch, flash, nodes, train_nodes, trainer_gpus, rollout, eval_gpus):
    from examples.easyppo import terminus_ppo

    backend = _recording_backend(monkeypatch, _recipe)
    monkeypatch.setattr(sys, "argv", ["run", "--gpu-arch", arch,
                                      *(["--num-nodes", str(nodes)] if nodes != 2 else []),
                                      "--tasks-dir", str(tmp_path),
                                      "--model-dir", str(tmp_path), "--output-dir", str(tmp_path / "runs"),
                                      "--prompt-data", "train.jsonl", "--eval-data", "eval.jsonl", "--max-keep", "2", "--save-interval", "1",
                                      "--checkpoint-commit-hook", "modal_launchers.runtime.commit_volume",
                                      "--trials-dir", str(tmp_path / "live-trials")])
    terminus_ppo.main(mode)
    invocation, = backend.training
    args = shlex.split(invocation["train_args"])
    assert invocation["train_script"] == "train_async.py"
    assert "--balance-by-flops" in args
    assert "--no-critic-optimizer-cpu-offload" not in args
    assert "--allow-partial-train-step" in args
    assert "--observe-training-entropy" in args and args[args.index("--entropy-coef") + 1] == "0"
    for parameter, default in (("temperature", "1.0"), ("top-p", "1.0"), ("top-k", "-1")):
        assert args[args.index(f"--rollout-{parameter}") + 1] == default
        assert f"--eval-{parameter}" not in args
    assert args.count("--use-distributed-post") == 1
    assert {"--terminal-cpu-only", "--terminal-docker-pids-limit", "--terminal-worker-placement",
            "--terminal-docker-runtime", "--terminal-worker-max-concurrency"}.isdisjoint(args)
    assert args[args.index("--max-keep") + 1] == "2"
    assert args[args.index("--checkpoint-commit-hook") + 1] == "modal_launchers.runtime.commit_volume"
    assert args[args.index("--terminal-trials-dir") + 1] == str(tmp_path / "live-trials")
    assert "--colocate" not in args and "--offload-rollout" not in args
    assert "--keep-old-actor" not in args and "--use-rollout-logprobs" in args
    assert "--filter-truncated-in-actor-loss" not in args and "--skip-eval-before-train" not in args
    assert args.count("--normalize-advantages") == 1
    expected = {"--lr": 2e-6, "--prompt-data": "train.jsonl", "--num-rollout": 250, "--num-critic-only-steps": 30, "--max-tokens-per-gpu": 184320, "--critic-max-tokens-per-gpu": 256000,
                "--global-batch-size": 384, "--rollout-batch-size": 32, "--n-samples-per-prompt": 12,
                "--async-max-concurrent-samples": 600, "--async-data-buffer-capacity-factor": 5, "--max-weight-staleness": 5,
                "--async-initial-active-groups": 64, "--async-max-active-groups": 160,
                "--async-min-group-draws": 6, "--async-data-buffer-selection": "random", "--tensor-model-parallel-size": 2, "--lr-warmup-iters": 0,
                "--terminal-train-workers-per-node": 32, "--terminal-eval-workers-per-node": 4,
                "--eval-max-concurrent-trials-per-gpu": 100, "--eval-sglang-max-running-requests": 100,
                "--sglang-max-running-requests": 512,
                "--actor-num-nodes": train_nodes, "--critic-num-nodes": train_nodes,
                "--actor-num-gpus-per-node": trainer_gpus, "--critic-num-gpus-per-node": trainer_gpus,
                "--rollout-num-gpus": rollout, "--eval-num-gpus": eval_gpus, "--eval-interval": 10, "--save-interval": 1, "--max-keep": 2}
    assert {"--use-checkpoint-opt-param-scheduler", "--async-save", "--use-persistent-ckpt-worker"} <= set(args)
    for flag, value in expected.items():
        assert args.count(flag) == 1 and args[args.index(flag) + 1] == str(value)
    encoded = args[args.index("--eval-config") + 1].removeprefix("base64:")
    dataset, = json.loads(base64.b64decode(encoded))["datasets"]
    assert (dataset["name"], dataset["path"]) == ("tb21", "eval.jsonl")
    assert args[args.index("--loss-type") + 1] == "score_centering"
    assert "--fully-async" in args and "--ppo-prompt-mean" in args and "--sequence-parallel" in args
    assert float(args[args.index("--critic-return-std-floor") + 1]) == pytest.approx(0.5 / math.sqrt(12))
    assert "--recompute-loss-function" not in args
    for flag, value in {"--critic-context-mode": mode, "--critic-num-steps-per-rollout": "8",
                        "--sglang-attention-backend": flash, "--linear-attention-backend": "fla",
                        "--terminal-environment": "modal", "--terminal-agent-protocol": "terminus-2",
                        "--terminal-compact-threshold": "24576", "--terminal-max-total-tokens": "102400",
                        "--terminal-max-steps": "250",
                        "--terminal-max-context-tokens": "32768", "--rollout-max-context-len": "32768",
                        "--terminal-compaction": "summary", "--terminal-summary-tokens": "6144", "--n-samples-per-eval-prompt": "3",
                        "--terminal-max-new-tokens": "8192", "--eval-max-response-len": "8192",
                        "--rollout-max-response-len": "8192"}.items():
        assert args[args.index(flag) + 1] == value

@pytest.mark.parametrize("mode", ["actor-summary", "full_detach"])
@pytest.mark.parametrize("enabled", [True, False])
def test_terminus_score_centering(monkeypatch, tmp_path, mode, enabled):
    from examples.easyppo import terminus_ppo

    backend = _recording_backend(monkeypatch, _recipe)
    monkeypatch.setattr(sys, "argv", [
        "run", "--no-async-save", "--no-use-distributed-post", "--score-centering" if enabled else "--no-score-centering", "--tasks-dir", str(tmp_path), "--model-dir", str(tmp_path),
        "--output-dir", str(tmp_path), "--prompt-data", "train.jsonl", "--eval-data", "eval.jsonl",
    ])
    terminus_ppo.main(mode)
    invocation, = backend.training
    args = shlex.split(invocation["train_args"])
    assert "--use-distributed-post" not in args
    assert "--async-save" not in args and "--use-persistent-ckpt-worker" not in args
    if not enabled:
        assert "--score-centering-is" not in args and "--rollout-top-logprobs-num" not in args
        return
    for flag, value in {"--loss-type": "score_centering", "--log-probs-backend": "fused", "--advantage-estimator": "ppo",
                        "--rollout-top-logprobs-num": "32", "--score-centering-is": "tis",
                        "--log-probs-chunk-size": "128",
                        "--max-weight-staleness": "5", "--pause-generation-mode": "in_place"}.items():
        assert args[args.index(flag) + 1] == value


@pytest.mark.parametrize("num_nodes,override", [(1, False), (2, False), (4, False), (8, False), (2, True)])
@pytest.mark.parametrize("volume_lock", ["", "/shared/volume.lock"])
def test_terminus_docker_launch(monkeypatch, num_nodes, override, volume_lock):
    from examples.easyppo import terminus_ppo

    monkeypatch.setenv("MILES_VOLUME_IO_LOCK", volume_lock)
    backend = _recording_backend(monkeypatch, _recipe)
    flags = ["--terminal-worker-placement", "cpu", "--terminal-worker-max-concurrency", "7",
             "--terminal-train-workers-per-node", "10", "--terminal-eval-workers-per-node", "3",
             "--terminal-memory-mb", "2048", "--terminal-docker-compose", "a b.yml",
             "--terminal-docker-compose", "c.yml", "--async-max-concurrent-samples", "256",
             "--eval-trials-per-gpu", "32", "--docker-runtime", "runsc", "--docker-pids-limit", "0"]
    monkeypatch.setattr(sys, "argv", [
        "run", "--tasks-dir", "tasks", "--model-dir", "models", "--output-dir", "runs", "--prompt-data", "train",
        "--eval-data", "eval", "--terminal-environment", "docker", "--num-nodes", str(num_nodes),
        *(flags if override else []),
    ])
    terminus_ppo.main("full_detach")
    argv = shlex.split(backend.training[0]["train_args"])
    def value(flag):
        assert argv.count(flag) == 1
        return argv[argv.index(flag) + 1]

    assert "--terminal-cpu-only" in argv and value("--terminal-environment") == "docker"
    assert value("--num-rollout") == "250"
    assert argv.count("--pin-rollout-manager-to-head") == int(bool(volume_lock) or override)
    assert value("--eval-max-concurrent-trials-per-gpu") == value("--eval-sglang-max-running-requests") == ("32" if override else "16")
    assert int(value("--async-max-concurrent-samples")) == (256 if override else 64 * num_nodes)
    assert value("--terminal-train-workers-per-node") == ("10" if override else "8")
    assert value("--terminal-eval-workers-per-node") == ("3" if override else "4")
    if override:
        assert value("--terminal-docker-runtime") == "runsc" and "--terminal-docker-pids-limit" not in argv
        assert value("--terminal-worker-placement") == "cpu" and value("--terminal-worker-max-concurrency") == "7"
        assert value("--terminal-memory-mb") == "2048"
        assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--terminal-docker-compose"] == ["a b.yml", "c.yml"]
    else:
        assert value("--terminal-docker-pids-limit") == "1024" and "--terminal-docker-runtime" not in argv


@pytest.mark.parametrize("environment,flag,values", [
    ("docker", "--launch-modal", []),
    ("docker", "--num-nodes", ["0"]),
    ("modal", "--docker-runtime", ["runsc"]),
    ("modal", "--docker-pids-limit", ["0"]),
    ("modal", "--terminal-memory-mb", ["1024"]),
    ("modal", "--terminal-docker-compose", ["x.yaml"]),
    ("docker", "--docker-runtime", [" "]),
    ("docker", "--docker-pids-limit", ["-1"]),
    ("docker", "--terminal-memory-mb", ["0"]),
    ("modal", "--eval-trials-per-gpu", ["0"]),
    ("docker", "--async-max-concurrent-samples", ["11"]),
    ("docker", "--terminal-train-workers-per-node", ["0"]),
    ("modal", "--terminal-eval-workers-per-node", ["0"]),
    ("docker", "--terminal-worker-max-concurrency", ["0"]),
])
def test_terminus_rejects_invalid_sandbox_flags(monkeypatch, capsys, environment, flag, values):
    from examples.easyppo import terminus_ppo

    monkeypatch.setattr(sys, "argv", ["run", "--model-dir", "models", "--terminal-environment", environment, flag, *values])
    with pytest.raises(SystemExit) as exc:
        terminus_ppo.main("actor-summary")
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err.split("error:")[-1]


def test_terminus_std_floor_uses_configured_group_size():
    from examples.easyppo.terminus_ppo import ScriptArgs

    assert ScriptArgs(samples_per_prompt=16).critic_return_std_floor == 0.125
    assert ScriptArgs(critic_return_std_floor=0.2).critic_return_std_floor == 0.2


@pytest.mark.parametrize("overrides,expected", [
    ({"trainer_num_nodes": 1, "trainer_gpus_per_node": 4, "eval_num_gpus": 1}, (1, 4, 11, 1)),
    ({"trainer_num_nodes": 1}, (1, 8, 6, 2)),
    ({"trainer_gpus_per_node": 4}, (1, 4, 10, 2)),
    ({"eval_num_gpus": 0}, (1, 6, 10, 0)),
])
def test_terminus_explicit_gpu_reservations(overrides, expected):
    from examples.easyppo.terminus_ppo import ScriptArgs

    args = ScriptArgs(num_nodes=2, critic_context_mode="actor-summary", **overrides)
    _recipe._validate(args)
    assert (args.trainer_num_nodes, args.trainer_gpus_per_node, args.rollout_num_gpus, args.eval_num_gpus) == expected


def test_terminus_flops_balance_places_whole_episodes():
    from miles.ray.rollout.train_data_conversion import split_full_history_shards
    from miles.utils.flops_utils import calculate_fwd_flops
    from tests.fast.utils.test_dp_schedule import make_args, make_tp

    lengths = [38, 83, 77, 24, 55, 85, 68, 88]
    critic = dict(tokens=[range(n) for n in lengths], response_lengths=[2] * 8, rollout_ids=list(range(8)))
    spans = [(ep, turn, 1) for ep in range(8) for turn in range(2)]
    actor = dict(tokens=[[1, 2]] * 16, response_lengths=[1] * 16, rollout_ids=[ep for ep, _, _ in spans])
    args = make_args(use_dynamic_batch_size=True, max_tokens_per_gpu=1000, balance_data=True)
    args.critic_context_mode, args.global_batch_size, args.seed = "full_detach", 8, 42
    gaps = []
    for balance_by_flops in (False, True):
        args.balance_by_flops = balance_by_flops
        actors, critics = split_full_history_shards(args, actor, critic, spans, make_tp(dp_size=2), rollout_id=0)
        assert sorted(ep for shard in critics for ep in shard["partition"]) == list(range(8))
        for a, c in zip(actors, critics, strict=True):
            assert len(c["partition"]) == 4
            assert set(a["rollout_ids"]) == set(c["rollout_ids"])
        costs = [calculate_fwd_flops([len(row) for row in c["tokens"]], args) for c in critics]
        gaps.append(abs(costs[0] - costs[1]))
    assert gaps[1] < gaps[0]
