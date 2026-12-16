"""CPU contracts for Harbor trial failures and Docker configuration; no cloud calls."""

import argparse
import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import toml
import yaml

pytest.importorskip("harbor")

from harbor.environments.base import ExecResult
from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.definition import should_use_prebuilt_docker_image
from harbor.trial.trial import Trial

from agentic_critic import miles_terminal
from agentic_critic.harbor_docker import DockerTransportError, TerminalDockerEnvironment
from agentic_critic.harbor_terminal import SandboxInfrastructureFailure, _docker_trial_failure, run_trial
from agentic_critic.terminal_env import TerminalConfig, TerminalTrace
from scripts.make_miles_frontiersmith_data import SUBMISSION_IMAGE, _install_verifier


@pytest.mark.parametrize("hosts", [["other:1.2.3.4"], {"other": "1.2.3.4"}])
def test_remote_judge_removes_only_local_gateway_and_reprepare_is_reversible(tmp_path, hosts):
    (tmp_path / "environment").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "task.toml").write_text("")
    (tmp_path / "environment/statement.txt").write_text("Solve the problem.")
    compose = tmp_path / "environment/docker-compose.yaml"
    compose.write_text(yaml.safe_dump({"services": {"main": {"extra_hosts": hosts}}}))
    (tmp_path / "environment/Dockerfile").write_text("FROM ubuntu:24.04")
    for url, local in [("http://host.docker.internal:8081", True), ("https://judge.modal.host", False)] * 2:
        _install_verifier(tmp_path, judge_url=url, judge_timeout=10)
        main = yaml.safe_load(compose.read_text())["services"]["main"]
        image = toml.load(tmp_path / "task.toml")["environment"]["docker_image"]
        assert image == SUBMISSION_IMAGE
        assert should_use_prebuilt_docker_image(tmp_path / "environment", docker_image=image, force_build=True)
        assert main["working_dir"] == "/app"
        actual = main["extra_hosts"]
        assert ("host.docker.internal" in str(actual)) == local
        assert "other" in str(actual)


@pytest.mark.parametrize("error", [None, "EnvironmentStartTimeoutError", "RewardFileNotFoundError"])
async def test_harbor_trial_runs_once_and_forwards_docker_configuration(monkeypatch, tmp_path, error):
    attempts, bindings = [], []

    async def create(config):
        attempts.append(config)
        trial_dir = tmp_path / "trial"
        trial_dir.mkdir(exist_ok=True)

        async def run():
            return SimpleNamespace(
                environment_setup=object(), agent_setup=None, agent_execution=None,
                exception_info=SimpleNamespace(exception_type=error, exception_message="failure") if error else None,
                verifier_result=SimpleNamespace(rewards={"reward": 0.7}) if not error else None,
            )

        return SimpleNamespace(
            config=config,
            run=run,
            paths=SimpleNamespace(trial_dir=trial_dir),
            agent=SimpleNamespace(bind=lambda **kw: bindings.append(kw), trace=TerminalTrace()),
        )

    monkeypatch.setattr(Trial, "create", create)
    kwargs = dict(
        task_path=tmp_path,
        trials_dir=tmp_path,
        environment="docker",
        tokenizer=None,
        decode=None,
        config=TerminalConfig(),
        memory_mb=16384,
        docker_compose=(str(tmp_path / "host.yaml"),),
    )
    if error:
        with pytest.raises(SandboxInfrastructureFailure, match="failure") as caught:
            await run_trial(**kwargs)
        assert caught.value.failure_type == error
        assert caught.value.retry_start == (error == "EnvironmentStartTimeoutError")
    else:
        trace, rewards, _ = await run_trial(**kwargs)
        assert rewards == {"reward": 0.7}
        assert not trace.truncated
    assert len(attempts) == len(bindings) == 1
    assert attempts[0].environment.override_memory_mb == 16384
    assert attempts[0].environment.override_gpus is None
    assert attempts[0].environment.type is None
    assert attempts[0].environment.import_path == "agentic_critic.harbor_docker:TerminalDockerEnvironment"
    assert attempts[0].environment.extra_docker_compose == [tmp_path / "host.yaml"]


async def test_harbor_trial_cancellation_is_not_retried(monkeypatch, tmp_path):
    create = AsyncMock(side_effect=asyncio.CancelledError)
    monkeypatch.setattr(Trial, "create", create)
    with pytest.raises(asyncio.CancelledError):
        await run_trial(
            task_path=tmp_path,
            trials_dir=tmp_path,
            environment="docker",
            tokenizer=None,
            decode=None,
            config=TerminalConfig(),
        )
    assert create.await_count == 1


@pytest.mark.parametrize("runtime,limit", [("runsc", None), (None, 1024), ("runsc", 256)])
@pytest.mark.parametrize("outcome", ["success", "create_failure", "run_cancel", "missing_reward", "empty_verifier", "empty_rewards"])
async def test_docker_overlay_lifetime(monkeypatch, tmp_path, runtime, limit, outcome):
    overlays = []
    user_compose = tmp_path / "user.yml"
    user_compose.write_text("services: {}")
    expected = {}
    if runtime:
        expected["runtime"] = runtime
    if limit:
        expected["pids_limit"] = limit

    async def create(config):
        assert config.environment.override_gpus == 0
        user_path, overlay = config.environment.extra_docker_compose
        assert user_path == user_compose
        assert not overlay.is_relative_to(tmp_path)
        overlays.append(overlay)
        assert yaml.safe_load(overlay.read_text()) == {"services": {"main": expected}}
        if outcome == "create_failure":
            raise TimeoutError("Docker daemon timed out")

        async def run():
            assert overlay.exists()
            if outcome == "run_cancel":
                raise asyncio.CancelledError
            rewards = {"missing_reward": None, "empty_rewards": {}}.get(outcome, {"reward": 1})
            verifier = SimpleNamespace(rewards=rewards)
            return SimpleNamespace(exception_info=None, verifier_result=None if outcome == "empty_verifier" else verifier)

        return SimpleNamespace(agent=SimpleNamespace(bind=lambda **kw: None, trace=TerminalTrace()),
                               paths=SimpleNamespace(trial_dir=tmp_path), config=config, run=run)

    monkeypatch.setattr(Trial, "create", create)
    trial = run_trial(
        task_path=tmp_path, trials_dir=tmp_path, environment="docker", tokenizer=None, decode=None,
        config=TerminalConfig(), cpu_only=True, docker_runtime=runtime, docker_pids_limit=limit,
        docker_compose=(str(user_compose),),
    )
    if outcome == "run_cancel":
        with pytest.raises(asyncio.CancelledError):
            await trial
    elif outcome == "success":
        _, rewards, _ = await trial
        assert rewards == {"reward": 1}
    else:
        with pytest.raises(SandboxInfrastructureFailure) as caught:
            await trial
        assert caught.value.retry_start == (outcome == "create_failure")
        assert caught.value.failure_type == ("TimeoutError" if outcome == "create_failure" else "MissingVerifierReward")
    assert len(overlays) == 1 and not overlays[0].parent.exists() and user_compose.exists()


@pytest.mark.parametrize("kind,message,trace,retry", [
    ("TimeoutError", "", "", True),
    ("EnvironmentStartTimeoutError", "", "asyncio.exceptions.CancelledError\n\nTimeoutError", True),
    ("RuntimeError", "error from daemon: all predefined address pools have been fully subnetted", "", True),
    ("RuntimeError", "dial unix /var/run/docker.sock: connection refused", "", True),
    ("RuntimeError", "pull failed: i/o timeout", "", True),
    ("RuntimeError", "invalid compose file", "", False),
    ("RuntimeError", "build failed\nModuleNotFoundError: task", "RuntimeError: build failed\nModuleNotFoundError: task", False),
    ("RuntimeError", "invalid timeout value in compose file", "", False),
    ("RuntimeError", "permission denied while connecting to /var/run/docker.sock", "", False),
    ("RewardFileNotFoundError", "", "", False),
    ("RuntimeError", "timed out", "harbor.errors.MissingExtraError: unavailable", None),
    *((kind, "", "", None) for kind in ("AuthError", "PermissionDeniedError", "MissingExtraError", "ModuleNotFoundError",
                                        "VersionError", "CancelledError", "KeyboardInterrupt", "SystemExit")),
])
def test_docker_failure_retries_only_transient_startup(kind, message, trace, retry):
    error = SimpleNamespace(exception_type=kind, exception_message=message, exception_traceback=trace)
    for starting in (False, True):
        failure = _docker_trial_failure(error, "/trial", starting=starting)
        if retry is None:
            assert failure is None
        else:
            assert failure.failure_type == kind and str(failure) == f"/trial: {message}"
            assert failure.retry_start == (starting and retry)


@pytest.mark.parametrize("phase", ["uninitialized", "environment", "agent"])
async def test_raised_docker_timeout_respects_trial_phase(monkeypatch, tmp_path, phase):
    class PartialTrial:
        paths = SimpleNamespace(trial_dir=tmp_path)
        agent = SimpleNamespace(bind=lambda **kw: None)

        @property
        def result(self):
            if phase == "uninitialized":
                raise RuntimeError("Trial result accessed before initialization")
            return SimpleNamespace(environment_setup=object(), agent_setup=object() if phase == "agent" else None,
                                   agent_execution=None)

        async def run(self):
            raise TimeoutError("connection timed out")

    monkeypatch.setattr(Trial, "create", AsyncMock(return_value=PartialTrial()))
    with pytest.raises(SandboxInfrastructureFailure) as caught:
        await run_trial(task_path=tmp_path, trials_dir=tmp_path, environment="docker",
                        tokenizer=None, decode=None, config=TerminalConfig())
    assert caught.value.failure_type == "TimeoutError" and caught.value.retry_start == (phase == "environment")


@pytest.mark.parametrize("environment,flag,value", [
    ("docker", "--terminal-docker-pids-limit", "0"), ("modal", "--terminal-docker-pids-limit", "100"),
    ("docker", "--terminal-docker-runtime", " "), ("modal", "--terminal-docker-runtime", "runsc"),
    ("docker", "--terminal-worker-max-concurrency", "0"),
])
def test_plugin_rejects_invalid_sandbox_options(environment, flag, value):
    parser = argparse.ArgumentParser()
    miles_terminal.generate.add_arguments(parser)
    args = parser.parse_args(["--terminal-environment", environment, flag, value])
    with pytest.raises(ValueError, match=flag):
        miles_terminal._validate_runtime(args)


@pytest.mark.parametrize("status", [0, 1, 124])
async def test_docker_guest_exit_is_not_a_transport_failure(monkeypatch, status):
    env = object.__new__(TerminalDockerEnvironment)
    env._is_windows_container = False

    async def execute(self, command, **kwargs):
        assert kwargs["user"] == "root" and kwargs["timeout_sec"] == 60
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        )
        return await self._collect_buffered_output(proc, timeout_sec=5)

    monkeypatch.setattr(DockerEnvironment, "exec", execute)
    result = await env.exec(f"printf 'no such container' >&2; exit {status}", user="root", timeout_sec=60)
    assert result.return_code == status and result.stdout == "no such container"
    assert result.stderr is None


async def test_docker_exec_does_not_grade_or_replay_a_failed_launch(monkeypatch):
    env = object.__new__(TerminalDockerEnvironment)
    env._is_windows_container = False
    execute = AsyncMock(return_value=ExecResult(return_code=1, stdout="service main is not running"))
    monkeypatch.setattr(DockerEnvironment, "exec", execute)
    with pytest.raises(DockerTransportError, match="not running"):
        await env.exec("test -f /app/answer", user="root", timeout_sec=60)
    execute.assert_awaited_once()


async def test_docker_cancellation_reaps_buffered_cli():
    proc = await asyncio.create_subprocess_exec("sleep", "15", stdout=asyncio.subprocess.PIPE)
    task = asyncio.create_task(TerminalDockerEnvironment._collect_buffered_output(proc, timeout_sec=None))
    try:
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        assert proc.returncode is not None
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def test_docker_cleanup_has_bounded_retry_and_never_replays_exec(monkeypatch):
    env = object.__new__(TerminalDockerEnvironment)
    invoke = AsyncMock(side_effect=[TimeoutError(), "ok", RuntimeError("lost receipt")])
    monkeypatch.setattr(DockerEnvironment, "_run_docker_compose_command", invoke)
    down = ["down", "--volumes", "--remove-orphans"]
    assert await env._run_docker_compose_command(down) == "ok"
    assert invoke.await_count == 2
    for call in invoke.await_args_list:
        assert call.args == (down,) and call.kwargs["timeout_sec"] == 30
    with pytest.raises(RuntimeError, match="lost receipt"):
        await env._run_docker_compose_command(["exec", "main", "bash"])
    assert invoke.await_count == 3


@pytest.mark.parametrize("cancel", [False, True])
async def test_docker_teardown_drains_before_removing_overlay(monkeypatch, tmp_path, cancel):
    started, release = asyncio.Event(), asyncio.Event()
    overlays = []

    async def stop(self, delete):
        started.set()
        await release.wait()
        raise OSError("failed to remove temporary mount")

    async def create(config):
        overlays.extend(config.environment.extra_docker_compose)
        trial = SimpleNamespace(
            agent_environment=object.__new__(TerminalDockerEnvironment),
            agent=SimpleNamespace(bind=lambda **kw: None, trace=TerminalTrace()),
            config=config, paths=SimpleNamespace(trial_dir=tmp_path),
            logger=logging.getLogger(__name__), _is_agent_environment_stopped=False,
        )

        async def run():
            await Trial._stop_agent_environment(trial)
            return SimpleNamespace(exception_info=None, verifier_result=SimpleNamespace(rewards={"reward": 1}))

        trial.run = run
        return trial

    cleanup = AsyncMock(side_effect=stop)
    monkeypatch.setattr(DockerEnvironment, "stop", lambda self, delete: cleanup(self, delete))
    monkeypatch.setattr(Trial, "create", create)
    task = asyncio.create_task(run_trial(
        task_path=tmp_path, trials_dir=tmp_path, environment="docker", tokenizer=None, decode=None,
        config=TerminalConfig(), docker_pids_limit=128,
    ))
    try:
        await asyncio.wait_for(started.wait(), 3)
        if cancel:
            task.cancel()
        await asyncio.sleep(0)
        assert not task.done() and overlays[0].exists()
    finally:
        release.set()
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert (await task)[1] == {"reward": 1}
    cleanup.assert_awaited_once()
    assert not overlays[0].exists()
