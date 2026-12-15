"""CPU contracts for Harbor trial failures and Docker configuration; no cloud calls."""

import argparse
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import toml
import yaml

pytest.importorskip("harbor")

from harbor.environments.definition import should_use_prebuilt_docker_image
from harbor.trial.trial import Trial

from agentic_critic import miles_terminal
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
    assert attempts[0].environment.import_path is None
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
@pytest.mark.parametrize("outcome", ["success", "create_failure", "run_cancel", "missing_reward", "empty_verifier"])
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
            verifier = SimpleNamespace(rewards=None if outcome == "missing_reward" else {"reward": 1})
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
    ("RuntimeError", "invalid timeout value in compose file", "", False),
    ("RuntimeError", "permission denied while connecting to /var/run/docker.sock", "", None),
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
