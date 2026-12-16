"""Exercise the pinned Harbor API without requiring a container daemon."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("harbor")
pytest.importorskip("minisweagent")

from agentic_critic.harbor_terminal import MiniSweTerminalAgent, run_trial
from agentic_critic.terminal_env import TerminalConfig, TerminalTrace
from harbor.models.agent.context import AgentContext
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
from harbor.trial.trial import Trial

from tests.agentic_critic.test_terminal_data import make_task
from tests.agentic_critic.test_terminal_env import Tokenizer, action


@pytest.mark.asyncio
@pytest.mark.parametrize("build_multiplier", [None, 6.0])
async def test_native_harbor_trial_constructs_custom_agent(tmp_path, build_multiplier):
    task = make_task(tmp_path / "tasks")
    trial = await Trial.create(
        TrialConfig(
            task=TaskConfig(path=task),
            trials_dir=tmp_path / "trials",
            agent=AgentConfig(import_path="agentic_critic.harbor_terminal:MiniSweTerminalAgent"),
            environment_build_timeout_multiplier=build_multiplier,
        )
    )
    try:
        assert isinstance(trial.agent, MiniSweTerminalAgent)
        assert trial.task.instruction == "Create the requested artifact."
        assert trial.config.environment.delete
        assert trial._environment_build_timeout_sec == (
            trial.task.config.environment.build_timeout_sec * (build_multiplier or 1.0)
        )
        assert trial._agent_timeout_sec == trial.task.config.agent.timeout_sec
        assert trial._verifier_timeout_sec == trial.task.config.verifier.timeout_sec
    finally:
        trial._close_logger_handler()


@pytest.mark.asyncio
async def test_adapter_uses_real_mini_parser_and_writes_trace(tmp_path):
    commands = []

    async def exec_command(**kwargs):
        commands.append(kwargs)
        return SimpleNamespace(stdout="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", stderr="", return_code=0)

    async def decode(prompt, limit):
        return action("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")

    agent = MiniSweTerminalAgent(logs_dir=tmp_path)
    agent.bind(tokenizer=Tokenizer(), decode=decode, config=TerminalConfig())
    context = AgentContext()
    await agent.run("Do the task", SimpleNamespace(exec=exec_command), context)
    assert agent.trace.exit_status == "Submitted" and context.n_output_tokens > 0
    assert commands == [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "timeout_sec": 120}]
    assert json.loads((tmp_path / "easyppo-trajectory.json").read_text())["trace"]["exit_status"] == "Submitted"


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", ["docker", "modal"])
@pytest.mark.parametrize(
    "error,has_reward,raises",
    [
        (None, True, False),
        (None, False, True),
        ("VerifierTimeoutError", True, True),
        ("EnvironmentStartTimeoutError", False, True),
        ("AgentTimeoutError", True, False),
    ],
)
async def test_trial_failure_and_reward_contract(monkeypatch, tmp_path, error, has_reward, raises, environment):
    from agentic_critic import harbor_terminal
    monkeypatch.setenv("EASYPPO_TERMINAL_MODAL_APP", "easyppo-test-run")

    trace = TerminalTrace()
    result = SimpleNamespace(
        environment_setup=object(),
        agent_setup=None if error == "EnvironmentStartTimeoutError" else object(),
        agent_execution=None if error == "EnvironmentStartTimeoutError" else object(),
        exception_info=SimpleNamespace(exception_type=error, exception_message="failure") if error else None,
        verifier_result=SimpleNamespace(rewards={"reward": 0.5}) if has_reward else None,
    )

    async def run():
        return result

    async def create(config):
        assert config.environment.delete and not config.verifier.disable
        assert config.environment_build_timeout_multiplier == (6.0 if environment == "modal" else None)
        assert config.timeout_multiplier == 1.0
        assert config.agent_timeout_multiplier is None
        assert config.verifier_timeout_multiplier is None
        assert config.environment.env == ({"COMPOSE_BAKE": "false"} if environment == "modal" else {})
        assert config.environment.kwargs == (
            {"modal_vm_runtime": True, "app_name": "easyppo-test-run"} if environment == "modal" else {}
        )
        if environment == "modal":
            assert config.environment.import_path == "agentic_critic.harbor_modal:TerminalModalEnvironment"
            assert config.environment.type is None
        else:
            assert config.environment.type is None
            assert config.environment.import_path == "agentic_critic.harbor_docker:TerminalDockerEnvironment"
        return SimpleNamespace(
            config=config,
            agent=SimpleNamespace(bind=lambda **kw: None, trace=trace),
            run=run,
            paths=SimpleNamespace(trial_dir=tmp_path),
        )

    monkeypatch.setattr(harbor_terminal.Trial, "create", create)
    kwargs = dict(
        task_path=tmp_path,
        trials_dir=tmp_path,
        environment=environment,
        tokenizer=Tokenizer(),
        decode=None,
        config=TerminalConfig(),
    )
    if raises:
        with pytest.raises(RuntimeError):
            await run_trial(**kwargs)
    else:
        actual, rewards, _ = await run_trial(**kwargs)
        assert rewards == {"reward": 0.5}
        assert actual.truncated == (error == "AgentTimeoutError")


@pytest.mark.asyncio
async def test_adapter_persists_cancelled_trace_and_propagates_cancellation(tmp_path):
    import asyncio

    async def decode(prompt, limit):
        raise asyncio.CancelledError

    agent = MiniSweTerminalAgent(logs_dir=tmp_path)
    agent.bind(tokenizer=Tokenizer(), decode=decode, config=TerminalConfig())
    with pytest.raises(asyncio.CancelledError):
        await agent.run("task", SimpleNamespace(), AgentContext())
    recorded = json.loads((tmp_path / "easyppo-trajectory.json").read_text())
    assert recorded["trace"]["exit_status"] == "Cancelled" and recorded["trace"]["truncated"]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [True, False])
async def test_harbor_command_timeout_recovers_but_infrastructure_failure_propagates(tmp_path, timeout):
    commands = []

    async def execute(**kwargs):
        commands.append(kwargs["command"])
        if len(commands) == 1:
            if timeout:
                try:
                    raise TimeoutError()
                except TimeoutError as exc:
                    raise RuntimeError("Command timed out after 120 seconds") from exc
            raise RuntimeError("Container connection lost")
        return SimpleNamespace(stdout="COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", stderr="", return_code=0)

    replies = iter([action("long-command"), action("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")])

    async def decode(prompt, limit):
        return next(replies)

    agent = MiniSweTerminalAgent(logs_dir=tmp_path)
    agent.bind(tokenizer=Tokenizer(), decode=decode, config=TerminalConfig())
    if timeout:
        await agent.run("task", SimpleNamespace(exec=execute), AgentContext())
        assert agent.trace.exit_status == "Submitted" and len(commands) == 2
        messages = json.loads((tmp_path / "easyppo-trajectory.json").read_text())["messages"]
        assert any("command timed out" in m["content"].lower() for m in messages)
    else:
        with pytest.raises(RuntimeError, match="Container connection lost"):
            await agent.run("task", SimpleNamespace(exec=execute), AgentContext())


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", ["docker", "modal"])
@pytest.mark.parametrize(
    "ending",
    ["Submitted", "TurnLimit", "AgentTimeoutError", "ContextLimit", "EpisodeTokenLimit", "SessionEnded", "SummaryFormatError"],
)
@pytest.mark.parametrize("evaluation", [False, True])
async def test_terminus_verifier_policy(monkeypatch, tmp_path, ending, evaluation, environment):
    from unittest.mock import AsyncMock

    from harbor.models.verifier.result import VerifierResult
    from harbor.trial.errors import AgentTimeoutError
    from harbor.trial.hooks import TrialEvent
    from harbor.trial.single_step import SingleStepTrial

    async def agent_phase(trial, **kwargs):
        # Harbor emits AGENT_END in finally, before it records an agent timeout.
        try:
            if ending == "AgentTimeoutError":
                raise AgentTimeoutError("test timeout")
            trial.agent.trace.exit_status = ending
        finally:
            await trial._emit(TrialEvent.AGENT_END)

    verifier = AsyncMock(return_value=VerifierResult(rewards={"reward": 1.0}))
    monkeypatch.setattr(SingleStepTrial, "_run_agent_phase", agent_phase)
    monkeypatch.setattr(SingleStepTrial, "_run_shared_verifier", verifier)
    for name in ("_prepare", "_sync_agent_output", "_upload_agent_logs", "_collect_artifacts",
                 "_stop_agent_environment", "_finalize"):
        monkeypatch.setattr(SingleStepTrial, name, AsyncMock())

    actual, rewards, _ = await run_trial(
        task_path=make_task(tmp_path), trials_dir=tmp_path / "trials", environment=environment,
        tokenizer=Tokenizer(), decode=None, config=TerminalConfig(), agent_protocol="terminus-2", evaluation=evaluation,
    )
    should_grade = evaluation or ending == "Submitted"
    assert verifier.await_count == int(should_grade)
    assert actual.exit_status == ending
    assert rewards == ({"reward": 1.0} if should_grade else {})


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [False, True])
async def test_agentpick_integrity_and_service_start(monkeypatch, tmp_path, changed):
    import asyncio

    from agentic_critic import harbor_terminal

    protected = tmp_path / "input with spaces"
    protected.write_bytes(b"seed")
    command_output = tmp_path / "query-result"
    command_output.write_text("original")
    trace = TerminalTrace(exit_status="Submitted")

    async def execute(*, command, user, timeout_sec):
        assert user == "root" and timeout_sec == 120
        proc = await asyncio.create_subprocess_exec("bash", "-c", command, stdout=asyncio.subprocess.PIPE)
        stdout, _ = await proc.communicate()
        return SimpleNamespace(return_code=proc.returncode, stdout=stdout.decode())

    async def create(config):
        assert config.environment.kwargs["keepalive"] == ["/entrypoint.sh", "sleep", "infinity"]
        hooks = {}
        result = SimpleNamespace(exception_info=None, verifier_result=None)

        async def run():
            for hook in hooks[harbor_terminal.TrialEvent.AGENT_START]:
                await hook(None)
            if changed:
                command_output.write_text("changed")
            for hook in hooks[harbor_terminal.TrialEvent.AGENT_END]:
                await hook(None)
            assert config.verifier.disable == changed
            if not config.verifier.disable:
                result.verifier_result = SimpleNamespace(rewards={"reward": 1.0})
            return result

        return SimpleNamespace(
            agent=SimpleNamespace(bind=lambda **kw: None, trace=trace),
            agent_environment=SimpleNamespace(exec=execute),
            result=result, config=config, run=run, paths=SimpleNamespace(trial_dir=tmp_path),
            add_hook=lambda event, hook: hooks.setdefault(event, []).append(hook),
        )

    monkeypatch.setattr(harbor_terminal.Trial, "create", create)
    import shlex

    _, rewards, _ = await run_trial(
        task_path=tmp_path, trials_dir=tmp_path, environment="modal", tokenizer=Tokenizer(),
        decode=None, config=TerminalConfig(), agent_protocol="terminus-2",
        task_metadata={"modal_task_entrypoint": "/entrypoint.sh", "protected_paths": [str(protected)],
                       "protected_cmds": ["cat " + shlex.quote(str(command_output))]},
    )
    assert rewards == {"reward": float(not changed)}


@pytest.mark.asyncio
async def test_release_service_argv_reaches_harbor_keepalive(monkeypatch, tmp_path):
    import hashlib
    import os
    import shlex
    import subprocess
    import tarfile

    from pathlib import Path
    from unittest.mock import AsyncMock

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import make_miles_agentpick_data as data

    cases = {
        "tw_101812": ["/usr/local/bin/entrypoint.sh", "bash"],
        "rts_task_478a3e0a7c6967e4c91eba91": ["/entrypoint.sh", "bash"],
        "tw_100135": ["/entrypoint.sh", "sleep", "infinity"],
        "quoted": ["/entrypoint.sh", "--label", "value with spaces", "$(exit 99)"],
    }
    release = tmp_path / "release"
    rows = []
    for label, argv in cases.items():
        make_task(release / "sources/corpus/tasks", label)
        rows.append({"label": label, "prompt": "Start service.", "metadata": {
            "corpus": "corpus", "dockerfile": "FROM ubuntu", "entrypoint": shlex.join(argv),
            "workdir": str(tmp_path), "tmax": {},
            "resource_inputs": {"req_cpus": 1, "req_memory_mb": 1024, "est_disk_mb": 1024},
        }})
    (release / "mix.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (release / "manifest.json").write_text(json.dumps({"release_sha256": data._RELEASE_ID, "rows": len(rows)}))
    archive = tmp_path / "release.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(release, arcname=".")
    monkeypatch.setattr(data, "_RELEASE_TAR_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    data.prepare_release(tmp_path / "prepared", tmp_path)

    # Use harmless local executables in place of the image services and infinite sleep.
    service = tmp_path / "entrypoint.sh"
    service.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > argv\ncase "$1" in bash|sleep) exec "$@";; esac\n')
    service.chmod(0o755)
    sleep = tmp_path / "sleep"
    sleep.write_text('#!/bin/sh\ntest "$1" = infinity && exit 42\n')
    sleep.chmod(0o755)
    create = AsyncMock(return_value=SimpleNamespace(
        agent=SimpleNamespace(bind=lambda **kwargs: None, trace=TerminalTrace()),
        run=AsyncMock(return_value=SimpleNamespace(exception_info=None, verifier_result=SimpleNamespace(rewards={"reward": 1.0}))),
        paths=SimpleNamespace(trial_dir=tmp_path),
    ))
    monkeypatch.setattr(Trial, "create", create)
    prepared = tmp_path / "prepared/agentpick-802/train.jsonl"
    for row in map(json.loads, prepared.read_text().splitlines()):
        meta = row["metadata"]
        expected = cases[meta["source_task_id"]]
        assert meta["modal_task_entrypoint"] == expected
        await run_trial(task_path=tmp_path, trials_dir=tmp_path, environment="modal",
                        tokenizer=None, decode=None, config=TerminalConfig(), task_metadata=meta)
        argv = create.await_args.args[0].environment.kwargs["keepalive"]
        assert argv[-len(expected):] == expected
        argv[-len(expected)] = str(service)
        process = subprocess.run(argv, env={**os.environ, "PATH": f'{tmp_path}:{os.environ["PATH"]}'},
                                 stdin=subprocess.DEVNULL, timeout=3)
        assert process.returncode == 42
        assert (tmp_path / "argv").read_text().splitlines() == expected[1:]
