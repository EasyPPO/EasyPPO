"""Exercise the Harbor terminal adapter against a private local tmux server."""

import asyncio
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("harbor")
from harbor.environments.base import ExecResult

from agentic_critic.harbor_terminus import MilesTerminus2
from agentic_critic.terminus_tmux import TerminusTmuxEnvironment


@pytest.fixture
async def terminal(tmp_path_factory, request):
    if not shutil.which("tmux"):
        pytest.skip("tmux is required")
    root = tmp_path_factory.mktemp("tm")
    private = root / "private"
    guest = "/var/tmp/tmux-Test1234"
    calls = []
    shell = getattr(request, "param", "bash")

    class LocalSandbox:
        default_user = None
        session_id = "cpu-test"

        async def exec(self, command, user=None, env=None):
            calls.append(command)
            if command.startswith("mktemp -d "):
                private.mkdir(mode=0o700)
                return ExecResult(return_code=0, stdout=guest)
            assert env is None
            assert command.startswith(f"export TMUX_TMPDIR={guest}\n")
            command = command.replace(guest, str(private)).replace("/logs/agent/terminus_2.pane", str(root / "pane.log")).replace("/tmp/.harbor-tmux-paste-", str(root / "paste-"))
            proc = subprocess.run(
                ["bash" if shell == "docker" else shell, "-c", command],
                cwd=root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT if shell == "docker" else subprocess.PIPE,
                text=True,
                timeout=5,
                env={**os.environ, "HISTFILE": "/dev/null"},
            )
            return ExecResult(
                return_code=proc.returncode,
                stdout=proc.stdout.replace(str(private), guest),
                stderr=proc.stderr.replace(str(private), guest) if proc.stderr is not None else None,
            )

    agent = MilesTerminus2(logs_dir=root, model_name="Qwen/Qwen3.5-9B", parser_name="xml", record_terminal_session=False)
    try:
        await agent.setup(LocalSandbox())
        yield agent, calls, root
    finally:
        socket = private / f"tmux-{os.getuid()}" / "default"
        if socket.is_socket():
            subprocess.run(["tmux", "-S", str(socket), "kill-server"], capture_output=True)


async def wait_for_file(path):
    async with asyncio.timeout(5):
        while not path.is_file():
            await asyncio.sleep(0.01)


async def test_raw_exports_private_directory_and_forwards_only_caller_env():
    execute = AsyncMock()
    terminal = TerminusTmuxEnvironment(SimpleNamespace(exec=execute), "session")
    await terminal._raw("pwd", user="agent")
    execute.assert_awaited_with("pwd", user="agent")

    terminal.directory = "/var/tmp/private dir"
    expected = "export TMUX_TMPDIR='/var/tmp/private dir'\npwd"
    await terminal._raw("pwd")
    execute.assert_awaited_with(expected)
    for env in ({}, {"LANG": "C"}):
        await terminal._raw("pwd", env=env)
        execute.assert_awaited_with(expected, env=env)


async def test_pane_shell_and_harbor_paste_threshold(terminal):
    agent, calls, root = terminal
    session = agent._session
    assert any("'env DEBIAN_FRONTEND=noninteractive bash --login +o histexpand -o ignoreeof'" in c for c in calls)
    await session.send_keys("[[ $DEBIAN_FRONTEND = noninteractive && -o ignoreeof && ! -o histexpand ]] && touch options-ok\n")
    await wait_for_file(root / "options-ok")

    limit = 4000 - len(session._send_keys_prefix.encode()) - 1
    calls.clear()
    await session.send_keys("x" * limit)
    assert not any("tmux paste-buffer" in c for c in calls)
    assert any(session._send_keys_prefix + " " + "x" * limit in c for c in calls)
    await session.send_keys("C-u")
    calls.clear()
    payload = "界" * (limit // 3 + 1)
    await session.send_keys(f"printf %s {payload} > payload\n")
    assert any("tmux load-buffer" in c and "tmux paste-buffer" in c for c in calls)
    await wait_for_file(root / "payload")
    assert (root / "payload").read_text() == payload


@pytest.mark.parametrize("terminal", ["bash", "docker"], indirect=True)
@pytest.mark.parametrize("client", ["observe", "send", "has-session"])
async def test_unlinked_socket_recovers_original_server_and_pane(terminal, client):
    agent, calls, root = terminal
    session = agent._session
    env = session.environment
    socket = root / "private" / Path(env.socket).parent.name / "default"
    assert socket.is_socket()
    socket.unlink()
    if client == "has-session":
        assert await session.is_session_alive()
    elif client == "send":
        await session.send_keys("echo marker >> delivered\n")
        await wait_for_file(root / "delivered")
    assert "Current Terminal Screen" in await agent._observe_terminal()
    assert socket.is_socket() and sum("kill -USR1" in c for c in calls) == 1
    identity = await env.exec("tmux display-message -p '#{pid} #{pane_pid}'", user=None)
    assert identity.stdout.strip() == f"{env.server} {env.pane}"
    if client == "send":
        assert (root / "delivered").read_text() == "marker\n"


async def test_repair_retries_transient_display_failure(terminal, monkeypatch):
    agent, calls, root = terminal
    env = agent._session.environment
    socket = root / "private" / Path(env.socket).parent.name / "default"
    tmux = shlex.quote(shutil.which("tmux"))
    shim = root / "tmux"
    shim.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = display-message ] && [ ! -e first-query ]; then\n'
        "    touch first-query\n"
        "    exit 1\n"
        "fi\n"
        f'exec {tmux} "$@"\n'
    )
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{root}:{os.environ['PATH']}")
    socket.unlink()
    assert await agent._session.is_session_alive()
    assert (root / "first-query").exists()
    assert sum("kill -USR1" in c for c in calls) == 1


@pytest.mark.parametrize("terminal", ["bash", "dash"], indirect=True)
async def test_foreground_queue_and_unanswered_interrupts(terminal):
    agent, _, root = terminal
    session = agent._session
    program = "import pathlib,signal,time,tty; tty.setraw(0); signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN); pathlib.Path('ready').touch(); time.sleep(60)"
    await session.send_keys("python3 -c " + shlex.quote(program) + "\n")
    await wait_for_file(root / "ready")
    await agent._observe_terminal()
    await session.send_keys("x" * 100)
    await session.send_keys("y" * 2900)
    await session.send_keys("z" * 4200)
    assert "Held 7100 input bytes" in await agent._observe_terminal()
    notes = []
    for _ in range(5):
        await session.send_keys("C-c")
        notes.append(await agent._observe_terminal())
    assert ["Sent SIG" in note for note in notes] == [False, False, True, True, True]
    for sig, note in zip(("INT", "TERM", "KILL"), notes[2:], strict=True):
        assert f"Sent SIG{sig} " in note
    await session.send_keys("touch resumed\n")
    await wait_for_file(root / "resumed")


@pytest.mark.parametrize("lost_read", [TimeoutError(), ExecResult(stdout="", return_code=0)], ids=["timeout", "empty-receipt"])
async def test_read_retry_and_ambiguous_write(terminal, monkeypatch, lost_read):
    agent, _, _ = terminal
    env = agent._session.environment
    execute = AsyncMock(side_effect=[lost_read, ExecResult(stdout="pane", return_code=0), TimeoutError()])
    monkeypatch.setattr(env._environment, "exec", execute)
    assert (await env.observe("tmux capture-pane -p", user=None)).stdout == "pane"
    with pytest.raises(TimeoutError):
        await agent._session.send_keys("once")
    assert execute.await_count == 3


async def test_socket_recovery_rejects_wrong_identity(terminal):
    agent, calls, root = terminal
    env = agent._session.environment
    socket = root / "private" / Path(env.socket).parent.name / "default"
    # A mismatched recorded start time cannot authorize USR1 to this PID.
    env.starttime = "0"
    socket.unlink()
    try:
        with pytest.raises(RuntimeError, match="could not observe tmux"):
            await agent._observe_terminal()
        assert not socket.exists()
        assert sum("kill -USR1" in c for c in calls) == 1
    finally:
        # Restore the fixture's own socket so its tmux server can be torn down.
        import signal

        os.kill(int(env.server), signal.SIGUSR1)
        async with asyncio.timeout(2):
            while not socket.is_socket():
                await asyncio.sleep(0.01)


async def test_foreground_progress_resets_escalation(terminal):
    agent, _, root = terminal
    session = agent._session
    program = "import pathlib,signal,time; signal.signal(signal.SIGINT, lambda *_: print('handled', flush=True)); pathlib.Path('ready').touch(); time.sleep(60)"
    await session.send_keys("python3 -c " + shlex.quote(program) + "\n")
    await wait_for_file(root / "ready")
    await agent._observe_terminal()
    for _ in range(5):
        await session.send_keys("C-c", min_timeout_sec=0.05)
        note = await agent._observe_terminal()
        assert "handled" in note and "Sent SIG" not in note


async def test_saturated_input_queue_accepts_the_first_interrupt(terminal):
    agent, _, root = terminal
    session = agent._session
    program = (
        "import pathlib,signal,time,tty; tty.setraw(0); "
        "signal.signal(signal.SIGINT, lambda *_: pathlib.Path('interrupted').touch()); "
        "pathlib.Path('ready').touch(); time.sleep(60)"
    )
    await session.send_keys("python3 -c " + shlex.quote(program) + "\n")
    await wait_for_file(root / "ready")
    await agent._observe_terminal()
    await session.send_keys("x" * 3100)
    await session.send_keys("C-c")
    assert "Sent SIGINT (3100 unread input bytes)" in await agent._observe_terminal()
    await wait_for_file(root / "interrupted")
    await session.send_keys("after")
    assert "Held" not in await agent._observe_terminal()


@pytest.mark.parametrize("tail", ["", "\n", "\n\n  "])
def test_collapse_echo_keeps_pending_input_and_short_or_unmatched_runs(tail):
    from agentic_critic.terminus_tmux import _collapse_echo

    typed = "cat <<'END'\n  first\nsecond\nthird\nEND\n"
    run = "a>   first\n> second\n\n> third\n> END"
    assert _collapse_echo(run + tail, typed) == (run + tail, 0)
    output = f"{run}\n> program output\n$"
    assert _collapse_echo(output, typed) == (
        "[4 lines you typed were echoed back; omitted]\n> END\n> program output\n$", 4
    )
    short = "> second\n> third\n> END\n$"
    assert _collapse_echo(short, typed) == (short, 0)


@pytest.mark.parametrize("lines", [4, 80])
async def test_incremental_observation_collapses_sent_heredoc(terminal, lines):
    agent, calls, root = terminal
    session = agent._session
    await session.send_keys("PS2='> '; touch prompt-ready\n")
    await wait_for_file(root / "prompt-ready")
    await agent._observe_terminal()
    body = [f"line-{i:02d} " + "x" * 48 for i in range(lines)]
    script = "\n".join(["cat > result <<'END'", *body, "END", "touch written", ""])
    await session.send_keys(script)
    await wait_for_file(root / "written")
    assert (root / "result").read_text() == "\n".join(body) + "\n"
    assert any("tmux paste-buffer" in c for c in calls) == (len(script.encode()) >= 4000)

    observed = await agent._observe_terminal()
    assert f"[{lines} lines you typed were echoed back; omitted]\n> END" in observed
    assert body[0] not in observed
    # Output can keep arriving after the model polls without typing another key.
    delta = "\n".join([*(f"> {line}" for line in body), "> END", "$"])
    env = session.environment
    assert "omitted]" in env.finish_observation(delta, "$", incremental=True, scrolled=False)
    assert env.finish_observation(delta, "$", incremental=True, scrolled=False) == delta
