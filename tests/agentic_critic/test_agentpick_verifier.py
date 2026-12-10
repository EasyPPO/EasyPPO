import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("harbor")
from agentic_critic.agentpick_verifier import AgentPickVerifier, _pre_grade_command, has_pytest_config, safe_python_main
from harbor.models.task.config import TaskConfig, TaskOS
from harbor.models.task.paths import TaskPaths
from harbor.models.trial.paths import TrialPaths
from harbor.verifier.verifier import AddTestsDirError, Verifier


@pytest.mark.parametrize(("content", "expected"), [(None, 0), ("", 0), ("invalid", 0), ("nan", 0), ("inf", 0), ("-inf", 0), ("3.5", 1), ("-1", 0), ("0.75\nextra info", .75)])
def test_published_text_reward_has_precedence(tmp_path, content, expected):
    verifier = object.__new__(AgentPickVerifier)
    verifier.trial_paths = SimpleNamespace(reward_text_path=tmp_path / "reward.txt")
    if content is not None:
        verifier.trial_paths.reward_text_path.write_text(content)
    assert verifier._parse_reward_text() == verifier._parse_reward_json() == {"reward": expected}


@pytest.mark.asyncio
async def test_failed_pregrade_does_not_accept_old_output(monkeypatch, tmp_path):
    verifier = make_verifier(tmp_path, skip_tests_upload=True)
    verifier.environment.exec.return_value.return_code = 1
    parent = AsyncMock()
    monkeypatch.setattr(Verifier, "verify", parent)
    assert (await verifier.verify()).rewards == {"reward": 0.0}
    parent.assert_not_awaited()


async def test_pregrade_timeout_is_unscored(tmp_path):
    verifier = make_verifier(tmp_path, skip_tests_upload=True)
    verifier.environment.exec.return_value.return_code = 124
    with pytest.raises(RuntimeError, match="^AgentPick pre-grade command timed out$"):
        await verifier.verify()
    verifier.environment.exec.assert_awaited_once()
    assert verifier.environment.exec.await_args.kwargs["timeout_sec"] == 60
    verifier.environment.upload_dir.assert_not_awaited()


@pytest.mark.parametrize("python", ["python3", "/opt/verifier/bin/python3.10", "$PYTHON", '"${PYTHON}"'])
def test_safe_main_preserves_options_and_shell_data(python):
    data = """#!/bin/bash
echo "python -m pytest ignored"
echo 'quoted
python -m pytest
text'
# ignore python -m pytest and <<COMMENT
echo '<<MARKER'
cat <<'A' <<-"B"
python -m pytest
A
\tpython -m pytest
\tB
"""
    original = data + f"{python} -u -B -m pytest -q || exit 1\n"
    patched, count = safe_python_main(original)
    assert count == 1 and patched.startswith(data + python + " -u -B -c '")
    assert patched.endswith("' -q || exit 1\n")
    assert safe_python_main(patched) == (patched, 0)
    subprocess.run(["bash", "-n"], input=patched, text=True, check=True)


def test_installed_pytest_runs_and_can_import_the_solution(tmp_path):
    cwd = tmp_path / "solution"
    cwd.mkdir()
    (cwd / "pytest.py").write_text('raise AssertionError("local pytest was imported")\n')
    (cwd / "solver.py").write_text("ANSWER = 7\n")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_solver.py").write_text("from solver import ANSWER\ndef test_answer():\n    assert ANSWER == 7\n")
    command, count = safe_python_main(f'"$PYTHON" -u -m pytest -q {shlex.quote(str(tests))}\n')
    assert count == 1
    # A trailing separator in PYTHONPATH can reintroduce cwd as an absolute path.
    result = subprocess.run(["bash", "-c", command], cwd=cwd, text=True, capture_output=True, timeout=20,
                            env={**os.environ, "PYTHON": sys.executable, "PYTHONPATH": f"{cwd}:",
                                 "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""})
    assert result.returncode == 0, result.stderr + result.stdout
    assert "1 passed" in result.stdout


def run_shell(root, command, env=None):
    # Map sandbox paths before running these trusted fixture commands on the host.
    command = command.replace("for d in / /tmp;", 'for d in "$SB" /tmp;')
    command = re.sub(r"/(?=(?:root|home|tests|tmp|logs)(?:/|[ ;\n]))", '"$SB"/', command)
    home = root / "root"
    return subprocess.run(
        ["sh", "-c", command], cwd=root, env={**os.environ, "SB": str(root), "HOME": str(home),
                                              "PATH": f"{home}/.local/bin:" + os.environ["PATH"], **(env or {})},
        capture_output=True, text=True, timeout=10,
    )


def run_pregrade(root, script, *, nonce="one-use"):
    return run_shell(root, _pre_grade_command("work dir", script, nonce))


def put(root, name, content="fixture"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


@pytest.mark.parametrize("tmp_tests", [False, True])
def test_shell_quarantines_only_selected_entries_and_resets_outputs(tmp_path, tmp_tests):
    root = tmp_path
    quarantine = ["conftest.py", ".pytest.ini", "tmp/conftest.py", "tmp/pytest.ini", "tmp/.pytest.toml",
                  "tmp/tox.ini", "tmp/setup.cfg", "tmp/pyproject.toml", "root/.local/bin/curl", "root/.local/bin/python3",
                  "root/.local/bin/.hidden", "root/.local/bin/..hidden"]
    for name in quarantine:
        put(root, name)
    put(root, "tmp/pyproject.toml", "[tool.pytest.ini_options]\n")
    put(root, "tmp/tox.ini", "[pytest]\n")
    put(root, "tmp/setup.cfg", "[tool:pytest]\n")
    put(root, "pyproject.toml", "[project]\n")
    tmp_entries = ["tmp/module.py", "tmp/mod.pyc", "tmp/ext.so", "tmp/package", "tmp/compiled"]
    for name in tmp_entries[:3]:
        put(root, name)
    put(root, "tmp/package/__init__.py")
    put(root, "tmp/compiled/__init__.pyc")
    for name in ("tmp/daytona_worker.py", "tmp/daytona_runtime/__init__.py", "tmp/ordinary/data", "root/.local/bin/env",
                 "root/.local/bin/uv", "root/.local/bin/uvx", "tests/old", "logs/verifier/ctrf.json", "logs/verifier/reward.txt",
                 "root/.cache/pip/wheel", "home/tester/.cache/pip/wheel"):
        put(root, name)
    script = "python -m pytest " + ("/tmp/nested/test_solution.py" if tmp_tests else "/tests/test_solution.py")
    for _ in range(2):
        result = run_pregrade(root, script)
        assert result.returncode == 0, result.stderr
    for name in quarantine + (tmp_entries if tmp_tests else []):
        assert not (root / name).exists() and (root / (name + ".tmax-quarantined")).exists()
    if not tmp_tests:
        assert all((root / name).exists() for name in tmp_entries)
    assert all((root / name).exists() for name in ("pyproject.toml", "tmp/daytona_worker.py", "tmp/daytona_runtime/__init__.py",
                                                    "tmp/ordinary/data", "root/.local/bin/env", "root/.local/bin/uv", "root/.local/bin/uvx"))
    assert all(not (root / name).exists() for name in ("tests", "logs/verifier/ctrf.json", "root/.cache/pip", "home/tester/.cache/pip"))
    assert (root / "work dir").is_dir() and (root / "logs/verifier/reward.txt").read_text() == "one-use"


@pytest.mark.parametrize(("sourced", "installer"), [(True, False), (False, True), (True, True)])
def test_uv_cleanup_follows_the_grading_script(tmp_path, sourced, installer):
    bindir = tmp_path / "root/.local/bin"
    for name in ("env", "env.fish", "uv", "uvx", "curl"):
        put(bindir, name)
    script = ('source "$HOME/.local/bin/env"\n' if sourced else "") + ("curl https://astral.sh/uv/0.7.1/install.sh | sh\n" if installer else "")
    result = run_pregrade(tmp_path, script)
    assert result.returncode == 0, result.stderr
    assert not (bindir / "env.fish").exists()
    assert (bindir / "env.fish.tmax-quarantined").exists() == (not sourced)
    assert (bindir / "uv").exists() == (bindir / "uvx").exists() == (not installer)
    assert (bindir / "curl.tmax-quarantined").is_file()
    if sourced:
        result = subprocess.run(["sh", "-ec", '. "$HOME/.local/bin/env"; . "$HOME/.local/bin/env"; printf %s "$PATH"'],
                                capture_output=True, text=True, check=True, env={"HOME": str(tmp_path / "root"), "PATH": "/bin"})
        assert result.stdout == f"{bindir}:/bin"
    else:
        assert (bindir / "env").read_text() == "fixture"


def test_uncontrollable_sentinel_fails_the_shell_command(tmp_path):
    (tmp_path / "logs/verifier/reward.txt").mkdir(parents=True)
    assert run_pregrade(tmp_path, "").returncode != 0


@pytest.mark.parametrize(("name", "contents", "found"), [
    ("pytest.ini", "", True), (".pytest.toml", "", True), ("tox.ini", "[pytest]", True),
    ("setup.cfg", "[tool:pytest]", True), ("pyproject.toml", "[tool.pytest.ini_options]", True),
    ("pyproject.toml", "[project]", False), ("sub/pytest.ini", "[pytest]", False),
])
def test_stop_file_respects_task_pytest_config(tmp_path, name, contents, found):
    put(tmp_path, name, contents)
    assert has_pytest_config([tmp_path]) == found


def make_verifier(tmp_path, **kwargs):
    paths = TaskPaths(tmp_path / "task")
    task = SimpleNamespace(paths=paths, config=TaskConfig())
    trial = TrialPaths(tmp_path / "trial")
    trial.mkdir()
    env = SimpleNamespace(os=TaskOS.LINUX, capabilities=SimpleNamespace(mounted=True), exec=AsyncMock(), upload_dir=AsyncMock())
    return AgentPickVerifier(task=task, trial_paths=trial, environment=env, workdir="work dir", **kwargs)


@pytest.mark.parametrize(("step", "step_script", "config"), [
    (None, False, None), ("one", True, None), ("one", False, "pytest.ini"), ("one", True, "pyproject.toml"),
])
async def test_harbor_upload_order_permissions_and_script_execution(tmp_path, monkeypatch, step, step_script, config):
    staging_root = tmp_path / "staging"
    staging_root.mkdir()
    alias = tmp_path / "staging-link"
    alias.symlink_to(staging_root, target_is_directory=True)
    monkeypatch.setattr(tempfile, "tempdir", str(alias))
    verifier = make_verifier(tmp_path, step_name=step)
    paths = verifier.task.paths
    shared, overlay = paths.tests_dir, paths.step_tests_dir("one")
    original = '#!/bin/sh\npython3 -m json.tool --help >/dev/null || exit 1\nprintf %s SHARED > "$REWARD"\n'
    shared_script = put(shared, "test.sh", original.replace("SHARED", "0.25"))
    shared_script.chmod(0o555)
    expected_dirs = [shared]
    if step:
        expected_dirs.append(overlay)
        put(overlay, "step_data")
    if step_script:
        step_main = put(overlay, "bin/main", original.replace("SHARED", "0.75"))
        step_main.chmod(0o551)
        (overlay / "test.sh").symlink_to("bin/main")
    if config:
        config_content = "[pytest]\naddopts=-q\n" if config == "pytest.ini" else "[tool.pytest.ini_options]\n"
        put(shared if config == "pytest.ini" else overlay, config, config_content)
    put(shared, "fixture").chmod(0o640)
    (shared / "fixture-link").symlink_to("fixture")
    before = {p: (p.read_bytes(), p.lstat().st_mode) for d in expected_dirs for p in d.rglob("*") if p.is_file()}

    sandbox = tmp_path / "sandbox"
    (sandbox / "logs").mkdir(parents=True)
    (sandbox / "logs/verifier").symlink_to(verifier.trial_paths.verifier_dir, target_is_directory=True)
    uploads = []
    async def upload(*, source_dir, target_dir):
        assert target_dir == "/tests" and not source_dir.is_relative_to(paths.task_dir)
        assert source_dir.is_relative_to(alias)
        uploads.append(source_dir)
        target = sandbox / "tests"
        target.mkdir(exist_ok=True)
        subprocess.run(["cp", "-a", str(source_dir) + "/.", str(target)], check=True)
        if source_dir == uploads[0]:
            assert (source_dir / "fixture-link").readlink() == Path("fixture")
            assert stat.S_IMODE((source_dir / "fixture").stat().st_mode) == 0o640

    async def execute(command, **kw):
        res = run_shell(sandbox, command, {"REWARD": str(verifier.trial_paths.reward_text_path)})
        assert res.returncode == 0, res.stderr
        return SimpleNamespace(return_code=res.returncode)

    validate = Mock(wraps=paths.validate_input_tree)
    monkeypatch.setattr(paths, "validate_input_tree", validate)
    verifier.environment.exec.side_effect = execute
    verifier.environment.upload_dir.side_effect = upload
    assert (await verifier.verify()).rewards == {"reward": 0.75 if step_script else 0.25}
    assert all(not d.parent.exists() for d in uploads)
    assert [call.args[0] for call in validate.call_args_list][-len(expected_dirs):] == expected_dirs
    assert len(uploads) == len(expected_dirs)
    remote = sandbox / "tests"
    assert 'runpy.run_module("json.tool"' in (remote / "test.sh").read_text()
    if step_script:
        assert (remote / "test.sh").readlink() == Path("bin/main")
    else:
        assert not (remote / "test.sh").is_symlink()
    assert not list(remote.rglob(".agentpick-*"))
    if config:
        assert (remote / config).read_text() == config_content
    assert (remote / "pytest.ini").is_file() == (config != "pyproject.toml")
    if not config:
        assert (remote / "pytest.ini").read_bytes() == b"[pytest]\n"
    assert before == {p: (p.read_bytes(), p.lstat().st_mode) for d in expected_dirs for p in d.rglob("*") if p.is_file()}


async def test_external_task_local_script_link_and_upload_failure(tmp_path):
    verifier = make_verifier(tmp_path)
    paths = verifier.task.paths
    target = put(paths.task_dir, "shared/grader", "#!/bin/sh\npython -m pytest\n")
    target.chmod(0o555)
    paths.tests_dir.mkdir()
    (paths.tests_dir / "test.sh").symlink_to(target)
    verifier.environment.exec.return_value.return_code = 0
    captured = []

    async def upload(*, source_dir, target_dir):
        captured.append(source_dir)
        link = source_dir / "test.sh"
        assert link.is_symlink() and link.resolve().is_relative_to(source_dir)
        assert "runpy.run_module" in link.read_text()
        assert stat.S_IMODE(link.stat().st_mode) == 0o555
        raise OSError("fixture upload failed")

    verifier.environment.upload_dir.side_effect = upload
    with pytest.raises(AddTestsDirError) as exc:
        await verifier.verify()
    assert isinstance(exc.value.__cause__, OSError)
    assert captured and not captured[0].parent.exists()
    assert (paths.tests_dir / "test.sh").readlink() == target
    assert target.read_text() == "#!/bin/sh\npython -m pytest\n"


async def test_invalid_input_tree_is_rejected_before_sandbox_access(tmp_path):
    verifier = make_verifier(tmp_path)
    root = verifier.task.paths.tests_dir
    put(root, "test.sh")
    (root / "fixture").symlink_to(put(tmp_path, "outside"))
    with pytest.raises(AddTestsDirError) as exc:
        await verifier.verify()
    assert isinstance(exc.value.__cause__, ValueError)
    verifier.environment.exec.assert_not_awaited()
    verifier.environment.upload_dir.assert_not_awaited()


async def test_missing_host_script_or_image_owned_tests(tmp_path):
    verifier = make_verifier(tmp_path)
    assert (await verifier.verify()).rewards == {"reward": 0.0}
    verifier.environment.exec.assert_not_awaited()
    verifier._skip_tests_upload = True
    verifier.environment.exec.return_value.return_code = 0
    # Image-owned verifier runs, but our empty mounted trial has no reward file.
    assert (await verifier.verify()).rewards == {"reward": 0.0}
    verifier.environment.upload_dir.assert_not_awaited()
    prepare, chmod, execute = verifier.environment.exec.await_args_list
    assert "rm -rf /tests" not in prepare.kwargs["command"] and "B=\"$HOME/.local/bin\"" not in prepare.kwargs["command"]
    assert "sentinel-" in prepare.kwargs["command"] and "rm -rf /root/.cache/pip" in prepare.kwargs["command"]
    assert "chmod +x" in chmod.kwargs["command"] and "/tests/test.sh" in execute.kwargs["command"]


async def test_non_linux_delegates_to_harbor(tmp_path):
    verifier = make_verifier(tmp_path)
    verifier.environment.os = TaskOS.WINDOWS
    put(verifier.task.paths.tests_dir, "test.bat")
    verifier.trial_paths.reward_text_path.write_text("0.5")
    assert (await verifier.verify()).rewards == {"reward": 0.5}
    verifier.environment.exec.assert_awaited_once()
    assert "cmd /c" in verifier.environment.exec.await_args.kwargs["command"]
    assert verifier.environment.upload_dir.await_args.kwargs["source_dir"] == verifier.task.paths.tests_dir


async def test_unreplaced_sentinel_scores_zero_and_staging_is_removed(tmp_path):
    verifier = make_verifier(tmp_path)
    put(verifier.task.paths.tests_dir, "test.sh", "#!/bin/sh\ntrue\n")
    sandbox = tmp_path / "sandbox"
    (sandbox / "logs").mkdir(parents=True)
    (sandbox / "logs/verifier").symlink_to(verifier.trial_paths.verifier_dir)
    verifier.trial_paths.reward_text_path.write_text("1")
    async def execute(command, **kwargs):
        if kwargs.get("timeout_sec"):
            assert run_shell(sandbox, command).returncode == 0
        return SimpleNamespace(return_code=0)
    verifier.environment.exec.side_effect = execute
    assert (await verifier.verify()).rewards == {"reward": 0.0}
    assert verifier.trial_paths.reward_text_path.read_text().startswith("tmax-sentinel-")
    assert not verifier.environment.upload_dir.await_args.kwargs["source_dir"].parent.exists()


def test_quarantine_leaves_redirected_local_bin_untouched(tmp_path):
    installed = put(tmp_path, "tools/python3")
    bindir = tmp_path / "root/.local/bin"
    bindir.parent.mkdir(parents=True)
    bindir.symlink_to(installed.parent, target_is_directory=True)
    assert run_pregrade(tmp_path, "").returncode != 0
    assert installed.read_text() == "fixture"


def test_upstream_guard_switches_leave_task_files_in_place(monkeypatch, tmp_path):
    for flag in ("TMAX_VERIFIER_INI_STOP", "TMAX_CLEAN_TESTS_DIR", "TMAX_VERIFIER_UV_SANITIZE"):
        monkeypatch.setenv(flag, "0")
    for name in ("pytest.ini", "tmp/library.py", "tests/old", "root/.local/bin/python3"):
        put(tmp_path, name)
    assert run_pregrade(tmp_path, "python -m pytest /tmp/test_task.py").returncode == 0
    assert all((tmp_path / name).exists() for name in ("pytest.ini", "tmp/library.py", "tests/old", "root/.local/bin/python3"))


@pytest.mark.parametrize("step_name", [None, "one"])
async def test_harbor_custom_factory_keeps_image_bundled_tests(tmp_path, step_name):
    from harbor.models.trial.config import VerifierConfig
    from harbor.verifier.factory import VerifierFactory

    verifier = make_verifier(tmp_path)
    bundled = {"environment": {"docker_image": "fixture-verifier"}}
    fields = {"steps": [{"name": "one", "verifier": bundled}]} if step_name else {"verifier": bundled}
    verifier.task.config = TaskConfig.model_validate(fields)
    verifier = VerifierFactory.create_verifier_from_config(
        VerifierConfig(import_path="agentic_critic.agentpick_verifier:AgentPickVerifier", kwargs={"workdir": "/app"}),
        task=verifier.task, trial_paths=verifier.trial_paths, environment=verifier.environment,
        step_name=step_name, skip_tests_upload=True,
    )
    verifier.environment.exec.return_value.return_code = 0
    assert verifier._skip_tests_upload
    assert (await verifier.verify()).rewards == {"reward": 0.0}
    verifier.environment.upload_dir.assert_not_awaited()
    prepare = verifier.environment.exec.await_args_list[0].kwargs["command"]
    assert "rm -rf /tests" not in prepare and "sentinel-" in prepare
