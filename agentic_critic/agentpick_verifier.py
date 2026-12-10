"""Harbor verifier for the published AgentPick reward.txt contract."""

import math
import os
import re
import shlex
import shutil
import tempfile
import uuid
from copy import copy
from pathlib import Path

from harbor.models.task.config import TaskOS
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.verifier.result import VerifierResult
from harbor.verifier.verifier import AddTestsDirError, RewardFileNotFoundError, Verifier


# TMAX grading guards adapted from TorchTitan (BSD-3-Clause, see NOTICE).
_PY_MAIN = (
    r'(?P<py>"\$\{?\w*PY\w*\}?"|\$\{?\w*PY\w*\}?|(?<![\w./-])(?:/[\w.+-]+)*/?python[\d.]*)'
    r'(?P<opts>(?:[ \t]+-[bBdEiOqsSuv]+)*)[ \t]+-m[ \t]+(?P<mod>[A-Za-z_][\w.]*)(?=[\s;&|]|$)'
)
# Skip shell literals and comments as units. A quoted interpreter variable is
# recognized before the general quote case. Heredoc bodies are data, too.
_SHELL_TOKEN = re.compile(
    r"""(?<![^\s;|&()])\#[^\n]*|(?<!<)<<(?P<tabs>-?)(?!<)[ \t]*(?P<quote>['"]?)(?P<tag>[\w.-]+)(?P=quote)"""
    + "|" + _PY_MAIN + r"""|'[^']*'|"(?:\\[\s\S]|[^"\\])*"|\\[\s\S]|\n""",
    re.IGNORECASE,
)
_SAFE_MAIN_PREFIX = (
    'import os, sys; cwd = os.getcwd(); sys.path[:] = [p for p in sys.path if os.path.realpath(p) != cwd] + [cwd]; '
    'import runpy; runpy.run_module("{mod}", run_name="__main__", alter_sys=True)'
)


def safe_python_main(test_sh: str) -> tuple[str, int]:
    """Move cwd behind installed modules for the verifier's Python -m invocations."""
    pieces = []
    end = pos = count = 0
    heredocs = []
    while match := _SHELL_TOKEN.search(test_sh, pos):
        pos = match.end()
        if match["py"]:
            pieces.extend((test_sh[end:match.start()], f"{match['py']}{match['opts']} -c '{_SAFE_MAIN_PREFIX.format(mod=match['mod'])}'"))
            end = pos
            count += 1
        elif match["tag"]:
            heredocs.append((match["tag"], match["tabs"]))
        elif match[0] == "\n" and heredocs:
            for tag, tabs in heredocs:
                terminator = re.compile(r"^" + (r"\t*" if tabs else "") + re.escape(tag) + r"\r?$", re.MULTILINE)
                closing = terminator.search(test_sh, pos)
                pos = min(closing.end() + 1, len(test_sh)) if closing else len(test_sh)
            heredocs.clear()
    return "".join(pieces) + test_sh[end:], count


_INI_STOP = "[pytest]\n"
_CONFIG_FILES = ("pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml")
_CONFIG_SECTIONS = {"pyproject.toml": "[tool.pytest", "tox.ini": "[pytest]", "setup.cfg": "[tool:pytest]"}


def has_pytest_config(source_dirs):
    """Inspect the top-level files visible after Harbor's ordered uploads."""
    for name in (*_CONFIG_FILES, *_CONFIG_SECTIONS):
        for source in reversed(source_dirs):
            path = source / name
            if path.exists() or path.is_symlink():
                if name in _CONFIG_FILES or (path.is_file() and _CONFIG_SECTIONS[name] in path.read_text(errors="replace")):
                    return True
                break
    return False


def _ini_stop_enabled():
    return os.getenv("TMAX_VERIFIER_INI_STOP", "1") != "0"


_QUARANTINE_SH = f"""
for d in / /tmp; do
    for name in conftest.py {shlex.join(_CONFIG_FILES)}; do
        quarantine "${{d%/}}/$name"
    done
    for spec in {shlex.join([f"{name}:{section}" for name, section in _CONFIG_SECTIONS.items()])}; do
        p="${{d%/}}/${{spec%%:*}}"
        if [ -f "$p" ] && grep -qF "${{spec#*:}}" "$p"; then quarantine "$p"; fi
    done
done
"""
_TMP_TESTS_RE = re.compile(r"/tmp/[\w./-]*test[\w.-]*\.py\b")
_TMP_IMPORTABLE_QUARANTINE_SH = """
for p in /tmp/*.py /tmp/*.pyc /tmp/*.so /tmp/*/__init__.py /tmp/*/__init__.pyc; do
    [ -f "$p" ] || continue
    case "$p" in /tmp/*/__init__.py|/tmp/*/__init__.pyc) p=${p%/*};; esac
    case "$p" in /tmp/daytona_*|*.tmax-quarantined) continue;; esac
    quarantine "$p"
done
"""
_UV_ENV_SOURCE_RE = re.compile(r"\.local/bin/env\b")
_UV_INSTALLER_RE = re.compile(r"astral\.sh/uv/\d+\.\d+\.\d+/install\.sh")
_UV_ENV_WRITE_SH = """
mkdir -p "$B"
rm -f "$B/env.fish"
fresh=$(mktemp "$B/.env.XXXXXXXX")
cat > "$fresh" <<'TMAX_UV_ENV'
#!/bin/sh
case ":${PATH}:" in
    *:"$HOME/.local/bin":*) ;;
    *) export PATH="$HOME/.local/bin:$PATH" ;;
esac
TMAX_UV_ENV
chmod 644 "$fresh"
rm -f "$B/env"
mv -f "$fresh" "$B/env"
"""
_UV_BINS_REMOVE_SH = 'rm -f "$B/uv" "$B/uvx"\n'
_LOCAL_BIN_QUARANTINE_SH = """
for p in "$B"/* "$B"/.[!.]* "$B"/..?*; do
    case "${p##*/}" in env|uv|uvx|*.tmax-quarantined) continue;; esac
    quarantine "$p"
done
"""


def uv_sanitize_command(test_sh):
    if os.getenv("TMAX_VERIFIER_UV_SANITIZE", "1") == "0":
        return ""
    # Refuse a redirected local-bin tree before moving any entries as root.
    command = 'B="$HOME/.local/bin"\n[ ! -L "$HOME/.local" ] && [ ! -L "$B" ] || exit 1\n'
    if _UV_ENV_SOURCE_RE.search(test_sh):
        command += _UV_ENV_WRITE_SH
    if _UV_INSTALLER_RE.search(test_sh):
        command += _UV_BINS_REMOVE_SH
    return command + _LOCAL_BIN_QUARANTINE_SH


def _pre_grade_command(workdir, test_sh, nonce):
    # Use system utilities even when the sandbox put ~/.local/bin first on PATH.
    command = """set -e
export PATH=/usr/sbin:/usr/bin:/sbin:/bin
quarantine() {
    [ -e "$1" ] || [ -L "$1" ] || return 0
    dest="$1.tmax-quarantined"
    n=0
    while [ -e "$dest" ] || [ -L "$dest" ]; do
        n=$((n + 1))
        dest="$1.$n.tmax-quarantined"
    done
    mv -f "$1" "$dest"
    printf 'TMAX_QUARANTINED %s\\n' "$1"
}
rm -rf /root/.cache/pip /home/*/.cache/pip 2>/dev/null || true
"""
    if test_sh is not None:  # A separate verifier image owns its tests and tools.
        if os.getenv("TMAX_CLEAN_TESTS_DIR", "1") == "1":
            command += "chattr -R -i /tests 2>/dev/null || true\nrm -rf /tests\n"
        if _ini_stop_enabled():
            command += _QUARANTINE_SH
            if _TMP_TESTS_RE.search(test_sh):
                command += _TMP_IMPORTABLE_QUARANTINE_SH
        command += uv_sanitize_command(test_sh)
    return command + (
        f"mkdir -p {shlex.quote(workdir)} /logs/verifier && cd /logs/verifier || exit 1\n"
        "chattr -R -i /logs/verifier 2>/dev/null || true\n"
        "chattr -i . reward.txt ctrf.json 2>/dev/null || true\n"
        "rm -f reward.txt ctrf.json && "
        f'printf %s {nonce} > reward.txt && test "$(cat reward.txt)" = {nonce}'
    )


class _StagedUploads:
    """Let Harbor validate and resolve the original task, then upload its private copies."""

    def __init__(self, environment, directories):
        self._environment = environment
        self._directories = directories

    def __getattr__(self, name):
        return getattr(self._environment, name)

    async def upload_dir(self, *, source_dir, target_dir):
        await self._environment.upload_dir(source_dir=self._directories[source_dir], target_dir=target_dir)


def _stage_tests(root, sources, script_dir, script, test_sh):
    directories = {}
    stop = _ini_stop_enabled() and not has_pytest_config(sources)
    for i, source in enumerate(sources):
        dest = root / str(i)
        dest.mkdir()
        if stop and source == sources[-1]:
            (dest / "pytest.ini").write_text(_INI_STOP)
        shutil.copytree(source, dest, symlinks=True, dirs_exist_ok=True)
        directories[source] = dest

    if os.getenv("TMAX_VERIFIER_SAFE_MAIN", "1") != "0":
        rewritten, count = safe_python_main(test_sh)
        if count:
            staged = directories[script_dir]
            target = staged / script.relative_to(script_dir)
            private_target = target.resolve().is_relative_to(staged.resolve())
            if private_target:
                target = target.resolve()
            parent_mode = target.parent.stat().st_mode
            target.parent.chmod(parent_mode | 0o700)
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".agentpick-", delete=False) as f:
                    f.write(rewritten.encode("utf-8", "surrogateescape"))
                replacement = Path(f.name)
                shutil.copystat(script, replacement)
                if private_target:
                    replacement.replace(target)
                else:
                    # An absolute or out-of-tree script link must travel with its
                    # trusted target. Rebind only the uploaded link to that copy.
                    target.unlink()
                    target.symlink_to(replacement.name)
            finally:
                target.parent.chmod(parent_mode)
    return directories


class AgentPickVerifier(Verifier):
    def __init__(self, *, workdir, skip_tests_upload=None, **kwargs):
        super().__init__(skip_tests_upload=bool(skip_tests_upload), **kwargs)
        self.workdir = workdir
        if skip_tests_upload is None:
            # Harbor 0.24's factory omits this argument for custom verifiers.
            config = self.task.config
            step = next((s for s in config.steps or () if s.name == self.step_name), None)
            definition = resolve_verifier_environment_definition(config, self.task.paths, step)
            self._skip_tests_upload = definition is not None and definition.bundled_tests

    async def verify(self):
        try:
            sources, script_dir, script = self._resolve_tests()
        except FileNotFoundError as exc:
            self.logger.warning("AgentPick verifier script missing: %s", exc)
            return VerifierResult(rewards={"reward": 0.0})
        try:
            if self.environment.os != TaskOS.LINUX:
                return await super().verify()
            if self._skip_tests_upload:
                return await self._grade(None)
            with tempfile.TemporaryDirectory(prefix="agentpick-tests-") as tmp:
                try:
                    for source in sources:
                        self.task.paths.validate_input_tree(source)
                    test_sh = script.read_bytes().decode("utf-8", "surrogateescape")
                    directories = _stage_tests(Path(tmp), sources, script_dir, script, test_sh)
                except (OSError, ValueError) as exc:
                    raise AddTestsDirError("Failed to stage AgentPick tests") from exc
                verifier = copy(self)
                verifier.environment = _StagedUploads(self.environment, directories)
                return await verifier._grade(test_sh)
        except RewardFileNotFoundError:
            return VerifierResult(rewards={"reward": 0.0})

    async def _grade(self, test_sh):
        command = _pre_grade_command(self.workdir, test_sh, f"tmax-sentinel-{uuid.uuid4().hex}")
        prepared = await self.environment.exec(command=command, user="root", timeout_sec=60)
        if prepared.return_code == 124:
            raise RuntimeError("AgentPick pre-grade command timed out")
        if prepared.return_code:
            self.logger.warning("AgentPick pre-grade command failed with status %s", prepared.return_code)
            return VerifierResult(rewards={"reward": 0.0})
        return await super().verify()

    def _parse_reward_text(self):
        try:
            with self.trial_paths.reward_text_path.open() as stream:
                reward = float(stream.readline().strip())
        except (FileNotFoundError, ValueError):
            reward = 0.0
        return {"reward": max(0.0, min(1.0, reward)) if math.isfinite(reward) else 0.0}

    def _parse_reward_json(self):
        # The published grader reads only reward.txt, even when other outputs coexist.
        return self._parse_reward_text()
