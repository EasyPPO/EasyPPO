"""Session-scoped tmux controls for Harbor 0.24's Terminus-2 agent."""

import re
import shlex
from pathlib import PurePosixPath

try:
    from grpclib.exceptions import StreamTerminatedError
    from modal.exception import ConnectionError as ModalConnectionError
    from modal.exception import ExecTimeoutError
except ImportError:  # Docker-only Harbor installations
    _READ_ERRORS = (ConnectionError, TimeoutError)
else:
    _READ_ERRORS = (ConnectionError, TimeoutError, ModalConnectionError, ExecTimeoutError, StreamTerminatedError)


_CONTROL_ECHO = re.compile(r"\^[A-Z\\\[\]]")
_KEY_NAME = re.compile(r"[CMS]-.+|Enter|Escape|Space|Tab|BTab|BSpace|Up|Down|Left|Right|Home|End|IC|DC|NPage|PPage|PageUp|PageDown|F\d+|KP.+")
_PANE_SHELL = "env DEBIAN_FRONTEND=noninteractive bash --login +o histexpand -o ignoreeof"
_MISSING_SOCKET = ("error connecting to ", "no server running on ", "failed to connect to server")
# FIONREAD and TCIFLUSH on the pane's tty. Neither helper takes ownership of it.
_QUEUE = """{ perl -MFcntl -e 'sysopen(F,$ARGV[0],O_RDWR|O_NOCTTY) or exit 1;
$b=pack("i",0); ioctl(F,0x541b,$b) or exit 1; print unpack("i",$b)' "$tty" ||
python3 -c 'import fcntl,os,struct,sys,termios; fd=os.open(sys.argv[1],os.O_RDWR|os.O_NOCTTY);
print(struct.unpack("i",fcntl.ioctl(fd,termios.FIONREAD,bytes(4)))[0])' "$tty"; } 2>/dev/null"""
_FLUSH = """{ perl -MFcntl -MPOSIX -e 'sysopen(F,$ARGV[0],O_RDWR|O_NOCTTY) or exit 1;
POSIX::tcflush(fileno(F),POSIX::TCIFLUSH()) or exit 1' "$tty" ||
python3 -c 'import os,sys,termios; termios.tcflush(os.open(sys.argv[1],os.O_RDWR|os.O_NOCTTY),termios.TCIFLUSH)' "$tty"; } 2>/dev/null"""


# A continuation prompt line. Characters typed ahead of the shell sometimes land
# in front of the prompt ("a>     ast = parse(...)"), hence up to 3 of them.
_ECHO_LINE = re.compile(r"^.{0,3}?> ?(.*)$")


def _collapse_echo(text: str, typed: str, min_lines: int = 3) -> tuple[str, int]:
    """Replace runs of echoed heredoc/continuation lines with one marker.

    A line is echo when it is a continuation prompt (">" or "> X", see
    _ECHO_LINE) and X is a line in ``typed``. The
    run's last line (the closing delimiter) is kept, and a run that ends the
    text is left whole: the shell is still waiting for input there, which the
    model must see. Returns the text and how many lines were removed."""
    if min_lines <= 0 or not typed:
        return text, 0
    typed_lines = {line.rstrip() for line in typed.split("\n")}
    lines = text.split("\n")
    last = len(lines) - 1
    while last >= 0 and not lines[last].strip():
        last -= 1

    def is_echo(line: str) -> bool:
        m = _ECHO_LINE.match(line)
        return m is not None and m.group(1).rstrip() in typed_lines

    out: list[str] = []
    removed = 0
    i = 0
    while i < len(lines):
        j = i
        # A blank line between echo lines is one too (a blank heredoc line).
        while j < len(lines) and (
            is_echo(lines[j])
            or (j > i and not lines[j] and j + 1 < len(lines) and is_echo(lines[j + 1]))
        ):
            j += 1
        if j - i - 1 >= min_lines and j - 1 < last:
            n = j - i - 1
            out.append(f"[{n} lines you typed were echoed back; omitted]")
            out.append(lines[j - 1])
            removed += n
            i = j
        elif j > i:
            out.extend(lines[i:j])
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out), removed


class TerminusTmuxEnvironment:
    """Delegate Harbor environment operations, scoping only the agent's tmux clients."""

    def __init__(self, environment, session_name):
        self._environment = environment
        self._target = shlex.quote(session_name)
        self.directory = None
        self.server = self.pane = self.socket = self.starttime = self.pane_starttime = ""
        self._foreground = ""
        self._unanswered = 0
        self._interrupted = False
        self._held_bytes = 0
        self._previous_typed = ""
        self._typed = ""
        self._screen = ""
        self._notes = []

    def __getattr__(self, name):
        return getattr(self._environment, name)

    async def prepare(self):
        result = await self._environment.exec(
            "mktemp -d /usr/lib/tmux-XXXXXXXX 2>/dev/null || mktemp -d /var/tmp/tmux-XXXXXXXX",
            user=self.default_user,
        )
        directory = (result.stdout or "").strip()
        if result.return_code or not re.fullmatch(r"/(?:usr/lib|var/tmp)/tmux-[a-zA-Z0-9]+", directory):
            raise RuntimeError(f"Could not create private tmux directory: {result.stderr}")
        self.directory = directory

    async def _raw(self, command, *, env=None, **kwargs):
        # Keep the per-trial socket path out of Harbor's Modal Secret cache.
        if self.directory is not None:
            command = f"export TMUX_TMPDIR={shlex.quote(self.directory)}\n{command}"
        if env is not None:
            kwargs["env"] = env
        result = await self._environment.exec(command, **kwargs)
        # Harbor Docker combines stderr with stdout. Keep the send guard's
        # header on stdout so recovery retries only the failed tmux client.
        if result.return_code and result.stderr is None and result.stdout:
            line, sep, body = result.stdout.partition("\n")
            if sep and re.fullmatch(r"\d*\|\d+\|\d+\|(?:INT|QUIT|TERM|KILL|held)?", line):
                result.stdout, result.stderr = line + sep, body
            else:
                result.stdout, result.stderr = "", result.stdout
        return result

    async def bind(self):
        info = await self._raw(
            f"tmux display-message -p -t {self._target} '#{{pid}} #{{pane_pid}} #{{socket_path}}'",
            user=self.default_user,
        )
        fields = (info.stdout or "").strip().split()
        socket_pattern = re.escape(self.directory) + r"/tmux-\d+/default"
        if (
            info.return_code
            or len(fields) != 3
            or not all(x.isdecimal() for x in fields[:2])
            or not re.fullmatch(socket_pattern, fields[2])
        ):
            raise RuntimeError(f"Could not identify private tmux session: {fields!r}")
        self.server, self.pane, self.socket = fields
        result = await self._raw(f"{self._read_starttime(self.server)} && {self._read_starttime(self.pane)}", user=self.default_user)
        times = (result.stdout or "").split()
        if result.return_code or len(times) != 2 or not all(x.isdecimal() for x in times):
            raise RuntimeError("Could not identify original tmux process start times")
        self.starttime, self.pane_starttime = times

    @staticmethod
    def _read_starttime(pid):
        return f"sed 's/.*) //' /proc/{pid}/stat | cut -d ' ' -f 20"

    async def _repair_socket(self):
        parent = shlex.quote(str(PurePosixPath(self.socket).parent))
        socket = shlex.quote(self.socket)
        result = await self._raw(
            f"""set -e
[ "$({self._read_starttime(self.server)})" = {self.starttime} ] || exit 2
umask 077
[ ! -e {socket} ] && [ ! -L {socket} ] || exit 1
[ ! -L {self.directory} ] && [ ! -L {parent} ] || exit 1
mkdir -p {parent} && chmod 700 {self.directory} {parent}
kill -USR1 {self.server}
for attempt in 1 2 3 4 5; do
    [ -S {socket} ] &&
        [ "$(tmux display-message -p -t {self._target} '#{{pid}} #{{pane_pid}}' 2>/dev/null || true)" = '{self.server} {self.pane}' ] && exit 0
    sleep 0.1
done
exit 1""",
            user=self.default_user,
        )
        if result.return_code == 2:
            return False  # The original session ended. Let Harbor report the failed client.
        if result.return_code:
            raise RuntimeError("Could not restore original private tmux socket and pane")
        return True

    async def exec(self, command, **kwargs):
        if command.startswith("export TERM=xterm-256color && export SHELL=/bin/bash && tmux new-session "):
            slot = f"-s {self._target} 'bash --login' \\;"
            command = command.replace(slot, f"-s {self._target} {shlex.quote(_PANE_SHELL)} \\;", 1)
        # Harbor batches short keys, and uses a staged file for a large literal.
        send = command.startswith("tmux send-keys -t ")
        paste = command.startswith("tmux load-buffer -b ") and " && tmux paste-buffer " in command
        if self.pane and (send or paste):
            return await self._deliver(command, paste, kwargs)
        result = await self._raw(command, **kwargs)
        if self.pane and command.startswith("tmux has-session ") and self._missing_socket(result):
            if await self._repair_socket():
                result = await self._raw(command, **kwargs)
        return result

    def track_pastes(self, paste_key):
        # Harbor has the literal here. At exec() time only its staged pathname remains.
        async def paste(key, action):
            held_before = self._held_bytes
            await paste_key(key, action)
            if self._held_bytes == held_before:
                self._typed += key

        return paste

    def _missing_socket(self, result):
        error = (result.stderr or "").strip()
        return result.return_code and error.startswith(_MISSING_SOCKET) and self.socket and self.socket in error

    async def _deliver(self, command, paste, kwargs):
        tokens = shlex.split(command.partition(" && tmux paste-buffer ")[0] if paste else command)
        keys = [] if paste else tokens[tokens.index("--") + 1 :]
        signals = {"C-c": "INT", "C-\\": "QUIT"}
        interrupt = next((signals[key] for key in keys if key in signals), "")
        typed = "".join(
            "\n" if key in ("Enter", "C-m") else key
            for key in keys
            if key in ("Enter", "C-m") or not _KEY_NAME.fullmatch(key)
        )
        size = f"$(wc -c < {shlex.quote(tokens[4])})" if paste else str(len(typed.encode()))
        # Probe, guard and deliver in one sandbox exec. Only the pane's foreground
        # process group can receive a signal. Leave tmux's own login shell alone.
        level = ("INT", "TERM", "KILL")[min(max(self._unanswered - 2, 0), 2)]
        escalation = level if self._unanswered >= 2 and interrupt else ""
        guard = f"""pp={self.pane}
fg=$(sed 's/.*) //' /proc/$pp/stat 2>/dev/null | cut -d ' ' -f 6)
case "$fg" in ""|0|1|*[!0-9]*|"$pp") fg=;; esac
q=0; action=; size={size}
if [ -n "$fg" ]; then
    tty=$(readlink /proc/$pp/fd/0)
    q=$({_QUEUE}) || q=0
    if [ -n '{interrupt}' ]; then
        sig=
        if [ "$q" -ge 3000 ]; then sig='{interrupt}'; fi
        if [ "$fg" = '{self._foreground}' ] && [ -n '{escalation}' ]; then sig='{escalation}'; fi
        if [ -n "$sig" ]; then
            if [ "$({self._read_starttime(self.pane)})" = {self.pane_starttime} ] &&
               [ "$(sed 's/.*) //' /proc/$pp/stat | cut -d ' ' -f 6)" = "$fg" ]; then
                {_FLUSH}
                kill -s "$sig" -- "-$fg" 2>/dev/null && action=$sig
            fi
        fi
    elif [ "$size" -gt 0 ] && [ "$q" -gt 0 ] && [ $((q + size)) -ge 3000 ]; then action=held
    fi
fi
if [ {self._held_bytes} -gt 0 ] && [ -z '{interrupt}' ] && [ "$size" -gt 0 ]; then action=held; fi
printf '%s|%s|%s|%s\n' "$fg" "$q" "$size" "$action"
[ "$action" = held ] || {{ {command}; }}"""
        result = await self._raw(guard, **kwargs)
        if self._missing_socket(result) and await self._repair_socket():
            # tmux explicitly failed to connect. Replay just the client: the guard
            # may already have signalled the foreground process. A lost write receipt
            # raises from _raw and never reaches this branch.
            retry = await self._raw(command, **kwargs)
            retry.stdout = (result.stdout or "") + (retry.stdout or "")
            result = retry
        if result.return_code:
            return result
        header, _, result.stdout = (result.stdout or "").partition("\n")
        fg, unread, size, action = header.split("|")
        if fg and not fg.isdecimal():
            raise RuntimeError(f"Invalid pane foreground process group: {fg!r}")
        if fg != self._foreground:
            self._foreground, self._unanswered, self._interrupted = fg, 0, False
        if interrupt and fg:
            self._interrupted = True
        if action == "held":
            self._held_bytes += int(size)
        else:
            self._typed += typed
        if action in ("INT", "QUIT", "TERM", "KILL"):
            self._notes.append(f"Foreground process group {fg} was unresponsive. Sent SIG{action} ({unread} unread input bytes).")
        return result

    async def observe(self, command, **kwargs):
        try:
            result = await self._raw(command, **kwargs)
        except _READ_ERRORS:
            result = await self._raw(command, **kwargs)
        else:
            if not result.return_code and not (result.stdout or "").strip():
                # A successful capture always includes the pane state header.
                result = await self._raw(command, **kwargs)
        if self._missing_socket(result) and await self._repair_socket():
            result = await self._raw(command, **kwargs)
        return result

    def finish_observation(self, output, screen, *, incremental, scrolled):
        screen = _CONTROL_ECHO.sub("", screen).rstrip()
        typed = set(line.strip() for line in self._typed.splitlines())
        changed = scrolled or screen != self._screen
        if incremental:
            changed = changed and any(line.strip() and line.strip() not in typed for line in _CONTROL_ECHO.sub("", output).splitlines())
        if changed:
            self._unanswered = 0
        elif self._interrupted:
            self._unanswered += 1
        if self._held_bytes:
            self._notes.append(f"Held {self._held_bytes} input bytes because the foreground program has unread input. Wait or interrupt it with C-c.")
        note = "\n\nTerminal recovery: " + " ".join(self._notes) if self._notes else ""
        if incremental:
            output, _ = _collapse_echo(output, "\n".join(filter(None, (self._previous_typed, self._typed))))
        self._previous_typed, self._typed = self._typed, ""
        self._screen, self._held_bytes, self._interrupted = screen, 0, False
        self._notes.clear()
        return output + note
