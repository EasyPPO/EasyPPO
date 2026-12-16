"""Local Docker transport and cancellation handling for Harbor 0.24."""

import asyncio
import logging

from harbor.environments.docker.docker import DockerEnvironment

from agentic_critic.terminal_env import finish_write

logger = logging.getLogger(__name__)
_EXEC_STARTED = "__easyppo_docker_exec_started__"


class DockerTransportError(RuntimeError):
    """Compose returned an error before the container shell ran the command."""


class TerminalDockerEnvironment(DockerEnvironment):
    _stop_task: asyncio.Task | None = None

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        # Compose merges both streams and returns the same exit codes for
        # client errors and task failures. Only the guest shell emits this line.
        if not self._is_windows_container:
            command = f"printf '{_EXEC_STARTED}\\n'\n{command}"
        result = await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)
        if not self._is_windows_container:
            output = result.stdout or ""
            _, started, body = output.partition(_EXEC_STARTED)
            if started and body.startswith(("\n", "\r\n")):
                result.stdout = body.partition("\n")[2] or None
            elif result.return_code:
                raise DockerTransportError(f"Compose exec failed ({result.return_code}): {output[:512]}")
        return result

    @staticmethod
    async def _collect_buffered_output(process, *, timeout_sec, stdin_data=None):
        try:
            return await DockerEnvironment._collect_buffered_output(
                process, timeout_sec=timeout_sec, stdin_data=stdin_data
            )
        except asyncio.CancelledError:
            # Harbor handles its own timeout, but the enclosing trial can
            # cancel communicate() first. Reap the local CLI before teardown.
            try:
                await finish_write(asyncio.wait_for(DockerEnvironment._terminate_process(process), 10))
            except Exception:
                logger.warning("Failed to reap cancelled Compose process", exc_info=True)
            raise

    async def _run_docker_compose_command(self, command, **kwargs):
        if command[0] in ("down", "stop") and kwargs.get("timeout_sec") is None:
            kwargs["timeout_sec"] = 30
        try:
            return await super()._run_docker_compose_command(command, **kwargs)
        except (RuntimeError, OSError):
            # Only retry final cleanup. Never replay exec or a partial build.
            if command[0] != "down" or "--volumes" not in command:
                raise
            logger.warning("Retrying Docker teardown once", exc_info=True)
            return await super()._run_docker_compose_command(command, **kwargs)

    async def prepare_logs_for_host(self):
        try:
            await asyncio.wait_for(super().prepare_logs_for_host(), 30)
        except Exception:
            logger.warning("Could not prepare Docker logs for the host", exc_info=True)

    async def _stop_safely(self, delete):
        try:
            await super().stop(delete)
        except Exception:
            logger.warning("Docker cleanup failed", exc_info=True)

    async def stop(self, delete):
        if self._stop_task is None:
            self._stop_task = asyncio.create_task(self._stop_safely(delete))
        await asyncio.shield(self._stop_task)
