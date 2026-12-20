"""Harbor Terminus-2 terminal protocol with EasyPPO's token-exact episode recorder."""

import asyncio
import re
import shlex
from dataclasses import replace
from uuid import uuid4

from tenacity import retry_if_not_exception_type

from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.agents.terminus_2.terminus_xml_plain_parser import TerminusXMLPlainParser
from harbor.llms.base import BaseLLM, ContextLengthExceededError, LLMResponse, OutputLengthExceededError
from harbor.models.metric import UsageInfo

from agentic_critic.terminal_env import EpisodeLimit, TerminalAgent, finish_write
from agentic_critic.terminus_tmux import TerminusTmuxEnvironment


ETL_SMOKE_TASK_ID = "task_002307_b945c419"
_MAX_SUMMARY_ATTEMPTS = 5
_CONFIRMATION_PROMPT = "Are you sure you want to mark the task as complete?"
_SUMMARY_REQUEST = """You are about to hand off your work to another AI agent.

Summarize your progress so the next agent can continue
from where you left off. Include important findings,
modified files, commands and their results, unresolved
issues, and the next concrete steps.

For this reply only, suspend the terminal interaction
protocol. Do not execute commands or submit the task.

Return only a plain-text summary enclosed in <summary>
and </summary> tags.

<summary>
Your summary here
</summary>"""
_RESUME = (
    "Continue in the same terminal. Build on verified work and the last observation. "
    "Resume the original terminal XML protocol. Return one <response> with "
    "<analysis>, <plan> and <commands>. Do not summarize again."
)
_PROTOCOL_TAG = re.compile(
    r"</?(?:summary|response|analysis|plan|commands|keystrokes|task_complete|think|tool_call)\b", re.I
)


class _TerminusSession(TerminalAgent):
    evaluation = False

    def _completion_limit(self, prompt, limit):
        if self.trace.generated_tokens >= self.options.max_total_tokens:
            raise EpisodeLimit("EpisodeTokenLimit")
        try:
            return super()._completion_limit(prompt, limit)
        except EpisodeLimit as exc:
            if str(exc) == "ContextOrTokenLimit":
                raise ContextLengthExceededError("No context left for a completion") from exc
            raise

    def _summary_request(self):
        return self.messages + [{"role": "user", "content": _SUMMARY_REQUEST}]

    async def _generate_summary_resume(self, request, *, token_limit):
        prompt = self._prompt(request, kind="summary")
        limit = self._completion_limit(prompt, self.options.summary_tokens)
        # Only the retained completion belongs to the trajectory. Every retry
        # sees the same sampled prefix and the same remaining token budget.
        for attempt in range(1, _MAX_SUMMARY_ATTEMPTS + 1):
            result = await self._decode_completion(prompt, limit)
            exhausted = (
                result.finish_reason == "length"
                and self.trace.generated_tokens + len(result.tokens) >= self.options.max_total_tokens
            )
            if exhausted or not result.tokens or self._summary_body(result.text, result.finish_reason):
                break
        self._record_completion(request, prompt, result, kind="summary")
        self.trace.calls[-1]["summary_attempts"] = attempt
        if result.finish_reason == "length":
            self.trace.truncated_turns += 1
        return self._summary_resume(result.text, token_limit=token_limit)

    @staticmethod
    def _summary_body(summary: str, finish_reason: str) -> str | None:
        # SGLang may include Qwen reasoning and EOS. Keep shell operators in the body verbatim.
        text = summary.partition("<|im_end|>")[0].partition("<|endoftext|>")[0]
        visible = text.split("</think>", 1)[-1].strip()
        match = re.fullmatch(r"<summary>(.*?)</summary>", visible, re.DOTALL)
        body = match[1].strip() if match else ""
        return body if finish_reason != "length" and body and not _PROTOCOL_TAG.search(body) else None

    def _summary_resume(self, summary: str, *, token_limit: int) -> list[dict] | None:
        call = self.trace.calls[-1]
        if call["finish_reason"] == "length" and self.trace.generated_tokens >= self.options.max_total_tokens:
            raise EpisodeLimit("EpisodeTokenLimit")

        body = self._summary_body(summary, call["finish_reason"])
        if body is None:
            self.trace.n_format_errors += 1
            call["summary_status"] = "format_error"
            if not self.evaluation:
                raise EpisodeLimit("SummaryFormatError")
            return None  # Keep recent turns for evaluation without replaying malformed markup.
        return super()._summary_resume(body, token_limit=token_limit, resume_instruction=_RESUME)

    def _record_completion(self, messages, prompt, result, *, kind):
        if result.finish_reason == "length" and not result.tokens:
            raise ContextLengthExceededError("Empty completion at the context limit")
        super()._record_completion(messages, prompt, result, kind=kind)


class _TerminusXMLParser(TerminusXMLPlainParser):
    def parse_response(self, response):
        result = super().parse_response(response)
        if not (result.commands or result.error or result.is_task_complete):
            content = self._extract_response_content(response)
            if self._extract_sections(content, []).get("commands"):
                note = ('- Commands section has text but no <keystrokes> elements, so nothing was executed. '
                        'Wrap each command as <keystrokes duration="1.0">your command\n</keystrokes>.')
                result.warning = f"{result.warning}\n{note}" if result.warning else note
        return result

    def _find_top_level_tags(self, content):
        # TorchTitan's SafeTerminusXMLParser cleans only diagnostics, preserving keystrokes.
        clean = re.sub(r"<[^>]*>", lambda m: m[0] if m[0][1:-1].strip() else "", content)
        return super()._find_top_level_tags(clean)


class MilesTerminalLLM(BaseLLM):
    def bind(self, tokenizer, decode, config, *, episode_budget_notices: bool = True):
        # Record the complete sampled turn before Harbor handles a length stop.
        self.session = _TerminusSession(
            tokenizer=tokenizer, decode=decode, execute=None, config=replace(config, continue_on_length=True)
        )
        # HF fast tokenizers look up a single ID without exporting the full vocabulary.
        backend = getattr(tokenizer, "backend_tokenizer", None)
        lookup = backend.token_to_id if backend is not None else tokenizer.get_vocab().get
        markers = ("<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>")
        self._marker_ids = {marker: lookup(marker) for marker in markers}
        # Preserve the sampled Qwen turn terminator when extending the next prompt.
        stop_ids = (self._marker_ids["<|im_end|>"], self._marker_ids["<|endoftext|>"])
        self._stop_ids = frozenset(token for token in stop_ids if token is not None)
        self.session._eos_token_ids |= self._stop_ids
        self._last_request = None
        self._prepared_request = None
        self._episode_budget_notices = episode_budget_notices
        self._episode_budget_warned_at: set[int] = set()

    def get_model_context_limit(self):
        return self.session.options.max_context_tokens

    def get_model_output_limit(self):
        return self.session.options.max_new_tokens

    def _response_parts(self, tokens):
        # Match parse_qwen35 in PrimeIntellect-ai/renderers@2a7e77eb.
        # Harbor consumes the text block. The recorder keeps every sampled ID.
        vocab = self._marker_ids
        stop = next((i for i, token in enumerate(tokens) if token in self._stop_ids), len(tokens))
        ids = tokens[:stop]
        opening, closing = vocab.get("<think>"), vocab.get("</think>")
        decode = self.session.tokenizer.decode
        reasoning = None
        if closing in ids:
            end = ids.index(closing)
            reasoning = decode([token for token in ids[:end] if token != opening]).strip()
            ids = ids[end + 1:]
        elif opening in ids:
            return "", decode(ids[ids.index(opening) + 1:]).strip()
        tool_call = vocab.get("<tool_call>")
        if tool_call in ids:
            ids = ids[:ids.index(tool_call)]
        return decode(ids).strip(), reasoning

    def _episode_budget_notice(self, prompt: str, used: int, budget: int) -> str:
        if not self._episode_budget_notices or budget <= 0 or used <= 0:
            return ""
        if _CONFIRMATION_PROMPT in prompt:
            return ""
        left = max(0, budget - used)
        due = {threshold for threshold in (24 * 1024, 8 * 1024) if left <= threshold}
        if not due:
            return ""
        pct = min(100, round(100 * used / budget))
        if due - self._episode_budget_warned_at:
            self._episode_budget_warned_at.update(due)
            return (
                f"[Harness notice, not terminal output] WARNING: You have used {pct}% of your "
                f"episode generation budget ({used:,} of {budget:,} generated tokens across all "
                f"actions and summaries; about {left:,} remain). If it runs out, the episode ends "
                "before you can submit and the task counts as failed. Avoid commands that print "
                "large output and keep working efficiently. A submission that fails the tests "
                "scores the same as running out, so mark the task complete only once your checks pass."
            )
        return (
            f"[Harness notice, not terminal output] [Episode budget: {pct}% used "
            f"({used:,} of {budget:,}), about {left:,} tokens remain]"
        )

    async def call(self, prompt, message_history=None, **kwargs):
        session = self.session
        history = list(message_history or [])
        turn = {"role": "user", "content": prompt}
        request = history + [turn]
        if self._prepared_request != request:
            previous = self._last_request
            if previous is not None and history[:len(previous)] == previous and (
                len(history) > len(previous) and history[len(previous)]["role"] == "assistant"
                and all(m["role"] != "assistant" for m in history[len(previous) + 1:])
            ):
                # Harbor echoes visible text. Keep the original sampled reasoning and token IDs.
                messages = self._completed_messages + history[len(previous) + 1:] + [turn]
            else:
                messages = request.copy()
            if not session.original_messages:
                session.original_messages = messages.copy()
            session.messages = messages
            # Keep Harbor's confirmation question visible when there is room to answer.
            if _CONFIRMATION_PROMPT not in prompt or (
                len(session._prompt(session.messages)) + min(1024, session.options.max_new_tokens)
                > session.options.max_context_tokens
            ):
                await session._compact()
            notice = self._episode_budget_notice(prompt, session.trace.generated_tokens, session.options.max_total_tokens)
            if notice:
                last = session.messages[-1]
                session.messages[-1] = {**last, "content": last["content"] + "\n\n" + notice}
                if session.options.compaction == "summary" and session.trace.next_critic_prompt is not None:
                    # The full-history critic replaces the actor resume prompt at this boundary.
                    session.trace.next_critic_prompt = session._encode([{"role": "user", "content": notice}])
            self._prepared_request = request

        result = await session._complete(session.messages, limit=self.get_model_output_limit(), kind="action")
        session.messages = session.messages + [{"role": "assistant", "content": result.text}]
        self._completed_messages = session.messages
        self._last_request = request
        self._prepared_request = None
        visible, reasoning = self._response_parts(result.tokens)
        recorded = session.trace.calls[-1]
        if result.finish_reason == "length":
            if session.trace.generated_tokens >= session.options.max_total_tokens:
                raise EpisodeLimit("EpisodeTokenLimit")
            if recorded["prompt_tokens"] + len(result.tokens) >= self.get_model_context_limit() - 64:
                raise ContextLengthExceededError("Turn reached the context limit")
            raise OutputLengthExceededError("Turn reached the output limit", truncated_response=visible)
        return LLMResponse(
            content=visible,
            reasoning_content=reasoning,
            usage=UsageInfo(prompt_tokens=recorded["prompt_tokens"], completion_tokens=len(result.tokens), cache_tokens=0, cost_usd=0),
        )


class MilesTerminus2(Terminus2):
    def _init_llm(self, **kwargs):
        return MilesTerminalLLM()

    def bind(self, *, tokenizer, decode, config, episode_budget_notices: bool = True, evaluation: bool = False):
        self._acted = False
        self._unusable_turns = 0
        self._llm.bind(tokenizer, decode, config, episode_budget_notices=episode_budget_notices)
        self._llm.session.evaluation = evaluation
        if type(self._parser) is TerminusXMLPlainParser:
            self._parser = _TerminusXMLParser()
        self.trace = self._llm.session.trace

    async def setup(self, environment):
        terminal = TerminusTmuxEnvironment(environment, self.name())
        await terminal.prepare()
        await super().setup(terminal)
        await terminal.bind()
        self._session._TMUX_SEND_KEYS_MAX_COMMAND_LENGTH = min(self._session._TMUX_SEND_KEYS_MAX_COMMAND_LENGTH, 4000)
        self._session._paste_key = terminal.track_pastes(self._session._paste_key)
        self._previous_pane = None
        self._session.get_incremental_output = self._observe_terminal

    async def _observe_terminal(self):
        # Read only lines since the preceding observation. Blank deltas, alternate
        # screens and scrollback resets use the current visible screen.
        target = shlex.quote(self._session._session_name)
        previous = self._previous_pane
        separator = uuid4().hex
        capture = f"tmux capture-pane -p -t {target}"
        command = f"""set -e
state=$(tmux display-message -p -t {target} '#{{history_size}} #{{cursor_y}} #{{alternate_on}} #{{pane_id}} #{{pid}} #{{pane_pid}}')
set -- $state
printf '%s\n' "$state"
"""
        if previous:
            history, cursor, alternate, pane = previous
            if alternate == 0:
                command += f"""if [ "$3" = 0 ] && [ "$4" = {shlex.quote(pane)} ] && [ "$1" -ge {history} ]; then
    delta=$({capture} -S "$(({cursor} - ($1 - {history})))" && printf .) || exit 1
    delta=${{delta%.}}
    case "$delta" in *[![:space:]]*) printf 'new\n'; {capture}; printf '%s\n%s' '{separator}' "$delta"; exit 0;; esac
fi
"""
        command += f"printf 'screen\n'\n{capture}"
        terminal = self._session.environment
        result = await terminal.observe(command, user=self._session._user)
        if result.return_code != 0:
            raise RuntimeError(f"Terminus could not observe tmux: {result.stderr}")
        header, mode, output = result.stdout.split("\n", 2)
        history, cursor, alternate, pane, server_pid, pane_pid = header.split()
        if (server_pid, pane_pid) != (terminal.server, terminal.pane):
            raise RuntimeError("Terminus tmux server or pane changed during the episode")
        self._previous_pane = (int(history), int(cursor), int(alternate), pane)
        label = "New Terminal Output" if mode == "new" else "Current Terminal Screen"
        screen = output
        if mode == "new":
            screen, output = output.split(separator + "\n", 1)
        scrolled = previous is not None and int(history) > previous[0]
        output = terminal.finish_observation(output, screen, incremental=mode == "new", scrolled=scrolled)
        return f"{label}:\n{output}"

    async def _run_agent_loop(self, *args, **kwargs):
        # Harbor's run() also dumps the complete trajectory in its finally block.
        self._in_agent_loop = True
        try:
            return await super()._run_agent_loop(*args, **kwargs)
        finally:
            self._in_agent_loop = False

    def _dump_trajectory(self):
        if not getattr(self, "_in_agent_loop", False):
            super()._dump_trajectory()

    async def _query_llm(self, chat, prompt, original_instruction="", session=None):
        query = Terminus2._query_llm
        # Episode budgets are terminal. Keep Harbor's transport retries and XML recovery.
        query = query.retry_with(retry=query.retry.retry & retry_if_not_exception_type(EpisodeLimit))
        response = await query(self, chat, prompt, original_instruction, session)
        if isinstance(response, str):
            # Harbor 0.24 returns a bare string on successful XML salvage, before Chat
            # records this turn. Echo it so the next request extends the sampled tokens.
            chat.messages.extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": response}])
            chat.reset_response_chain()
            return LLMResponse(content=response)
        return response

    async def _handle_llm_interaction(self, *args, **kwargs):
        interaction = await super()._handle_llm_interaction(*args, **kwargs)
        commands, is_complete, feedback, *_ = interaction
        error = (feedback or "").startswith("ERROR:")
        self._confirmed_complete = self._pending_completion and is_complete and not error
        self.trace.n_commands += len(commands)
        usable = not error and (bool(commands) or is_complete)
        self.trace.n_format_errors += int(not usable)
        if not self._llm.session.evaluation:
            if usable:
                self._acted = True
                self._unusable_turns = 0
            else:
                self._unusable_turns += 1
                if error and not self._acted:
                    raise EpisodeLimit("StrictOpening")
                if self._unusable_turns >= 5:
                    raise EpisodeLimit("UnusableTurnLimit")
        return interaction

    async def _execute_commands(self, commands, session):
        try:
            return await super()._execute_commands(commands, session)
        except RuntimeError as exc:
            missing = ("no server running on ", "error connecting to ", "can't find session:", "can't find pane:", "can't find window:")
            if not any(message in str(exc) for message in missing):
                raise
            # An agent can exit its own shell (including with Ctrl-D). Confirm
            # the task is reachable and only its tmux session is gone; transport
            # failures and dead containers must still stop the run.
            result = await session.environment.exec(
                command=f"tmux has-session -t {shlex.quote(session._session_name)}", user=session._user
            )
            stderr = result.stderr or ""
            if stderr.startswith("error connecting to ") and "(No such file or directory)" not in stderr:
                raise
            if result.return_code != 1 or not stderr.startswith(missing):
                raise
            self.logger.warning("Agent terminal session ended before submission")
            raise EpisodeLimit("SessionEnded") from exc

    async def run(self, instruction, environment, context):
        self._confirmed_complete = False
        try:
            await super().run(instruction, environment, context)
            if self._confirmed_complete:
                self.trace.exit_status = "Submitted"
            else:
                self.trace.exit_status = "TurnLimit" if self._n_episodes >= self._max_episodes else "SessionEnded"
            self.trace.truncated = not self._confirmed_complete
        except ContextLengthExceededError:
            self.trace.exit_status = "ContextLimit"
            self.trace.truncated = True
        except EpisodeLimit as exc:
            self.trace.exit_status = str(exc)
            self.trace.truncated = True
        finally:
            # Use Harbor's turn budget counter. Compaction and retries can add model calls within a turn.
            self.trace.n_turns = self._n_episodes
            context.n_input_tokens = sum(call["prompt_tokens"] for call in self.trace.calls)
            context.n_output_tokens = self.trace.generated_tokens
            await finish_write(asyncio.to_thread(self.trace.write_trajectory, self._llm.session.messages, self.logs_dir))
