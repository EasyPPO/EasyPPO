"""A 120k generated-token episode survives compaction and training conversion."""

from types import SimpleNamespace

import pytest
from agentic_critic.terminal_env import Completion, TerminalAgent, TerminalConfig
from tests.agentic_critic.test_terminal_env import Tokenizer, completion
from tests.fast.ray.rollout.test_memory_critic_minibatches import _executor, _parallel

from miles.utils.data import process_rollout_data
from miles.utils.types import Sample


@pytest.mark.parametrize("budget", [131072, 262144])
@pytest.mark.parametrize("mode", ["full_detach", "actor-summary"])
async def test_cumulative_budget_and_training_pack_include_different_tokens(monkeypatch, mode, budget):
    config = TerminalConfig(
        max_steps=300,
        max_context_tokens=32768,
        compact_threshold=24576,
        max_new_tokens=8192,
        summary_tokens=2048,
        max_total_tokens=120000,
    )

    async def decode(prompt, limit):
        is_summary = "Summarize progress for a fresh context" in Tokenizer().decode(prompt[-1000:])
        suffix = "progress" if is_summary else "\n```bash\ninspect\n```"
        # Responses may finish below their per-call ceiling. Leave room for
        # observations and a complete summary inside the 32k actor window.
        generated = min(limit, 1024 if is_summary else 3072)
        padding = generated - len(completion(suffix).tokens)
        if padding < 0:
            return Completion([ord("x")] * limit, [-0.5] * limit, "x" * limit, "length")
        return completion("x" * padding + suffix)

    async def execute(_command, _timeout):
        return {"output": "observation" * 200, "returncode": 0}

    trace = await TerminalAgent(tokenizer=Tokenizer(), decode=decode, execute=execute, config=config).run_async("task")
    assert trace.generated_tokens == 120000 and trace.truncated and trace.n_compactions > 1
    assert {call["kind"] for call in trace.calls} == {"action", "summary"}
    samples = []
    for segment, fields in enumerate(trace.sample_fields()):
        sample = Sample(
            index=0,
            rollout_id=0,
            group_index=0,
            tokens=fields["tokens"],
            response_length=fields["response_length"],
            loss_mask=fields["loss_mask"],
            reward=1.0,
            status=Sample.Status.TRUNCATED,
            metadata={"segment": segment},
        )
        for key, value in fields.items():
            if key.startswith("critic_"):
                setattr(sample, key, value)
        samples.append(sample)
    assert max(len(sample.tokens) for sample in samples) <= 32768
    assert 131072 < sum(len(sample.tokens) for sample in samples) <= 262144
    executor = _executor(monkeypatch, mode=mode, dp_size=1, balance=False, samples=samples, num_groups=1, fanout=1, critic_steps=1)
    executor.args.num_critic_only_steps = 30
    executor.args.max_tokens_per_gpu = budget
    if mode == "full_detach" and budget == 131072:
        # The chronological critic sequence is indivisible.
        with pytest.raises(ValueError, match="exceeds --max-tokens-per-gpu"):
            await executor.get(0)
        return
    pack = await executor.get(0)
    actor, actor_result = process_rollout_data(executor.args, pack.data_ref, 0, _parallel(), witness_info=None)
    critic, critic_result = process_rollout_data(executor.args, pack.for_critic().data_ref, 0, _parallel(), witness_info=None)
    with actor_result, critic_result:
        for shard in (actor, critic):
            bins = shard["micro_batch_indices"]
            assert (len(bins) > 1) == (budget == 131072)
            assert all(sum(shard["total_lengths"][i] for i in rows) <= budget for rows in bins)
        assert sum(sum(mask) for mask in actor["loss_masks"]) == 120000
        assert sum(sum(mask) for mask in critic["loss_masks"]) == 120000
        responses = [tokens[-length:] for tokens, length in zip(critic["tokens"], critic["response_lengths"], strict=True)]
        shipped = [responses[row][start : start + length] for row, start, length in critic["value_slices"]]
        assert shipped == [tokens[-length:] for tokens, length in zip(actor["tokens"], actor["response_lengths"], strict=True)]


def test_terminus_episode_budget_thresholds():
    from agentic_critic.harbor_terminus import MilesTerminalLLM

    llm = MilesTerminalLLM()
    llm.bind(Tokenizer(), None, TerminalConfig(), episode_budget_notices=True)
    notice = llm._episode_budget_notice
    budget = 102_400
    confirmation = "Are you sure you want to mark the task as complete?"
    warning = "[Harness notice, not terminal output] WARNING:"
    status = "[Harness notice, not terminal output] [Episode budget:"

    assert notice("obs", used=1, budget=0) == ""
    assert notice("obs", used=0, budget=8_192) == ""
    assert notice("obs", budget - 24_577, budget) == ""
    assert notice("Terminal output\n" + confirmation + "\n", budget - 24_576, budget) == ""
    assert notice("obs", budget - 24_576, budget).startswith(warning)
    assert notice("obs", budget - 24_575, budget).startswith(status)
    assert notice("obs", budget - 8_193, budget).startswith(status)
    assert notice("obs", budget - 8_192, budget).startswith(warning)
    assert notice("obs", budget + 1, budget).endswith("about 0 tokens remain]")


@pytest.mark.parametrize("max_new_tokens", [768, 2048])
@pytest.mark.parametrize("extra_room", [512, 0, -1])
async def test_terminus_confirmation_compaction(max_new_tokens, extra_room):
    from harbor.llms.chat import Chat
    from agentic_critic.harbor_terminus import MilesTerminalLLM, _SUMMARY_REQUEST

    tokenizer = Tokenizer()
    prompts = []
    question = "Are you sure you want to mark the task as complete?"
    decline = "<task_complete>false</task_complete>"

    async def decode(prompt, limit):
        text = tokenizer.decode(prompt)
        prompts.append(text)
        if _SUMMARY_REQUEST in text:
            return completion("<summary>Check the remaining files.</summary>")
        return completion(decline if question in text else "<task_complete>true</task_complete>")

    config = TerminalConfig(
        max_context_tokens=4096, compact_threshold=1500, max_new_tokens=max_new_tokens, summary_tokens=128
    )
    llm = MilesTerminalLLM()
    llm.bind(tokenizer, decode, config)
    chat = Chat(llm)
    await chat.chat("Check the files.")
    session = llm.session
    message = {"role": "user", "content": "\n" + question}
    size = len(session._prompt(session.messages + [message]))
    target = config.max_context_tokens - min(1024, max_new_tokens) - extra_room
    assert target > config.compact_threshold
    confirmation = "x" * (target - size) + message["content"]
    reply = await chat.chat(confirmation)
    if extra_room < 0:
        assert session.trace.n_compactions == 1
        assert [c["kind"] for c in session.trace.calls] == ["action", "summary", "action"]
        assert "Check the remaining files." in prompts[-1]
    else:
        assert session.trace.n_compactions == 0
        assert confirmation in prompts[-1] and decline in reply.content
        await chat.chat("Next terminal observation")
        assert session.trace.n_compactions == 1
        assert [c["kind"] for c in session.trace.calls] == ["action", "action", "summary", "action"]


@pytest.mark.parametrize("evaluation", [False, True])
async def test_terminus_rollout_budget_notices(monkeypatch, tmp_path, evaluation):
    from types import SimpleNamespace

    from harbor.llms.chat import Chat
    from harbor.trial.trial import Trial

    from agentic_critic import miles_terminal
    from tests.agentic_critic.test_miles_terminal import args_for
    from tests.agentic_critic.test_terminal_data import make_task

    async def decode(prompt, limit):
        return completion("ok")

    async def run(trial):
        llm = trial.agent._llm
        llm.session.decode = decode
        chat = Chat(llm)
        for observation in ("task", "first observation", "next observation"):
            await chat.chat(observation)
        trial.agent.trace.exit_status = "TurnLimit"
        trial.agent.trace.n_turns = 3
        return SimpleNamespace(exception_info=None, verifier_result=SimpleNamespace(rewards={"reward": 1.0}))

    monkeypatch.setattr(Trial, "run", run)
    task = make_task(tmp_path)
    args = args_for(tmp_path)
    args.terminal_agent_protocol = "terminus-2"
    args.terminal_trials_dir = str(tmp_path / "trials")
    args.terminal_max_total_tokens = 8_192
    tokenizer = Tokenizer()
    result = await miles_terminal.generate(
        SimpleNamespace(
            args=args,
            evaluation=evaluation,
            sample=Sample(index=0, metadata={"task_path": task.name}),
            state=SimpleNamespace(tokenizer=tokenizer),
            sampling_params={},
        )
    )
    assert result.samples[-1].metadata["submitted"] is False
    assert all(s.metadata["episode_turns"] == 3 for s in result.samples)
    assert result.samples[-1].reward == float(evaluation)
    history = tokenizer.decode(result.samples[-1].tokens)
    assert "next observation" in history
    label = "[Harness notice, not terminal output]"
    if evaluation:
        assert label not in history
    else:
        assert f"first observation\n\n{label} WARNING:" in history
        assert f"next observation\n\n{label} [Episode budget:" in history
        assert history.count(label) == 2


@pytest.mark.parametrize("bad_summary", [
    "note</think><|im_end|>",
    "<response><analysis>ETL progress</response>",
    "plain text",
    "<summary>incomplete",
    "<summary>  </summary>",
    "<summary>one</summary><summary>two</summary>",
    "<summary>done <task_complete>true</task_complete></summary>",
    "<summary>ok</summary> extra",
])
@pytest.mark.parametrize("prior_compaction", [False, True])
async def test_terminus_invalid_summary_zeroes_training_episode_after_five_attempts(
    monkeypatch, tmp_path, bad_summary, prior_compaction
):
    from harbor.agents.terminus_2.terminus_2 import Terminus2
    from harbor.llms.chat import Chat
    from harbor.models.agent.context import AgentContext
    from harbor.trial.trial import Trial

    from agentic_critic import miles_terminal
    from tests.agentic_critic.test_miles_terminal import args_for
    from tests.agentic_critic.test_terminal_data import make_task

    async def run_agent(agent, instruction, environment, context):
        chat = Chat(agent._llm)
        await agent._query_llm(chat, instruction)
        if prior_compaction:
            await agent._query_llm(chat, "previous" * 300)
        await agent._query_llm(chat, "output" * 400)
        pytest.fail("bad summary allowed another action")

    async def run_trial(trial):
        replies = [completion("inspect")]
        if prior_compaction:
            replies.extend([completion("<summary>First handoff</summary>"), completion("check")])
        replies.extend(completion(f"discarded {i}") for i in range(4))
        replies.append(completion(bad_summary))

        async def decode(prompt, limit):
            if not replies:
                pytest.fail("Terminus exceeded the five-attempt limit")
            return replies.pop(0)

        trial.agent._llm.session.decode = decode
        await trial.agent.run("task", None, AgentContext())
        assert not replies
        assert trial.agent.trace.n_compactions == int(prior_compaction)
        assert [c["kind"] for c in trial.agent.trace.calls] == ["action", "summary"] * (1 + prior_compaction)
        assert trial.agent.trace.calls[-1]["summary_status"] == "format_error"
        assert trial.agent.trace.calls[-1]["summary_attempts"] == 5
        assert trial.agent.trace.critic_memory_exact
        for segment in trial.agent.trace.segments:
            assert "discarded" not in Tokenizer().decode(segment.tokens)
        return SimpleNamespace(exception_info=None, verifier_result=SimpleNamespace(rewards={"reward": 1.0}))

    monkeypatch.setattr(Trial, "run", run_trial)
    monkeypatch.setattr(Terminus2, "run", run_agent)
    task = make_task(tmp_path)
    args = args_for(tmp_path)
    args.terminal_agent_protocol = "terminus-2"
    args.terminal_trials_dir = str(tmp_path / "trials")
    result = await miles_terminal.generate(
        SimpleNamespace(
            args=args, evaluation=False, sample=Sample(index=0, metadata={"task_path": task.name}),
            state=SimpleNamespace(tokenizer=Tokenizer()), sampling_params={},
        )
    )
    assert len(result.samples) == 1 + prior_compaction
    assert all(s.reward == 0 and not s.remove_sample for s in result.samples)
    assert all(s.metadata["exit_status"] == "SummaryFormatError" for s in result.samples)
    assert all(s.metadata["n_format_errors"] == 1 for s in result.samples)
    assert all(s.metadata["summary_format_error"] for s in result.samples)
    assert result.samples[-1].metadata["summary_span"] is not None
    assert sum(sum(s.loss_mask) for s in result.samples) == result.samples[-1].metadata["generated_tokens"]


@pytest.mark.parametrize("evaluation", [False, True])
@pytest.mark.parametrize("failed_attempts", [1, 2, 3, 4])
async def test_summary_regenerates_in_place_and_completes_episode(monkeypatch, tmp_path, evaluation, failed_attempts):
    from dataclasses import replace

    import numpy as np
    from harbor.agents.terminus_2.terminus_2 import Terminus2
    from harbor.llms.chat import Chat
    from harbor.models.agent.context import AgentContext
    from harbor.trial.trial import Trial

    from agentic_critic import miles_terminal
    from agentic_critic.harbor_terminus import _SUMMARY_REQUEST
    from tests.agentic_critic.test_miles_terminal import args_for
    from tests.agentic_critic.test_terminal_data import make_task

    async def run_agent(agent, instruction, environment, context):
        chat = Chat(agent._llm)
        await agent._query_llm(chat, instruction)
        await agent._query_llm(chat, "observation" * 220)
        agent._confirmed_complete = True

    async def run_trial(trial):
        session = trial.agent._llm.session
        attempts = []
        prefix = None
        valid = completion("<summary>Valid handoff</summary>")

        async def decode(prompt, limit):
            nonlocal prefix
            if _SUMMARY_REQUEST in Tokenizer().decode(prompt):
                if not attempts:
                    prefix = session._completed_prefix
                assert session._completed_prefix is prefix
                assert len(session.trace.calls) == 1
                attempts.append((list(prompt), limit))
                if len(attempts) <= failed_attempts:
                    reply = completion("discarded output", finish_reason="length")
                else:
                    reply = valid
            else:
                reply = completion("act")
            ids = np.array(reply.tokens, dtype=np.int32)[:, None]
            return replace(reply, topk_token_ids=ids, topk_log_probs=np.zeros_like(ids, dtype=np.float32))

        session.decode = decode
        await trial.agent.run("task", None, AgentContext())
        trace = session.trace
        assert attempts == [attempts[0]] * (failed_attempts + 1)
        assert [c["kind"] for c in trace.calls] == ["action", "summary", "action"]
        assert trace.calls[1]["summary_attempts"] == failed_attempts + 1
        assert "summary_status" not in trace.calls[1]
        assert trace.truncated_turns == trace.n_format_errors == 0
        assert trace.critic_memory_exact
        assert trace.generated_tokens == 2 * len(completion("act").tokens) + len(valid.tokens)
        for segment in trace.segments + trace.critic_segments:
            assert "discarded output" not in Tokenizer().decode(segment.tokens)
        for fields in trace.sample_fields():
            for name in ("rollout_topk_token_ids", "rollout_topk_log_probs", "rollout_log_probs"):
                assert len(fields[name]) == len(fields["loss_mask"])
        return SimpleNamespace(exception_info=None, verifier_result=SimpleNamespace(rewards={"reward": 1.0}))

    monkeypatch.setattr(Trial, "run", run_trial)
    monkeypatch.setattr(Terminus2, "run", run_agent)
    task = make_task(tmp_path)
    args = args_for(tmp_path)
    args.terminal_agent_protocol = "terminus-2"
    args.terminal_trials_dir = str(tmp_path / "trials")
    result = await miles_terminal.generate(SimpleNamespace(
        args=args, evaluation=evaluation, sample=Sample(index=0, metadata={"task_path": task.name}),
        state=SimpleNamespace(tokenizer=Tokenizer()), sampling_params={},
    ))
    assert all(s.metadata["exit_status"] == "Submitted" and s.reward == 1 for s in result.samples)
    assert all(not s.metadata["summary_format_error"] for s in result.samples)
    assert sum(sum(s.loss_mask) for s in result.samples) == result.samples[0].metadata["generated_tokens"]


@pytest.mark.parametrize("evaluation", [False, True])
@pytest.mark.parametrize("stop", ["episode", "empty_length", "no_context"])
async def test_summary_terminal_limits_do_not_retry(evaluation, stop):
    from harbor.llms.base import ContextLengthExceededError
    from agentic_critic.harbor_terminus import MilesTerminalLLM
    from agentic_critic.terminal_env import EpisodeLimit

    calls = []

    async def decode(prompt, limit):
        calls.append(limit)
        tokens = [65] * limit if stop == "episode" else []
        return Completion(tokens, [-0.5] * len(tokens), "A" * len(tokens), "length")

    llm = MilesTerminalLLM()
    llm.bind(Tokenizer(), decode, TerminalConfig(max_total_tokens=17))
    session = llm.session
    session.evaluation = evaluation
    content = "x" * session.options.max_context_tokens if stop == "no_context" else "x"
    session.messages = [{"role": "user", "content": content}]
    if stop == "episode":
        with pytest.raises(EpisodeLimit, match="EpisodeTokenLimit"):
            await session._generate_summary_resume(session._summary_request(), token_limit=1000)
        assert calls == [17]
        assert session.trace.calls[-1]["summary_attempts"] == 1
        assert session.trace.generated_tokens == sum(session.trace.segments[0].loss_mask) == 17
    else:
        with pytest.raises(ContextLengthExceededError):
            await session._generate_summary_resume(session._summary_request(), token_limit=1000)
        assert calls == ([] if stop == "no_context" else [17])
        assert not session.trace.calls
    assert session.trace.n_format_errors == 0


@pytest.mark.parametrize("exhausted", [False, True])
def test_terminus_capped_summary_distinguishes_episode_budget(exhausted):
    from agentic_critic.harbor_terminus import MilesTerminalLLM
    from agentic_critic.terminal_env import EpisodeLimit

    llm = MilesTerminalLLM()
    llm.bind(Tokenizer(), None, TerminalConfig())
    session = llm.session
    reply = completion("<summary>partial", finish_reason="length")
    session.trace.record([1], reply, kind="summary")
    if exhausted:
        session.trace.generated_tokens = session.options.max_total_tokens
    with pytest.raises(EpisodeLimit, match="EpisodeTokenLimit" if exhausted else "SummaryFormatError"):
        session._summary_resume(reply.text, token_limit=1000)
    assert session.trace.n_format_errors == int(not exhausted)


async def test_terminus_summary_keeps_exact_critic_memory_at_12k(tmp_path):
    from agentic_critic.harbor_terminus import MilesTerminus2, _SUMMARY_REQUEST

    action_text = "<think>action reasoning</think><response><commands></commands></response>"
    summary_text = "private reasoning</think><summary>ETL progress: x < y && y > 0\nVerify the files</summary><|im_end|>"
    used_after_summary = sum(len(completion(text).tokens) for text in (action_text, summary_text))
    budget = used_after_summary + 24_576
    config = TerminalConfig(max_context_tokens=63488, compact_threshold=12000, max_new_tokens=16384, max_total_tokens=budget)
    agent = MilesTerminus2(logs_dir=tmp_path, model_name="Qwen/Qwen3.5-9B", parser_name="xml", enable_summarize=False, record_terminal_session=False)
    tokenizer = Tokenizer()

    prompts = []

    async def decode(prompt, limit):
        prompts.append(tokenizer.decode(prompt))
        summary = _SUMMARY_REQUEST in prompts[-1]
        return completion(summary_text if summary else action_text)

    agent.bind(tokenizer=tokenizer, decode=decode, config=config)
    from harbor.llms.chat import Chat

    chat = Chat(agent._llm)
    await chat.chat("Read the configuration files")
    before = agent.trace.generated_tokens
    await chat.chat("o" * 12000)
    assert [call["kind"] for call in agent.trace.calls] == ["action", "summary", "action"]
    assert agent.trace.n_compactions == 1 and agent.trace.critic_memory_exact
    assert agent.trace.generated_tokens == before + sum(c["output_tokens"] for c in agent.trace.calls[1:])
    actor_spans = [s["rollout_log_probs"] for s in agent.trace.sample_fields()]
    assert all(actor_spans)
    assert sum(map(sum, [s.loss_mask for s in agent.trace.segments])) == agent.trace.generated_tokens

    assert all("[Harness notice, not terminal output]" not in prompt for prompt in prompts[:2])
    assert f"({used_after_summary:,} of {budget:,} generated tokens" in prompts[2]
    assert "A submission that fails the tests scores the same as running out" in prompts[2]
    assert "<summary>" in prompts[1] and "</summary>" in prompts[1]
    assert "ETL progress: x < y && y > 0" in prompts[2] and "Verify the files" in prompts[2]
    assert "<summary>" not in prompts[2] and "Resume the original terminal XML protocol" in prompts[2]
    assert "private reasoning" not in prompts[2] and "<|im_end|>" not in prompts[2]
    visible_action = "<response><commands></commands></response>"
    assert prompts[2].count(visible_action) == 1 and "action reasoning" not in prompts[2]
    assert "o" * 4000 in prompts[2] and "o" * 4001 not in prompts[2]
    assert agent._llm.session.messages[-2]["role"] == "user"
    assert len(prompts[2]) < config.compact_threshold - 1024
    assert "hand off your work to another AI agent" in prompts[1]
    assert "Do not execute commands or submit the task." in prompts[1]
    assert "four sections" not in prompts[1]
    critic_text = tokenizer.decode([t for s in agent.trace.critic_segments for t in s.tokens])
    assert critic_text.count(visible_action) == 2  # Two sampled actions.
    assert critic_text.count("o" * 4000) == 3  # One original 12k observation.
    assert "Last observation:" not in critic_text
    assert "[Harness notice, not terminal output] WARNING:" in tokenizer.decode(agent.trace.critic_segments[-1].tokens)
    await chat.chat("next observation")
    assert prompts[3].count("[Harness notice, not terminal output] WARNING:") == 1
    assert "[Harness notice, not terminal output] [Episode budget:" in prompts[3]

    # Evaluation keeps recent turns when the summary has no usable content.
    agent._llm.session.evaluation = True
    agent._llm.session.messages.append({"role": "user", "content": "keep this observation" * 800})
    failed_prompts = []
    async def empty_summary(prompt, limit):
        failed_prompts.append((list(prompt), limit))
        return completion("internal note</think><|im_end|>")
    agent._llm.session.decode = empty_summary
    await agent._llm.session._compact()
    session = agent._llm.session
    assert agent.trace.n_compactions == 2
    assert failed_prompts == [failed_prompts[0]] * 5
    assert agent.trace.calls[-1]["summary_attempts"] == 5
    assert agent.trace.calls[-1]["summary_status"] == "format_error"
    assert agent.trace.n_format_errors == 1
    assert sum(sum(s.loss_mask) for s in agent.trace.segments) == agent.trace.generated_tokens
    assert session.messages[-1]["content"] == "keep this observation" * 800
    assert any(message["role"] == "assistant" for message in session.messages)
    assert agent.trace.critic_memory_exact
    assert agent.trace.segment_metadata(len(agent.trace.segments) - 1)["summary_span"] is not None


@pytest.mark.parametrize("salvage", [True, False])
async def test_terminus_capped_action_preserves_sampled_prefix(tmp_path, salvage):
    from harbor.llms.chat import Chat
    from agentic_critic.harbor_terminus import MilesTerminus2

    class ChatTokenizer(Tokenizer):
        eos_token_id = 3

        def apply_chat_template(self, messages, *, add_generation_prompt=True, **kwargs):
            text = "".join(f"<{m['role']}>{m['content']}\x03" for m in messages)
            return list(map(ord, text + ("<assistant>" if add_generation_prompt else "")))

    xml = "<response><analysis>ok</analysis><plan>check</plan><commands></commands></response>"
    cap = xml + "extra" if salvage else "<response>"
    requests = []
    async def decode(prompt, limit):
        requests.append(list(prompt))
        if len(requests) == 1:
            return Completion(list(map(ord, cap)), [-0.5] * len(cap), cap, "length")
        raw = xml
        return Completion(list(map(ord, raw)) + [3], [-0.5] * (len(raw) + 1), raw, "stop")

    agent = MilesTerminus2(logs_dir=tmp_path, model_name="Qwen/Qwen3.5-9B", parser_name="xml", enable_summarize=False)
    agent.bind(tokenizer=ChatTokenizer(), decode=decode, config=TerminalConfig(max_new_tokens=512))
    chat = Chat(agent._llm)
    initial = agent._prompt_template.format(instruction="Read report.txt", terminal_state="Current Terminal Screen:\n$")
    response = await agent._query_llm(chat, initial)
    assert response.content == xml
    if salvage:
        await agent._query_llm(chat, "next observation")
    assert len(requests) == 2 and chat.messages[0]["content"] == initial
    assert requests[1][:len(requests[0]) + len(cap)] == requests[0] + list(map(ord, cap))
    assert agent.trace.critic_memory_exact and len(agent.trace.segments) == 1
    assert ("Re-issue this request" in ChatTokenizer().decode(requests[1])) == (not salvage)


async def test_terminus_retries_transport_only(tmp_path):
    from harbor.llms.base import ContextLengthExceededError
    from harbor.llms.chat import Chat
    from agentic_critic.harbor_terminus import MilesTerminus2
    from agentic_critic.terminal_env import EpisodeLimit

    agent = MilesTerminus2(logs_dir=tmp_path, model_name="Qwen/Qwen3.5-9B", parser_name="xml", enable_summarize=False)
    calls = []

    async def decode(prompt, limit):
        calls.append(prompt.copy())
        if len(calls) == 1:
            raise ConnectionError("temporary outage")
        return Completion([], [], "", "length")

    agent.bind(tokenizer=Tokenizer(), decode=decode, config=TerminalConfig())
    chat = Chat(agent._llm)
    with pytest.raises(ContextLengthExceededError):
        await agent._query_llm(chat, "task")
    assert len(calls) == 2 and calls[0] == calls[1] and not chat.messages
    assert not agent.trace.segments
    agent.trace.generated_tokens = agent._llm.session.options.max_total_tokens
    with pytest.raises(EpisodeLimit, match="EpisodeTokenLimit"):
        await agent._query_llm(chat, "task")
    assert len(calls) == 2

def test_terminus_visible_completion_uses_sampled_qwen_markers(tmp_path):
    from agentic_critic.harbor_terminus import MilesTerminus2

    from tokenizers import Tokenizer as BackendTokenizer
    from tokenizers.models import WordLevel

    class MarkerTokenizer(Tokenizer):
        backend_tokenizer = BackendTokenizer(WordLevel({"<think>": 1, "</think>": 2, "<|im_end|>": 3, "<tool_call>": 4}))

        def get_vocab(self):
            raise AssertionError("Binding a fast tokenizer exported its vocabulary")

    agent = MilesTerminus2(logs_dir=tmp_path, model_name="Qwen/Qwen3.5-9B", parser_name="xml")
    agent.bind(tokenizer=MarkerTokenizer(), decode=None, config=TerminalConfig())
    parse = agent._llm._response_parts
    xml = list(map(ord, "  <response/>  "))
    assert parse(xml) == ("<response/>", None)
    assert parse([1, *xml]) == ("", "<response/>")
    assert parse([1, 2, *xml, 4, 120]) == ("<response/>", "")
    assert parse([120, 2, *xml, 3, 121]) == ("<response/>", "x")


async def test_terminus_observations_preserve_tmux_output(tmp_path):
    import asyncio
    import shlex
    import shutil
    import subprocess
    from types import SimpleNamespace

    from agentic_critic.harbor_terminus import MilesTerminus2

    if shutil.which("tmux") is None:
        pytest.skip("tmux is required to exercise terminal observations")
    socket = str(tmp_path / "tmux")
    target = "observation"

    def tmux(*args):
        return subprocess.check_output(["tmux", "-S", socket, *args], text=True)

    class LocalEnvironment:
        async def exec(self, command, user):
            prefix = 'tmux() { command tmux -S ' + shlex.quote(socket) + ' "$@"; }\n'
            result = subprocess.run(["sh", "-c", prefix + command], capture_output=True, text=True)
            return SimpleNamespace(return_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

    tmux("new-session", "-d", "-s", target, "cat")
    try:
        agent = MilesTerminus2(logs_dir=tmp_path, model_name="Qwen/Qwen3.5-9B", parser_name="xml")
        agent.bind(tokenizer=Tokenizer(), decode=None, config=TerminalConfig())
        from agentic_critic.terminus_tmux import TerminusTmuxEnvironment
        terminal = TerminusTmuxEnvironment(LocalEnvironment(), target)
        terminal.server, terminal.pane = tmux("display-message", "-p", "#{pid} #{pane_pid}").split()
        agent._session = SimpleNamespace(_session_name=target, _user=None, environment=terminal)
        agent._previous_pane = None
        first = await agent._observe_terminal()
        assert first == "Current Terminal Screen:\n" + tmux("capture-pane", "-p", "-t", target)
        cursor = agent._previous_pane[1]
        tmux("send-keys", "-t", target, "example", "Enter")
        for _ in range(100):
            if tmux("capture-pane", "-p", "-t", target).count("example") == 2:
                break
            await asyncio.sleep(0.01)
        delta = await agent._observe_terminal()
        assert delta == "New Terminal Output:\n" + tmux("capture-pane", "-p", "-t", target, "-S", str(cursor))
        same = await agent._observe_terminal()
        assert same == "Current Terminal Screen:\n" + tmux("capture-pane", "-p", "-t", target)
    finally:
        tmux("kill-server")


@pytest.mark.parametrize("cancelled", [False, True])
async def test_terminus_writes_final_harbor_trajectory_once(monkeypatch, tmp_path, cancelled):
    import asyncio
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from harbor.agents.terminus_2.terminus_2 import Terminus2
    from harbor.models.agent.context import AgentContext
    from harbor.models.trajectories import Step

    from agentic_critic.harbor_terminus import MilesTerminus2

    async def two_turns(self, **kwargs):
        for turn in (2, 3):
            self._n_episodes = turn - 1
            self._trajectory_steps.append(Step(step_id=turn, source="agent", message=f"turn {turn}"))
            self._dump_trajectory()
            assert not (tmp_path / "trajectory.json").exists()
        if cancelled:
            raise asyncio.CancelledError

    monkeypatch.setattr(Terminus2, "_run_agent_loop", two_turns)
    agent = MilesTerminus2(logs_dir=tmp_path, model_name="Qwen/Qwen3.5-9B", parser_name="xml")
    agent.bind(tokenizer=Tokenizer(), decode=None, config=TerminalConfig())
    agent._session = SimpleNamespace(get_incremental_output=AsyncMock(return_value="$"))
    run = agent.run("task", None, AgentContext())
    if cancelled:
        with pytest.raises(asyncio.CancelledError):
            await run
    else:
        await run
    steps = json.loads((tmp_path / "trajectory.json").read_text())["steps"]
    assert [s["message"] for s in steps[1:]] == ["turn 2", "turn 3"]
    trace = json.loads((tmp_path / "easyppo-trajectory.json").read_text())["trace"]
    assert trace["n_turns"] == 2


@pytest.mark.parametrize(
    "failure,probe_code,probe_error,ended",
    [
        ("failed to send non-blocking keys: no server running on /tmp/tmux-0/default", 1,
         "no server running on /tmp/tmux-0/default\n", True),
        ("Terminus could not observe tmux: can't find pane: terminus-2", 1,
         "can't find session: terminus-2\n", True),
        ("failed to send non-blocking keys: no server running on /tmp/tmux-0/default", 0, "", False),
        ("failed to send non-blocking keys: no server running on /tmp/tmux-0/default", 137, "", False),
        ("Container connection lost", None, "", False),
        ("cancelled", None, "", False),
    ],
)
async def test_terminus_terminal_exit_preserves_episode_and_infrastructure_failures(
    monkeypatch, tmp_path, failure, probe_code, probe_error, ended
):
    import asyncio
    import json
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from harbor.agents.terminus_2.terminus_2 import Terminus2
    from harbor.llms.chat import Chat
    from harbor.models.agent.context import AgentContext

    from agentic_critic.harbor_terminus import MilesTerminus2

    error = asyncio.CancelledError() if failure == "cancelled" else RuntimeError(failure)
    monkeypatch.setattr(Terminus2, "_execute_commands", AsyncMock(side_effect=error))
    probe = AsyncMock(return_value=SimpleNamespace(return_code=probe_code, stdout="", stderr=probe_error))
    session = SimpleNamespace(environment=SimpleNamespace(exec=probe), _session_name="terminus-2", _user=None)

    async def run(self, instruction, environment, context):
        await Chat(self._llm).chat(instruction)
        await self._execute_commands([], session)

    async def decode(prompt, limit):
        return completion('<response><commands><keystrokes duration="0.1">C-d</keystrokes></commands></response>')

    monkeypatch.setattr(Terminus2, "run", run)
    agent = MilesTerminus2(logs_dir=tmp_path, model_name="Qwen/Qwen3.5-9B", parser_name="xml")
    agent.bind(tokenizer=Tokenizer(), decode=decode, config=TerminalConfig())
    context = AgentContext()
    if ended:
        await agent.run("task", session.environment, context)
        assert agent.trace.exit_status == "SessionEnded" and agent.trace.truncated
    else:
        with pytest.raises(type(error)) as raised:
            await agent.run("task", session.environment, context)
        assert raised.value is error
    assert probe.await_count == int(probe_code is not None)
    recorded = json.loads((tmp_path / "easyppo-trajectory.json").read_text())
    assert recorded["trace"]["generated_tokens"] == context.n_output_tokens > 0
    assert sum(sum(part.loss_mask) for part in agent.trace.segments) == context.n_output_tokens


@pytest.mark.parametrize("evaluation", [False, True])
async def test_training_xml_rejects_before_first_action_and_after_five_unusable_turns(monkeypatch, tmp_path, evaluation):
    from unittest.mock import AsyncMock

    from harbor.llms.base import LLMResponse
    from agentic_critic.harbor_terminus import MilesTerminus2
    from agentic_critic.terminal_env import EpisodeLimit

    agent = MilesTerminus2(logs_dir=tmp_path, model_name="Qwen/Qwen3.5-9B", parser_name="xml")
    agent.bind(tokenizer=Tokenizer(), decode=None, config=TerminalConfig(), evaluation=evaluation)
    query = AsyncMock()
    monkeypatch.setattr(agent, "_query_llm", query)
    async def turn(text):
        query.return_value = LLMResponse(content=text)
        return await agent._handle_llm_interaction(None, "task")

    warning = "<response><commands>pwd</commands></response>"
    action = '<response><commands><keystrokes duration="1.0">pwd\n</keystrokes></commands></response>'
    assert "Commands section has text but no <keystrokes> elements" in (await turn(warning))[2]
    if evaluation:
        assert "ERROR:" in (await turn("invalid"))[2]
    else:
        with pytest.raises(EpisodeLimit, match="StrictOpening"):
            await turn("invalid")
    assert (await turn(action))[0]
    # A single malformed action mid-episode is recoverable.
    assert "ERROR:" in (await turn("invalid"))[2]
    for _ in range(2):
        assert (await turn(action))[0]
        for _ in range(4):
            await turn(warning)
    if evaluation:
        await turn(warning)
        await turn("invalid")
    else:
        with pytest.raises(EpisodeLimit, match="UnusableTurnLimit"):
            await turn(warning)


@pytest.mark.parametrize(
    "dataset,task_timeout,caller_cap,expected",
    [
        ("terminal-bench-2.1", 900, None, 5400),
        ("terminal-bench-2.1", 5400, None, 5400),
        ("terminal-bench-2.1", 7200, None, 5400),
        ("terminal-bench-2.1", 12000, None, 5400),
        ("terminal-bench-2.1", 12000, 3600, 3600),
        ("terminal-bench-2.1", None, None, None),
        ("other", 900, None, 2400),
        ("other", 12000, None, 12000),
    ],
)
async def test_eval_timeout_resolved_by_harbor(monkeypatch, tmp_path, dataset, task_timeout, caller_cap, expected):
    from harbor.trial.trial import Trial
    from agentic_critic.harbor_terminal import run_trial
    from tests.agentic_critic.test_terminal_data import make_task

    task = make_task(tmp_path)
    if task_timeout is not None:
        with (task / "task.toml").open("a") as f:
            f.write(f"[agent]\ntimeout_sec = {task_timeout}\n")

    async def inspect(trial):
        from harbor.verifier.factory import VerifierFactory
        from harbor.verifier.verifier import Verifier

        verifier = VerifierFactory.create_verifier_from_config(
            trial.config.verifier, task=trial.task, trial_paths=trial.paths, environment=trial.agent_environment,
        )
        assert type(verifier) is Verifier
        assert trial.config.agent.override_timeout_sec == expected
        assert trial.agent_timeout_sec == expected
        return SimpleNamespace(exception_info=None, verifier_result=SimpleNamespace(rewards={"reward": 1.0}))

    monkeypatch.setattr(Trial, "run", inspect)
    _, rewards, _ = await run_trial(
        task_path=task, trials_dir=tmp_path / "trials", environment="docker",
        task_metadata={"dataset": dataset}, tokenizer=Tokenizer(), decode=None, config=TerminalConfig(),
        agent_protocol="terminus-2", evaluation=True, min_agent_timeout_sec=2400, max_agent_timeout_sec=caller_cap,
    )
    assert rewards == {"reward": 1.0}


@pytest.mark.parametrize("task_timeout,expected", [(3600, 2400), (1200, 1200), (None, None)])
async def test_terminus_train_timeout_capped_at_2400(monkeypatch, tmp_path, task_timeout, expected):
    from harbor.trial.trial import Trial
    from agentic_critic.harbor_terminal import run_trial
    from tests.agentic_critic.test_terminal_data import make_task

    task = make_task(tmp_path)
    if task_timeout is not None:
        with (task / "task.toml").open("a") as f:
            f.write(f"[agent]\ntimeout_sec = {task_timeout}\n")

    async def inspect(trial):
        assert trial.config.agent.override_timeout_sec == expected
        assert trial.agent_timeout_sec == expected
        return SimpleNamespace(exception_info=None, verifier_result=None)

    monkeypatch.setattr(Trial, "run", inspect)
    _, rewards, _ = await run_trial(task_path=task, trials_dir=tmp_path / "trials", environment="docker",
                                    task_metadata={}, tokenizer=Tokenizer(), decode=None, config=TerminalConfig(),
                                    agent_protocol="terminus-2", evaluation=False, max_agent_timeout_sec=2400)
    assert rewards == {}
