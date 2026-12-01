"""Critic samples and value-position mappings for shared and full-history contexts.

`critic_episode` builds one complete episode sample and the response spans needed
by Miles to return values to the actor's segment samples. `critic_segments` builds
per-segment inputs with optional historical prefixes and explicit truncation counts.
"""

from agentic_critic.critic_input import Segment

MODES = ("shared", "full")


def memory_critic_dp_size(args) -> int:
    trainer_gpus = args.actor_num_nodes * args.actor_num_gpus_per_node
    tp_size = args.tensor_model_parallel_size
    if trainer_gpus <= 0 or tp_size <= 0 or trainer_gpus % tp_size:
        raise ValueError("Memory critic trainer GPUs must form complete tensor-parallel groups")
    return trainer_gpus // tp_size


def validate_memory_critic_batch_size(num_episodes: int, critic_steps: int, dp_size: int) -> None:
    """Check that a full rollout divides into equal episode counts per critic step and DP rank."""
    if num_episodes % (critic_steps * dp_size):
        raise ValueError("Memory critic episode count must be divisible by critic steps times trainer DP size")


def critic_packing_budget(args) -> int | None:
    limit = getattr(args, "critic_max_tokens_per_gpu", None)
    return args.max_tokens_per_gpu if limit is None else limit


def full_history_draw_length(rows, mode: str) -> int:
    """Training admission length for the entire draw, independent of actor compaction."""
    if mode in ("full_detach", "actor-summary"):
        # Every sibling carries the same exact memory segments, including environment observations.
        segments = getattr(rows[0], "critic_segments", None)
        if segments is not None:
            return sum(len(segment["tokens"]) for segment in segments)
        if "generated_tokens" in (rows[0].metadata or {}):
            raise ValueError("Cannot check terminal rollout length: completed sample is missing critic_segments")
        # Non-terminal producers may not carry chronological memory; retain their existing admission policy.
        return 0
    # Plain full_history also allows unannotated actor rows to be packed independently.
    lengths = []
    for row in rows:
        tokens = getattr(row, "critic_tokens", None)
        lengths.append(len(row.tokens if tokens is None else tokens))
    return max(lengths)


def critic_segments(segments: list[Segment], mode: str, max_len: int | None = None) -> tuple[list[Segment], list[int]]:
    """Critic samples for one episode and, per sample, how many history tokens were cut to fit ``max_len``.

    The cut removes the oldest tokens of the history before the segment, never the segment itself: a cut is an
    implicit compaction of the critic's input and must be reported. A segment that alone exceeds ``max_len`` is
    returned whole (the actor trains on it at that length too).
    """
    assert mode in MODES
    out, cuts, history = [], [], []
    for seg in segments:
        prefix = history if mode == "full" else []
        cut = max(len(prefix) + len(seg.tokens) - max_len, 0) if max_len is not None else 0
        cut = min(cut, len(prefix))
        out.append(Segment(tokens=prefix[cut:] + seg.tokens, response_length=seg.response_length, loss_mask=list(seg.loss_mask)))
        cuts.append(cut)
        history = history + seg.tokens
    return out, cuts


def critic_tokens(segments: list[Segment]) -> int:
    """Tokens the critic processes for these samples in one pass."""
    return sum(len(s.tokens) for s in segments)


def critic_episode(segments: list[Segment]) -> tuple[Segment, list[tuple[int, int]]]:
    """One critic sample for a whole episode, and where each segment's values sit in it.

    The sample's tokens are the segments concatenated in time order. Its response region starts at the first
    segment's response region and runs to the end, with mask 1 exactly on the actor's tokens (later segments'
    prompts are masked like any other non-actor text). Returns the sample and, per segment, (start, length) of that
    segment's response region inside the sample's response region. Miles reads the value of a token at the position
    before it, so `values[start : start + length]` are the values of that segment's response tokens, each read
    with the whole earlier history in view.
    """
    tokens: list[int] = []
    absolute = []
    for seg in segments:
        offset = len(tokens)
        tokens.extend(seg.tokens)
        absolute.append((offset + seg.response_start, offset + len(seg.tokens)))
    first = absolute[0][0]
    mask = [0] * (len(tokens) - first)
    for seg, (a, b) in zip(segments, absolute, strict=True):
        mask[a - first : b - first] = seg.loss_mask
    return Segment(tokens=tokens, response_length=len(tokens) - first, loss_mask=mask), [(a - first, b - a) for a, b in absolute]
