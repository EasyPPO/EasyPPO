"""Segment boundaries for a packed, detached-memory critic forward.

Only the current forward owns these states. The model's usual activation
checkpointing can therefore call the same forward again without a cache reset.
"""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import groupby
from operator import attrgetter

import torch


@dataclass(frozen=True)
class MemorySegment:
    start: int
    end: int
    episode_start: int


def memory_segments(packed_seq_params, total_tokens: int) -> tuple[MemorySegment, ...] | None:
    """Resolve real episode segments and isolate any trailing THD padding."""
    lengths = getattr(packed_seq_params, "critic_segment_lengths", None)
    if lengths is None:
        return None
    if packed_seq_params.qkv_format != "thd":
        raise ValueError("Detached critic memory requires THD packed sequences")
    boundaries = packed_seq_params.cu_seqlens_host
    if not boundaries or boundaries[0] != 0 or boundaries[-1] != total_tokens:
        raise ValueError("Detached critic memory boundaries do not cover the packed tokens")
    if len(boundaries) - len(lengths) not in (1, 2):
        raise ValueError("Detached critic memory needs one segment-length list per real sequence")
    segments = []
    for i, own in enumerate(lengths):
        start = boundaries[i]
        if not own or any(type(length) is not int or length <= 0 for length in own):
            raise ValueError("Detached critic segment lengths must be positive integers")
        if sum(own) != boundaries[i + 1] - start:
            raise ValueError("Detached critic segment lengths do not cover their episode")
        for length in own:
            segments.append(MemorySegment(start, start + length, boundaries[i]))
            start += length
    if len(boundaries) == len(lengths) + 2:
        start, end = boundaries[-2:]
        if end <= start:
            raise ValueError("Detached critic padding sequence must be nonempty")
        segments.append(MemorySegment(start, end, start))
    return tuple(segments) if any(len(own) > 1 for own in lengths) else None


class _DetachedPrefix(torch.autograd.Function):
    """Borrow the complete KV slice in forward and send gradients only to its suffix."""

    @staticmethod
    def forward(ctx, history, suffix):
        ctx.length = suffix.shape[0]
        return history

    @staticmethod
    def backward(ctx, grad):
        return None, grad[-ctx.length :]


def _detached_episode_kv(kv: torch.Tensor) -> torch.Tensor:
    # TE needs contiguous, zero-offset KV. Rebase once, then all prefixes share storage.
    kv = kv.detach()
    if kv.storage_offset() or not kv.is_contiguous():
        return kv.clone(memory_format=torch.contiguous_format)
    return kv


def detached_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    segments: tuple[MemorySegment, ...],
    attend: Callable,
) -> torch.Tensor:
    """Call an existing bottom-right causal kernel with detached prefix KV.

    Q/K already carry the original episode positions from native RoPE. Only
    K/V belonging to earlier segments are detached; this segment's K/V retain
    their gradients. Head dimensions remain local to the native TP rank.
    """
    outputs = []
    for episode_start, episode in groupby(segments, key=attrgetter("episode_start")):
        episode = tuple(episode)
        episode_end = episode[-1].end
        episode_key = _detached_episode_kv(key[episode_start:episode_end])
        episode_value = _detached_episode_kv(value[episode_start:episode_end])
        for segment in episode:
            start, end = segment.start, segment.end
            prefix_length = end - episode_start
            own_key = _DetachedPrefix.apply(episode_key[:prefix_length], key[start:end])
            own_value = _DetachedPrefix.apply(episode_value[:prefix_length], value[start:end])
            outputs.append(attend(query[start:end], own_key, own_value))
    return torch.cat(outputs, dim=0)


def detached_stateful_segments(segments: tuple[MemorySegment, ...], step: Callable) -> torch.Tensor:
    """Run an existing conv/recurrent kernel and detach its state at each boundary."""
    outputs, state = [], None
    for i, segment in enumerate(segments):
        carry = i + 1 < len(segments) and segments[i + 1].episode_start == segment.episode_start
        output, state = step(segment.start, segment.end, state, carry)
        outputs.append(output)
        state = tuple(tensor.detach() for tensor in state) if carry else None
    return torch.cat(outputs, dim=1)
