"""Data buffer between fully-async rollout production and training consumption.

``DataBuffer`` is the contract (put / get / metrics / checkpoint state); ``DefaultDataBuffer``
is the built-in implementation, replaceable via ``--custom-async-data-buffer-path``.
Every group-level decision lives here — what to keep, what to hand to
``--async-unused-samples-handler`` — so a custom buffer owns all of it. Only
``--rollout-sample-filter-path`` stays outside: it runs on the assembled batch.
"""

import asyncio
import copy
import logging
import random
import time
from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import Enum
from numbers import Real
from typing import Any

from agentic_critic.miles_samples import critic_packing_budget, full_history_draw_length, memory_critic_dp_size
from miles.backends.megatron_utils.megatron_config import resolve_megatron_config
from miles.rollout.filter_hub.base_types import MetricGatherer, call_dynamic_filter, iter_samples
from miles.rollout.filter_hub.common_filters import (
    GroupWeightVersionStats,
    apply_aborted_filter,
    apply_missing_reward_filter,
    group_staleness,
    group_weight_version_stats,
)
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.function_registry import load_function
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# A finished group is list[Sample], or list[list[Sample]] when a generate function
# returns multiple samples per trajectory (e.g. multi-agent).
Group = list[Sample | list[Sample]]

DATA_BUFFER_PATH_PER_MODEL_FLAG = "--custom-async-data-buffer-path-per-model"

NO_PROGRESS_WARN_SECS = 30.0


class UnusedReason(str, Enum):
    ABORTED = "aborted"
    STALE = "stale"


def add_data_buffer_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--async-data-buffer-selection",
        type=str,
        choices=("fifo", "submit_fifo", "random"),
        default="fifo",
        help=(
            "Among completed groups, 'fifo' selects in completion order (default). "
            "'submit_fifo' selects in rollout submission order, with unstamped groups first and ties in completion order. "
            "'random' samples uniformly without replacement."
        ),
    )
    parser.add_argument("--async-min-group-draws", type=int, default=1,
                        help="Minimum surviving draws required to admit a finished prompt group.")
    parser.add_argument(
        DATA_BUFFER_PATH_PER_MODEL_FLAG,
        type=str,
        nargs="+",
        default=None,
        metavar="MODEL_ID=PATH",
        help=(
            "Per policy form of --custom-async-data-buffer-path, e.g. "
            "--custom-async-data-buffer-path-per-model solver=pkg.SolverBuffer. A run training several "
            "policies composes one buffer per policy (see DefaultMultiDataBuffer); each model id named "
            "here gets that class instead of the built-in one, and every model id left out keeps it. "
            "The model ids are the --megatron-config ones."
        ),
    )


# =================================== shared ===================================


def first_sample(group: Group) -> Sample:
    return group[0][0] if isinstance(group[0], list) else group[0]


@dataclass(frozen=True)
# ================================== contract ==================================


class DataBufferConstructorInput:
    args: Namespace
    unused_handler_fn: Callable[
        [list[Sample], UnusedReason], None
    ]  # --async-unused-samples-handler, applied to unused groups
    on_buffer_change: Callable[[], None] = lambda: None


@dataclass
class DataBufferInput:
    prompt_group: list[Sample]  # resubmittable, for recycling
    group: Group  # finished samples
    partial: bool = False  # only a subset of the original draws remains


MULTI_POLICY_CHECKPOINT_UNSUPPORTED = "multi-policy rollout state is not checkpointed"


class DataBuffer(ABC):
    """Store for finished groups between rollout production and training consumption.

    The producer puts each finished group as it completes; the consumer gets a whole
    training batch at once; get_metrics is collected once per training step. Storage,
    ordering, and filtering are invisible to callers — an implementation is free
    to reject a group on put, on get, or not at all.
    """

    @abstractmethod
    async def put(self, input: DataBufferInput) -> bool | None:
        """Accept a finished group; may store it, reject it, or evict to make room."""

    @abstractmethod
    async def get(self, *, num_groups: int, **context) -> list[DataBufferInput]:
        """Return a batch of ``num_groups`` full groups or the same number of valid draws.

        ``context`` is the extra information for sample processing at get() time,
        including the ``trainer_model_id`` whose groups are asked for.
        """

    @abstractmethod
    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        """Report the metrics of one policy since its previous call (its window counters reset here)."""

    def buffered_group_count(self) -> int:
        """Required when full-pipeline active-group budgeting is enabled."""
        raise NotImplementedError(f"{type(self).__name__} must implement buffered_group_count() for active slots")

    def state_dict(self) -> Any:
        raise NotImplementedError(f"{type(self).__name__} must implement state_dict() for checkpointing")

    def snapshot_for_background_save(self) -> Any:
        return copy.deepcopy(self.state_dict())

    def load_state_dict(self, state: Any) -> None:
        raise NotImplementedError(f"{type(self).__name__} must implement load_state_dict() for checkpointing")


# ============================= one policy buffer ==============================


@dataclass
class _BufferCheckpoint:
    entries: list[DataBufferInput]
    overlength_total: int
    overlength_since_metrics: int


class DefaultDataBuffer(DataBuffer):
    """Buffer of finished groups, filtering out what training should not see.

    Rejected on put, because the verdict is fixed once the group is generated:

    - full-history critic rows above the configured packing budget (discard their entire draw)
    - terminal infrastructure failures (discard the affected draws and skip empty groups)
    - other aborted groups (the generate function gave up, e.g. an agentic collect timeout)
    - groups with a missing reward
    - groups ``--dynamic-sampling-filter-path`` does not keep

    Rejected on get, because staleness depends on when the group is consumed:

    - groups beyond ``--max-weight-staleness``

    Dataflow control options:

    (1) capacity: ``--async-data-buffer-capacity-factor`` bounds the buffer at
        floor(factor * rollout_batch_size) groups; when full, put blocks until
        training consumes.
    (2) unused handling: ``--async-unused-samples-handler`` decides what happens
        to aborted and stale groups: drop discards them, retry recycles their
        prompts for regeneration. Missing-reward and custom-filter rejections
        are discarded directly.
    (3) ``--async-data-buffer-selection=fifo`` (default) selects groups in completion order.
        ``submit_fifo`` selects completed groups by ascending ``submit_seq`` (earliest
        submitted first). Unstamped groups (-1) come first and ties keep completion order.
        ``random`` samples uniformly without replacement using ``--rollout-seed``.
    """

    def __init__(self, input: DataBufferConstructorInput):
        args = input.args
        self._args = args

        self._buffer: list[DataBufferInput] = []
        self._selection = getattr(args, "async_data_buffer_selection", "fifo")
        if self._selection not in ("fifo", "submit_fifo", "random"):
            raise ValueError(f"Unsupported --async-data-buffer-selection: {self._selection!r}")
        self._rng = random.Random(getattr(args, "rollout_seed", 42))
        assert args.async_data_buffer_capacity_factor > 0
        self._allow_short_batch = getattr(args, "allow_partial_train_step", False) and getattr(
            args, "critic_context_mode", None
        ) in ("full_detach", "actor-summary")
        self._minimum_draws = memory_critic_dp_size(args) if self._allow_short_batch else 1
        self._min_group_draws = getattr(args, "async_min_group_draws", 1)
        if not 1 <= self._min_group_draws <= args.n_samples_per_prompt:
            raise ValueError("--async-min-group-draws must be between 1 and --n-samples-per-prompt")
        self._capacity = int(args.async_data_buffer_capacity_factor * args.rollout_batch_size)
        assert self._capacity >= args.rollout_batch_size, (
            f"buffer capacity {self._capacity} is below the rollout batch of {args.rollout_batch_size} groups that "
            f"one get asks for, so --async-data-buffer-capacity-factor must be at least 1.0"
        )

        self._on_buffer_change = input.on_buffer_change
        self._unused_handler_fn = input.unused_handler_fn
        self._dynamic_filter = load_function(args.dynamic_sampling_filter_path)
        self._cond = asyncio.Condition()
        self._current_version: int | None = None

        self._metric_gatherer = MetricGatherer()
        self._terminal_infra_failures: Counter[str] = Counter()
        self._last_overlength_event = {}
        self._terminal_infra_total: Counter[str] = Counter()
        self._critic_overlength_drops = 0
        self._metric_critic_overlength_drops = 0
        self._queue_reward_sum_at_get: float | None = None
        self._metric_aborted_groups = 0
        self._metric_stale_groups = 0
        self._metric_consumed_staleness: list[int] = []
        self._metric_selected_newest_lag: list[int] = []
        self._metric_selected_version_span: list[int] = []
        self._metric_selected_token_lag_sum = 0.0
        self._metric_selected_versioned_tokens = 0
        self._metric_selected_samples = 0
        self._metric_selected_versioned_samples = 0

    def buffered_group_count(self) -> int:
        return len(self._buffer)

    async def put(self, input: DataBufferInput) -> bool:
        if not self._keep_fitting_critic_draws(input) or not self._preput_filter(input) or not self._enough_draws(input):
            self._on_buffer_change()
            return False

        async with self._cond:
            while self._batch_ready(self._capacity):
                await self._cond.wait()
            self._buffer.append(input)
            self._cond.notify_all()
            return True

    def _enough_draws(self, entry: DataBufferInput) -> bool:
        if len(entry.group) >= self._min_group_draws:
            return True
        logger.info("Dropping group with %d surviving draws below minimum %d", len(entry.group), self._min_group_draws)
        self._metric_gatherer.on_dynamic_filter_drop(reason="insufficient_group_draws")
        SampleOwnershipRecorder.log_dropped_samples(
            args=self._args, samples=entry.prompt_group, reason="insufficient_group_draws"
        )
        return False

    def _keep_fitting_critic_draws(self, entry: DataBufferInput) -> bool:
        if not entry.group:
            return False
        mode = getattr(self._args, "critic_context_mode", "shared")
        if mode not in ("full_detach", "actor-summary", "full_history"):
            return True
        limit = critic_packing_budget(self._args)
        if limit is None:
            return True

        dropped = set()
        for i, draw in enumerate(entry.group):
            rows = draw if isinstance(draw, list) else [draw]
            if not rows:
                continue
            length = full_history_draw_length(rows, mode)
            if length <= limit:
                continue
            dropped.add(i)
            self._critic_overlength_drops += 1
            self._metric_critic_overlength_drops += 1
            prompt = entry.prompt_group[i]
            meta = rows[0].metadata or {}
            logger.warning(
                "Dropping oversized critic episode: task=%s trial=%s sample=%s tokens=%d limit=%d",
                meta.get("task_path"), meta.get("trial_dir"), prompt.index, length, limit,
            )
            event = {
                "critic_overlength/dropped": self._critic_overlength_drops,
                "critic_overlength/tokens": length,
                "critic_overlength/limit": limit,
            }
            if prompt.index is not None:
                event["critic_overlength/sample_index"] = prompt.index
            if isinstance(meta.get("source_index"), int):
                event["critic_overlength/source_index"] = meta["source_index"]
            self._last_overlength_event = event

        if dropped:
            SampleOwnershipRecorder.log_dropped_samples(
                args=self._args, samples=[entry.prompt_group[i] for i in sorted(dropped)],
                reason="critic_history_overlength",
            )
            entry.group = [draw for i, draw in enumerate(entry.group) if i not in dropped]
            entry.prompt_group = [prompt for i, prompt in enumerate(entry.prompt_group) if i not in dropped]
            entry.partial = True
        return bool(entry.group)

    def _preput_filter(self, input: DataBufferInput) -> bool:
        failures = Counter()
        kept_indices = []
        for i, draw in enumerate(input.group):
            # Terminal generation emits a single aborted sample even for a compacted trial.
            kind = None
            if isinstance(draw, Sample) and draw.status == Sample.Status.ABORTED:
                kind = (draw.metadata or {}).get("terminal_infra_failure_type")
            if kind:
                failures[kind] += 1
            else:
                kept_indices.append(i)
        if failures:
            self._terminal_infra_failures.update(failures)
            self._terminal_infra_total.update(failures)
            SampleOwnershipRecorder.log_dropped_samples(
                args=self._args, samples=[p for i, p in enumerate(input.prompt_group) if i not in kept_indices],
                reason="terminal_infrastructure",
            )
            if not kept_indices:
                self._metric_aborted_groups += 1
                return False
            input.partial = True
            input.group = [input.group[i] for i in kept_indices]
            input.prompt_group = [input.prompt_group[i] for i in kept_indices]

        if not apply_aborted_filter(self._args, input.group).keep:
            self._metric_aborted_groups += 1
            self._unused_handler_fn(input.prompt_group, UnusedReason.ABORTED)
            return False

        output = apply_missing_reward_filter(self._args, input.group)
        if not output.keep:
            self._metric_gatherer.on_dynamic_filter_drop(reason=output.reason)
            SampleOwnershipRecorder.log_dropped_samples(
                args=self._args, samples=input.prompt_group, reason="missing_reward"
            )
            return False

        self._metric_gatherer.on_group_before_dynamic_filter(self._args, input.group)
        output = call_dynamic_filter(self._dynamic_filter, self._args, input.group)
        if not output.keep:
            self._metric_gatherer.on_dynamic_filter_drop(reason=output.reason)
            SampleOwnershipRecorder.log_dropped_samples(
                args=self._args, samples=input.prompt_group, reason="dynamic_filter"
            )
            return False
        return True

    def _batch_ready(self, num_groups: int) -> bool:
        if len(self._buffer) < num_groups:
            return False
        checked = self._buffer if self._selection == "random" else self._buffer[:num_groups]
        if self._allow_short_batch or not any(entry.partial for entry in checked):
            return True
        return sum(len(entry.group) for entry in self._buffer) >= num_groups * self._args.n_samples_per_prompt

    async def get(self, *, num_groups: int, current_version: int | None = None, **_) -> list[DataBufferInput]:
        if current_version is not None:
            self._current_version = current_version
        async with self._cond:
            deadline = time.monotonic() + NO_PROGRESS_WARN_SECS
            taken: set[int] | None = None
            while True:
                # filters at retrieving sample: staleness filter
                self._drop_stale(current_version)
                if self._selection == "submit_fifo":
                    self._buffer.sort(key=lambda entry: getattr(entry.prompt_group[0], "submit_seq", -1))
                if self._batch_ready(num_groups):
                    if not self._allow_short_batch:
                        break
                    if self._selection == "random":
                        taken = set(self._rng.sample(range(len(self._buffer)), num_groups))
                        selected = [entry for i, entry in enumerate(self._buffer) if i in taken]
                    else:
                        selected = self._buffer[:num_groups]
                    draws = sum(len(entry.group) for entry in selected)
                    if draws >= self._minimum_draws:
                        break
                    logger.warning(
                        "Skipping filtered rollout batch with %d draws for %d DP ranks", draws, self._minimum_draws
                    )
                    SampleOwnershipRecorder.log_dropped_samples(
                        args=self._args,
                        samples=[prompt for entry in selected for prompt in entry.prompt_group],
                        reason="insufficient_draws_for_dp",
                    )
                    if taken is not None:
                        self._buffer = [entry for i, entry in enumerate(self._buffer) if i not in taken]
                        taken = None
                    else:
                        del self._buffer[:num_groups]
                    self._on_buffer_change()
                    self._cond.notify_all()
                    continue
                if (remaining := deadline - time.monotonic()) <= 0:
                    logger.warning(f"No completed rollout groups for {NO_PROGRESS_WARN_SECS}s")
                    deadline = time.monotonic() + NO_PROGRESS_WARN_SECS
                    remaining = NO_PROGRESS_WARN_SECS
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    pass

            self._queue_reward_sum_at_get = self._queue_reward_sum()
            if self._selection == "random":
                if not self._allow_short_batch and any(entry.partial for entry in self._buffer):
                    remaining = num_groups * self._args.n_samples_per_prompt
                    taken_map: dict[int, DataBufferInput] = {}
                    split_remainder: dict[int, DataBufferInput] = {}
                    for idx in self._rng.sample(range(len(self._buffer)), len(self._buffer)):
                        entry = self._buffer[idx]
                        if remaining <= len(entry.group):
                            if remaining < len(entry.group):
                                # Carry unused draws into the next batch, including their retry prompts.
                                taken_map[idx] = DataBufferInput(
                                    entry.prompt_group[:remaining], entry.group[:remaining], partial=True,
                                )
                                split_remainder[idx] = DataBufferInput(
                                    entry.prompt_group[remaining:], entry.group[remaining:], partial=True,
                                )
                            else:
                                taken_map[idx] = entry
                            break
                        taken_map[idx] = entry
                        remaining -= len(entry.group)
                    entries = [taken_map[i] for i in range(len(self._buffer)) if i in taken_map]
                    new_buffer: list[DataBufferInput] = []
                    for i, entry in enumerate(self._buffer):
                        if i in split_remainder:
                            new_buffer.append(split_remainder[i])
                        elif i not in taken_map:
                            new_buffer.append(entry)
                    self._buffer = new_buffer
                else:
                    if taken is None:
                        taken = set(self._rng.sample(range(len(self._buffer)), num_groups))
                    entries = [entry for i, entry in enumerate(self._buffer) if i in taken]
                    self._buffer = [entry for i, entry in enumerate(self._buffer) if i not in taken]
            else:
                count = num_groups
                if not self._allow_short_batch and any(entry.partial for entry in self._buffer[:count]):
                    remaining = num_groups * self._args.n_samples_per_prompt
                    for count, entry in enumerate(self._buffer, 1):
                        if remaining <= len(entry.group):
                            if remaining < len(entry.group):
                                # Carry unused draws into the next batch, including their retry prompts.
                                self._buffer.insert(count, DataBufferInput(
                                    entry.prompt_group[remaining:], entry.group[remaining:], partial=True,
                                ))
                                self._buffer[count - 1] = DataBufferInput(
                                    entry.prompt_group[:remaining], entry.group[:remaining], partial=True,
                                )
                            break
                        remaining -= len(entry.group)
                entries = self._buffer[:count]
                del self._buffer[:count]
            self._on_buffer_change()
            self._cond.notify_all()  # wake producers blocked on a full buffer
            for entry in entries:
                version_stats = group_weight_version_stats(entry.group)
                if (staleness := version_stats.oldest_lag(current_version)) is not None:
                    self._metric_consumed_staleness.append(staleness)
                self._record_selected_version_stats(version_stats, current_version)
            return entries

    def _queue_reward_sum(self) -> float | None:
        """Sum raw rewards over queued draws, weighting each compacted episode once."""
        total = 0.0
        for entry in self._buffer:
            for draw in entry.group:
                rows = draw if isinstance(draw, list) else [draw]
                if rows:
                    rewards = [row.get_reward_value(self._args) for row in rows]
                    if not all(isinstance(reward, Real) for reward in rewards):
                        return None
                    total += sum(rewards) / len(rewards)
        return total

    def _drop_stale(self, current_version: int | None) -> None:
        limit = self._args.max_weight_staleness
        kept: list[DataBufferInput] = []
        dropped = False
        for entry in self._buffer:
            staleness = group_staleness(entry.group, current_version)
            if limit is None or staleness is None or staleness <= limit:
                kept.append(entry)
            else:
                dropped = True
                logger.info(f"Filtered stale group ({staleness=} > max={limit})")
                self._metric_stale_groups += 1
                self._unused_handler_fn(entry.prompt_group, UnusedReason.STALE)

        if dropped:
            self._buffer = kept
            self._on_buffer_change()
            self._cond.notify_all()

    def _record_selected_version_stats(
        self,
        stats: GroupWeightVersionStats,
        current_version: int | None,
    ) -> None:
        self._metric_selected_samples += stats.sample_count
        self._metric_selected_versioned_samples += stats.versioned_sample_count

        if stats.oldest_version is not None and stats.newest_version is not None:
            self._metric_selected_version_span.append(stats.newest_version - stats.oldest_version)

        newest_lag = stats.newest_lag(current_version)
        if newest_lag is not None:
            self._metric_selected_newest_lag.append(newest_lag)

        token_weighted_lag = stats.token_weighted_lag(current_version)
        if token_weighted_lag is not None:
            self._metric_selected_token_lag_sum += token_weighted_lag * stats.versioned_token_count
            self._metric_selected_versioned_tokens += stats.versioned_token_count

    def state_dict(self) -> list[DataBufferInput] | _BufferCheckpoint:
        entries = list(self._buffer)
        if self._critic_overlength_drops:
            return _BufferCheckpoint(entries, self._critic_overlength_drops, self._metric_critic_overlength_drops)
        return entries

    def snapshot_for_background_save(self):
        state = self.state_dict()
        # Custom drain callbacks can edit generated arrays in place.
        if any(getattr(self._args, hook, None) for hook in (
            "rollout_sample_filter_path", "custom_rollout_log_function_path",
            "custom_reward_post_process_path", "custom_convert_samples_to_train_data_path",
        )):
            return copy.deepcopy(state)
        # Native consumers read or rebind finished payloads. Freeze sample shells,
        # retry prompts and metadata together, preserving shared sibling histories.
        memo = {}
        for entry in self._buffer:
            for sample in iter_samples(entry.group):
                for field in (
                    "tokens", "loss_mask", "rollout_log_probs", "rollout_topk_token_ids",
                    "rollout_topk_log_probs", "rollout_sampling_mask", "critic_tokens",
                    "critic_loss_mask", "critic_segments",
                ):
                    if (payload := getattr(sample, field, None)) is not None:
                        memo[id(payload)] = payload
        return copy.deepcopy(state, memo)

    def load_state_dict(self, state: list[DataBufferInput] | _BufferCheckpoint) -> None:
        assert not self._buffer
        if isinstance(state, _BufferCheckpoint):
            self._critic_overlength_drops = state.overlength_total
            self._metric_critic_overlength_drops = state.overlength_since_metrics
            state = state.entries
        self._buffer = [entry for entry in state if self._keep_fitting_critic_draws(entry) and self._enough_draws(entry)]

    def requeue_oversized_replay(self, samples: list[Sample]) -> bool:
        """Salvage healthy draws from a prefetched batch captured before packing on an older run."""
        if getattr(self._args, "critic_context_mode", None) not in ("full_detach", "actor-summary", "full_history"):
            return False
        groups = {}
        for row in samples:
            source = row.lineage.source_sample_index if row.lineage else row.rollout_id
            source = row.index if source is None else source
            groups.setdefault(row.group_index, {}).setdefault(source, []).append(row)

        entries = []
        for draws in groups.values():
            # The snapshot contains only completed rows. Reconstruct their original prompt identities.
            prompts = []
            for source, rows in draws.items():
                prompt = replace(rows[0], index=source, lineage=None, rollout_id=None)
                prompt.reset_for_retry()
                prompts.append(prompt)
            entry = DataBufferInput(prompt_group=prompts, group=list(draws.values()))
            self._keep_fitting_critic_draws(entry)
            entries.append(entry)

        if not any(entry.partial or len(entry.group) < self._min_group_draws for entry in entries):
            return False
        for entry in entries:
            entry.partial = len(entry.group) != self._args.n_samples_per_prompt
        self._buffer[:0] = [entry for entry in entries if entry.group and self._enough_draws(entry)]
        return True

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        prefix = "rollout/fully_async/"
        metrics = {
            **self._last_overlength_event,
            "critic_overlength/dropped": self._critic_overlength_drops,
            "infra/failed_draws": self._terminal_infra_total.total(),
            **{f"infra/by_type/{kind}": n for kind, n in self._terminal_infra_total.items()},
            f"{prefix}critic_overlength_dropped": self._metric_critic_overlength_drops,
            f"{prefix}terminal_infra_failures": self._terminal_infra_failures.total(),
            **{f"{prefix}terminal_infra_failures/{kind}": n for kind, n in self._terminal_infra_failures.items()},
            f"{prefix}queue_size": len(self._buffer),
            f"{prefix}aborted_groups_filtered": self._metric_aborted_groups,
            f"{prefix}stale_groups_filtered": self._metric_stale_groups,
            **self._metric_gatherer.collect(),
        }
        if self._queue_reward_sum_at_get is not None:
            metrics[f"{prefix}queue_reward_sum_at_get"] = self._queue_reward_sum_at_get
            self._queue_reward_sum_at_get = None
        if consumed := self._metric_consumed_staleness:
            metrics[f"{prefix}avg_staleness"] = sum(consumed) / len(consumed)
            metrics[f"{prefix}max_staleness"] = max(consumed)
        if newest_lag := self._metric_selected_newest_lag:
            metrics[f"{prefix}avg_post_generation_staleness"] = sum(newest_lag) / len(newest_lag)
            metrics[f"{prefix}max_post_generation_staleness"] = max(newest_lag)
        if version_span := self._metric_selected_version_span:
            metrics[f"{prefix}avg_generation_version_span"] = sum(version_span) / len(version_span)
            metrics[f"{prefix}max_generation_version_span"] = max(version_span)
        if self._metric_selected_versioned_tokens:
            metrics[f"{prefix}token_weighted_staleness"] = (
                self._metric_selected_token_lag_sum / self._metric_selected_versioned_tokens
            )
        if self._metric_selected_samples:
            metrics[f"{prefix}weight_version_sample_coverage"] = (
                self._metric_selected_versioned_samples / self._metric_selected_samples
            )
        buffered = [
            s for entry in self._buffer if (s := group_staleness(entry.group, self._current_version)) is not None
        ]
        if buffered:
            metrics[f"{prefix}buffer_avg_staleness"] = sum(buffered) / len(buffered)
            metrics[f"{prefix}buffer_max_staleness"] = max(buffered)

        self._metric_gatherer = MetricGatherer()
        self._metric_consumed_staleness = []
        self._metric_selected_newest_lag = []
        self._metric_selected_version_span = []
        self._metric_selected_token_lag_sum = 0.0
        self._metric_selected_versioned_tokens = 0
        self._metric_selected_samples = 0
        self._metric_selected_versioned_samples = 0
        self._metric_critic_overlength_drops = 0
        self._last_overlength_event = {}
        self._terminal_infra_failures.clear()
        self._metric_aborted_groups = self._metric_stale_groups = 0
        return metrics


# ============================ multi policy buffer =============================


class DefaultMultiDataBuffer(DataBuffer):
    """One plain ``DefaultDataBuffer`` per policy model, composed.

    Each policy consumes at its own pace, so each gets its own capacity, staleness accounting and
    metrics, and the single-policy buffer stays untouched.
    """

    def __init__(self, input: DataBufferConstructorInput):
        paths = _parse_data_buffer_paths(input.args.custom_async_data_buffer_path_per_model)
        model_ids = resolve_megatron_config(input.args).model_ids
        assert not (unknown := sorted(set(paths) - set(model_ids))), (
            f"{DATA_BUFFER_PATH_PER_MODEL_FLAG} names {unknown}, which train no policy of this run "
            f"({sorted(model_ids)})"
        )
        self._inners: dict[str, DataBuffer] = {
            model_id: (load_function(paths.get(model_id)) or DefaultDataBuffer)(input) for model_id in model_ids
        }

    async def put(self, input: DataBufferInput) -> None:
        # TODO: a full inner blocks the one producer for every policy; give each policy its own dispatcher
        for trainer_model_id, entry in _split_by_trainer_model_id(input).items():
            await self._inner_of(trainer_model_id).put(entry)

    async def get(self, *, trainer_model_id: str | None = None, **context) -> list[DataBufferInput]:
        return await self._inner_of(trainer_model_id).get(trainer_model_id=trainer_model_id, **context)

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        return self._inner_of(trainer_model_id).get_metrics(trainer_model_id=trainer_model_id)

    def state_dict(self) -> Any:
        logger.warning(MULTI_POLICY_CHECKPOINT_UNSUPPORTED)
        return []

    def load_state_dict(self, state: Any) -> None:
        logger.warning(MULTI_POLICY_CHECKPOINT_UNSUPPORTED)

    def buffered_group_count(self) -> int:
        return sum(inner.buffered_group_count() for inner in self._inners.values())

    def _inner_of(self, trainer_model_id: str | None) -> DataBuffer:
        assert trainer_model_id in self._inners, (
            f"trainer_model_id {trainer_model_id!r} trains no policy of this run ({sorted(self._inners)}), so "
            f"its groups would queue up in a buffer nobody drains"
        )
        return self._inners[trainer_model_id]


# TODO: a policy absent from a trajectory shortens its group below n_samples_per_prompt, which the drain refuses
def _parse_data_buffer_paths(values: Iterable[str] | None) -> dict[str, str]:
    ans: dict[str, str] = {}
    for value in values or []:
        model_id, separator, path = value.partition("=")
        model_id, path = model_id.strip(), path.strip()
        if not separator or not model_id or not path:
            raise ValueError(f"Invalid {DATA_BUFFER_PATH_PER_MODEL_FLAG} entry {value!r}; expected MODEL_ID=PATH.")
        if model_id in ans:
            raise ValueError(f"Duplicate model id {model_id!r} in {DATA_BUFFER_PATH_PER_MODEL_FLAG}.")
        ans[model_id] = path
    return ans


def _split_by_trainer_model_id(input: DataBufferInput) -> dict[str, DataBufferInput]:
    trainer_model_ids = list(dict.fromkeys(sample.trainer_model_id for sample in iter_samples(input.group)))
    assert None not in trainer_model_ids, (
        f"a multi policy run routes every group by the policy it belongs to, so the generate function must stamp "
        f"every sample with its trainer_model_id, but this group carries {trainer_model_ids}"
    )
    return {
        trainer_model_id: DataBufferInput(
            prompt_group=input.prompt_group, group=_filter_group(input.group, trainer_model_id=trainer_model_id)
        )
        for trainer_model_id in trainer_model_ids
    }


def _filter_group(group: Group, *, trainer_model_id: str) -> Group:
    ans: Group = []
    for item in group:
        if isinstance(item, list):
            if kept := [sample for sample in item if sample.trainer_model_id == trainer_model_id]:
                ans.append(kept)
        else:
            if item.trainer_model_id == trainer_model_id:
                ans.append(item)
    return ans
