"""Fully asynchronous rollout generation.

A persistent background worker submits prompt groups within the generation budget
and optional full-pipeline active-group limit. Each training step drains completed
groups from the data buffer (see ``fully_async_data_buffer.py``). Rollout production and training
consumption run in parallel, so per-iteration wall time moves from
``rollout_time + train_time`` toward ``max(rollout_time, train_time)``.

Selected by ``train_async.py --fully-async``, which requires the class-based
rollout API (the default; incompatible with ``MILES_USE_LEGACY_ROLLOUT_V1=1``).

Evaluation targets whatever ``GenerateState`` ``RolloutManager`` passes via
``RolloutFnEvalInput.generate_state`` (see ``miles/rollout/checkpoint_eval.py``
for how the dedicated-fleet state is built). When unset, eval shares the
rollout engines, pausing producer submissions for the duration of the
(blocking) eval.
"""

import asyncio
import copy
import logging
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from miles.backends.megatron_utils.megatron_config import resolve_megatron_config
from miles.rollout.base_types import (
    BaseRolloutFn,
    RolloutFnConstructorInput,
    RolloutFnEvalInput,
    RolloutFnEvalOutput,
    RolloutFnInput,
    RolloutFnOutput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
    compute_kv_cache_namespace,
    stamp_train_kv_cache_namespaces,
)
from miles.rollout.fully_async_data_buffer import (
    DataBuffer,
    DataBufferConstructorInput,
    DataBufferInput,
    DefaultDataBuffer,
    DefaultMultiDataBuffer,
    Group,
    UnusedReason,
    add_data_buffer_arguments,
    first_sample,
)
from miles.rollout.generate_utils.sample_utils import reward_log_summary, sample_text_preview
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState, generate_and_rm_group
from miles.rollout.inference_rollout.inference_rollout_eval import run_eval_datasets
from miles.rollout.submission_scheduler import make_submission_scheduler
from miles.utils.arguments import resolve_async_initial_active_groups
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.function_registry import load_function
from miles.utils.simple_checkpointer import load_simple_checkpoint, save_simple_checkpoint
from miles.utils.types import Sample

logger = logging.getLogger(__name__)


class FullyAsyncRolloutFn(BaseRolloutFn):
    """Continuous rollout generation decoupled from training steps.

    The worker runs as a long-lived task on the shared rollout event loop, created
    lazily on the first train call. Which finished groups reach training is the
    data buffer's call (see ``fully_async_data_buffer.py``); this class assembles
    what it hands back into a batch.
    """

    add_arguments = staticmethod(add_data_buffer_arguments)

    def __init__(self, input: RolloutFnConstructorInput):
        super().__init__(input)
        self.args = input.args
        assert self.args.buffer_filter_path is None, "fully-async rollout does not support buffer_filter_path"
        self.data_source = input.data_source
        self.state = GenerateState(input.args)
        # default to sample level backfill for fully async rollout
        self._scheduler = make_submission_scheduler(input.args, default="sample")
        assert input.args.async_unused_samples_handler in ("retry", "drop")
        # applied to every group we do not train on; "drop" discards instead of recycling
        self._handle_unused = (
            self._recycle if input.args.async_unused_samples_handler == "retry" else self._drop_unused
        )
        self._sample_filter = load_function(input.args.rollout_sample_filter_path)
        self._worker: asyncio.Task | None = None
        self._worker_error_cancel_targets: set[asyncio.Task] = set()
        self._eval_prompt_dataset_cache: dict = {}
        self._curr_kv_cache_namespace: str | None = None
        self._producer_resumed = asyncio.Event()
        self._producer_resumed.set()
        self._slot_freed = asyncio.Event()
        self._max_active_groups = getattr(self.args, "async_max_active_groups", None)
        self._initial_active_groups = resolve_async_initial_active_groups(self.args)
        self._effective_active_groups = self._initial_active_groups
        self._in_training_groups = 0
        default_buffer_cls = (
            DefaultMultiDataBuffer if resolve_megatron_config(self.args).is_multi_policy else DefaultDataBuffer
        )
        buffer_cls = load_function(self.args.custom_async_data_buffer_path) or default_buffer_cls
        self._output: DataBuffer = buffer_cls(
            DataBufferConstructorInput(
                args=self.args, unused_handler_fn=self._handle_unused, on_buffer_change=self._slot_freed.set
            )
        )
        self._next_submit_seq = 0
        self._retry_buffer: deque[list[Sample]] = deque()
        self._running_tasks: list[_RunningTask] = []

    async def __call__(self, input: RolloutFnInput) -> RolloutFnOutput:
        if input.evaluation:
            return await self._call_eval(input)
        self._curr_kv_cache_namespace = compute_kv_cache_namespace(self.args, input)
        if self._worker is None:
            assert (
                input.weight_version is not None or self.args.debug_rollout_only or self.args.debug_skip_weight_update
            ), (
                "the orchestration publishes the restored weight version before the producer starts, or every "
                "group a checkpoint restored is filtered out as stale"
            )
            self._worker = asyncio.create_task(self._worker_loop())
            self._worker.add_done_callback(self._on_worker_error)
            logger.info("Started fully-async rollout worker")
        return await self._drain(input)

    async def dispose(self) -> None:
        if (worker := self._worker) is None:
            return
        await _end_worker(worker)
        if getattr(self.args, "terminal_archive_trials", False):
            # Stop oversampled trial owners before flushing the final archive tail.
            tasks = [entry.task for entry in self._running_tasks]
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if (pool := getattr(self.state, "terminal_train_workers", None)) is not None:
                await pool.flush_archives()

    async def _call_eval(self, input: RolloutFnEvalInput) -> RolloutFnOutput:
        if input.generate_state is not None:
            results = await run_eval_datasets(
                input.generate_state,
                self._eval_prompt_dataset_cache,
                kv_cache_namespace=compute_kv_cache_namespace(self.args, input),
            )
            return RolloutFnEvalOutput(data=results)

        logger.info("Pausing fully-async producer submissions for shared-engine eval")
        self._producer_resumed.clear()
        try:
            results = await run_eval_datasets(
                self.state,
                self._eval_prompt_dataset_cache,
                kv_cache_namespace=compute_kv_cache_namespace(self.args, input),
            )
        finally:
            self._producer_resumed.set()
            logger.info("Resumed fully-async producer submissions after eval")
        return RolloutFnEvalOutput(data=results)

    # -------------------------- producer --------------------------

    def _max_in_flight_groups(self) -> int:
        if (x := self.args.async_max_concurrent_samples) is not None:
            # Whole groups are submitted, so the sample budget floors to a group count.
            return max(1, x // self.args.n_samples_per_prompt)
        return self.args.rollout_batch_size

    def _active_group_count(self) -> int:
        return (
            len(self._retry_buffer) + len(self._running_tasks)
            + self._output.buffered_group_count() + self._in_training_groups
        )

    def _needs_active_slot(self) -> bool:
        return (
            self._effective_active_groups is not None
            and not self._retry_buffer
            and self._active_group_count() >= self._effective_active_groups
        )

    def _submit_one_group(self) -> asyncio.Task:
        samples = [self._retry_buffer.popleft()] if self._retry_buffer else self.data_source.get_samples(1)
        stamp_train_kv_cache_namespaces(samples, namespace=self._curr_kv_cache_namespace)
        self._scheduler.on_submit(samples)
        [prompt_group] = samples
        if getattr(prompt_group[0], "submit_seq", -1) < 0:
            for sample in prompt_group:
                sample.submit_seq = self._next_submit_seq
            self._next_submit_seq += 1
        task = asyncio.create_task(self._generate_group(prompt_group))
        self._running_tasks.append(_RunningTask(prompt_group=prompt_group, task=task))
        return task

    async def _generate_group(self, prompt_group: list[Sample]) -> DataBufferInput:
        result = await generate_and_rm_group(
            self.state,
            prompt_group,
            sampling_params=self.state.sampling_params.copy(),
            evaluation=False,
            sample_done_callback=self._scheduler.sample_done_callback,
        )
        return DataBufferInput(
            prompt_group=prompt_group, group=result, partial=len(prompt_group) < self.args.n_samples_per_prompt
        )

    async def _worker_loop(self) -> None:
        active: set[asyncio.Task] = set()
        while True:
            await self._producer_resumed.wait()
            self._slot_freed.clear()
            while self._scheduler.has_capacity(pending_groups=len(active), group_budget=self._max_in_flight_groups()):
                if self._needs_active_slot():
                    break
                active.add(self._submit_one_group())
            if not active:
                await self._slot_freed.wait()
                continue
            if self._needs_active_slot():
                # The trainer or a stale drop may free a slot before any generation finishes.
                waiter = asyncio.create_task(self._slot_freed.wait())
                try:
                    done, active = await self._scheduler.wait_for_progress(active | {waiter})
                finally:
                    waiter.cancel()
                done.discard(waiter)
                active.discard(waiter)
            else:
                done, active = await self._scheduler.wait_for_progress(active)
            for task in done:
                prompt_group = next(x.prompt_group for x in self._running_tasks if x.task is task)
                entry = self._collect_group_result(task, prompt_group)
                await self._output.put(entry)
                self._running_tasks = [x for x in self._running_tasks if x.task is not task]

    def _collect_group_result(self, task: asyncio.Task, prompt_group: list[Sample]) -> DataBufferInput:
        if not task.cancelled():
            return task.result()

        logger.warning(
            "Rollout group was cancelled; marking samples aborted: indices=%s",
            [sample.index for sample in prompt_group],
        )
        return DataBufferInput(
            prompt_group=prompt_group,
            group=[replace(sample, status=Sample.Status.ABORTED) for sample in prompt_group],
        )

    # -------------------------- consumer --------------------------

    def _on_worker_error(self, worker: asyncio.Task) -> None:
        # The worker loop never returns normally, so any completion fails the waiting step.
        logger.error("fully-async rollout worker ended", exc_info=None if worker.cancelled() else worker.exception())
        for target in list(self._worker_error_cancel_targets):
            target.cancel()

    def _raise_worker_error(self) -> None:
        if not self._worker.done():
            return
        if not self._worker.cancelled() and (error := self._worker.exception()) is not None:
            raise error
        raise AssertionError("the fully-async rollout worker has ended")

    async def _drain(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        args = self.args
        assert args.rollout_global_dataset

        self._raise_worker_error()
        current_task = asyncio.current_task()
        self._worker_error_cancel_targets.add(current_task)
        try:
            entries = await self._output.get(
                current_version=input.weight_version,
                num_groups=args.rollout_batch_size,
                trainer_model_id=input.trainer_model_id,
            )
        except asyncio.CancelledError:
            # Preserve the original producer failure instead of presenting its
            # notification to the consumer as an unrelated cancellation.
            if self._worker.done() and not self._worker.cancelled() and self._worker.exception() is not None:
                raise self._worker.exception() from None
            raise
        finally:
            self._worker_error_cancel_targets.discard(current_task)

        data: list[Group] = []
        do_print = True

        for entry in entries:
            assert entry.partial or len(entry.group) == args.n_samples_per_prompt
            if do_print:
                sample = first_sample(entry.group)
                logger.info(
                    "First rollout sample: text_preview=%s, label=%s, reward_summary=%s",
                    sample_text_preview(sample),
                    str(sample.label)[:100],
                    reward_log_summary(sample.reward),
                )
                do_print = False

            data.append(entry.group)

        sample = first_sample(data[-1])
        logger.info(
            "Finish rollout: text_preview=%s, label=%s, reward_summary=%s",
            sample_text_preview(sample),
            str(sample.label)[:100],
            reward_log_summary(sample.reward),
        )

        data.sort(key=lambda group: first_sample(group).index)

        before_filter = SampleOwnershipRecorder.flatten_samples(data)
        if self._sample_filter is not None:
            self._sample_filter(args, data)
        SampleOwnershipRecorder.log_dropped_groups(
            args=args, before=before_filter, after=data, reason="rollout_sample_filter"
        )

        metrics = self._output.get_metrics(input.trainer_model_id)
        if self._max_active_groups is not None:
            self._in_training_groups += len(entries)
            if self._effective_active_groups < self._max_active_groups:
                self._effective_active_groups = min(
                    self._max_active_groups, self._effective_active_groups + len(entries)
                )
                self._slot_freed.set()
            metrics.update({
                "rollout/fully_async/active_groups": self._active_group_count(),
                "rollout/fully_async/in_flight_groups": len(self._running_tasks),
                "rollout/fully_async/in_training_groups": self._in_training_groups,
                "rollout/fully_async/effective_active_groups": self._effective_active_groups,
                "rollout/fully_async/max_active_groups": self._max_active_groups,
            })
        return RolloutFnTrainOutput(samples=data, metrics=metrics)

    @property
    def in_training_groups(self) -> int:
        return self._in_training_groups

    def release_trained_groups(self, count: int | None = None) -> None:
        if count is not None and count < 0:
            raise ValueError("A trained group count must be non-negative")
        released = self.args.rollout_batch_size if count is None else count
        self._in_training_groups = max(0, self._in_training_groups - released)
        self._slot_freed.set()

    def _recycle(self, prompt_group: list[Sample], reason: UnusedReason) -> None:
        for sample in prompt_group:
            sample.reset_for_retry()
        self._retry_buffer.append(prompt_group)

    def _drop_unused(self, prompt_group: list[Sample], reason: UnusedReason) -> None:
        SampleOwnershipRecorder.log_dropped_samples(args=self.args, samples=prompt_group, reason=reason.value)

    def requeue_oversized_replay(self, samples: list[Sample]) -> bool:
        return isinstance(self._output, DefaultDataBuffer) and self._output.requeue_oversized_replay(samples)

    def save(self, directory: Path) -> None:
        save_simple_checkpoint(directory=directory, data=self._checkpoint_state())

    def snapshot_for_background_save(self):
        return self._checkpoint_state(background=True)

    def _checkpoint_state(self, *, background=False):
        return _FullyAsyncRolloutState(
            retry_buffer=copy.deepcopy(list(self._retry_buffer)) if background else list(self._retry_buffer),
            next_submit_seq=self._next_submit_seq,
            running=[_copy_and_reset_for_retry(x.prompt_group) for x in self._running_tasks],
            output=self._output.snapshot_for_background_save() if background else self._output.state_dict(),
            effective_active_groups=self._effective_active_groups,
        )

    def load(self, directory: Path) -> None:
        assert self._worker is None, "restore the fully async rollout state before producer startup"
        state: _FullyAsyncRolloutState = load_simple_checkpoint(directory=directory)
        assert not self._retry_buffer, "restore the fully async rollout state before any group was recycled"
        self._retry_buffer = deque([*state.retry_buffer, *state.running])
        self._next_submit_seq = getattr(state, "next_submit_seq", 0)
        effective = getattr(state, "effective_active_groups", None)
        self._effective_active_groups = self._initial_active_groups
        if self._max_active_groups is not None and effective is not None:
            self._effective_active_groups = max(self._initial_active_groups, min(self._max_active_groups, effective))
        self._in_training_groups = 0
        self._output.load_state_dict(state.output)


@dataclass(frozen=True)
class _RunningTask:
    prompt_group: list[Sample]
    task: asyncio.Task


@dataclass(frozen=True)
class _FullyAsyncRolloutState:
    retry_buffer: list[list[Sample]]
    running: list[list[Sample]]
    output: Any
    next_submit_seq: int = 0
    effective_active_groups: int | None = None


def _copy_and_reset_for_retry(prompt_group: list[Sample]) -> list[Sample]:
    copied = [copy.copy(sample) for sample in prompt_group]
    for sample in copied:
        sample.reset_for_retry()
    return copy.deepcopy(copied)


async def _end_worker(worker: asyncio.Task) -> None:
    worker.cancel()
    await asyncio.wait({worker})
