import asyncio
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from tests.fast.fixtures.args_fixtures import parser_defaults
from tests.fast.rollout.test_fully_async_rollout import (
    FakeDataSource, _GatedGenerate, _settle, make_args, make_fn, make_group, train_input,
)

from miles.backends.training_utils.model_companion import ModelCompanion, ModelCompanionSampleConsumptionUtils
from miles.backends.training_utils.types import TrainStepOutcome
from miles.ray.rollout.rollout_executor import RolloutExecutor
from miles.rollout.base_types import RolloutFnTrainInput
from miles.rollout.fully_async_data_buffer import DataBufferInput, UnusedReason
from miles.rollout.fully_async_rollout import _RunningTask
from miles.utils.arguments import _resolve_sample_ownership_check
from miles.utils.audit_utils.event_analyzer.analyzer import run_sample_ownership_analysis
from miles.utils.audit_utils.event_analyzer.rules.sample_ownership.models import SampleOwnershipViolation
from miles.utils.audit_utils.event_logger.logger import EventLogger, get_event_logger, set_event_logger
from miles.utils.audit_utils.event_logger.models import TrainGroupStepEndEvent
from miles.utils.audit_utils.process_identity import SimpleProcessIdentity
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.simple_checkpointer import save_simple_checkpoint
from miles.utils.types import Sample, SampleLineage


class TestCheckpointSampleOwnership:
    @pytest.mark.parametrize("lose_prefetched_batch", [False, True], ids=["healthy", "missing-training-step"])
    async def test_ci_checker_detects_a_prefetched_batch_lost_after_restore(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lose_prefetched_batch: bool
    ) -> None:
        """The CI checker rejects a restored batch that the driver never sends to training."""
        event_logger = EventLogger(log_dir=tmp_path / "events", source=SimpleProcessIdentity(component="main"))
        set_event_logger(event_logger)
        args = _checkpoint_args(tmp_path)
        source = FakeDataSource(scripted=[make_group(9)])
        SampleOwnershipRecorder.install(
            args=SimpleNamespace(enable_sample_ownership_checker=True),
            data_source=source,
            current_rollout_id=lambda: 0,
        )
        fn = make_fn(monkeypatch, args, source)
        [group] = source.get_samples(1)
        await fn._output.put(DataBufferInput(prompt_group=group, group=group))
        fn.save(tmp_path)

        restored = make_fn(monkeypatch, args, source)
        restored.load(tmp_path)
        restored._worker = asyncio.create_task(asyncio.Event().wait())
        checker_args = SimpleNamespace(
            **parser_defaults()
            | dict(
                ci_test=True,
                enable_sample_ownership_checker=None,
                sample_ownership_grace_steps=None,
                custom_convert_samples_to_train_data_path=None,
                save_debug_event_data=str(event_logger.log_dir),
                train_backend="megatron",
                megatron_config=None,
                lora_rank=0,
                lora_adapter_path=None,
                multi_lora=False,
                debug_train_only=False,
                debug_rollout_only=False,
                num_critic_only_steps=0,
            )
        )
        _resolve_sample_ownership_check(checker_args)
        assert checker_args.enable_sample_ownership_checker
        trainer = _CheckpointTrainer()
        try:
            output = await restored._drain(RolloutFnTrainInput(rollout_id=7, weight_version=1))
            assert [[sample.index for sample in batch] for batch in output.samples] == [[90, 91]]
            if not lose_prefetched_batch:
                await trainer.train(rollout_id=7, rollout_data_pack=output.samples)
            for rollout_id in (8, 9):
                await trainer.train(rollout_id=rollout_id, rollout_data_pack=source.get_samples(1))

            if lose_prefetched_batch:
                with pytest.raises(SampleOwnershipViolation, match="source sample had no training outcome"):
                    run_sample_ownership_analysis(args=checker_args, event_dir=event_logger.log_dir)
            else:
                run_sample_ownership_analysis(args=checker_args, event_dir=event_logger.log_dir)
                assert trainer.published == [7, 8, 9]
        finally:
            restored._worker.cancel()
            await asyncio.gather(restored._worker, return_exceptions=True)
            set_event_logger(None)


class _CheckpointTrainer:
    def __init__(self) -> None:
        self.model = [torch.nn.Module()]
        self.model[0].add_module(
            "model_companion", ModelCompanion(pipeline_rank=0, chunk_index=0, replica_id=(0, 0, 0))
        )
        self.published = []

    async def train(
        self, rollout_id: int, rollout_data_pack: list[list[Sample]], external_data: Any = None
    ) -> list[Any]:
        ModelCompanionSampleConsumptionUtils.record(
            self.model,
            [
                SampleLineage(source_sample_index=sample.index, output_index=0, output_count=1)
                for group in rollout_data_pack
                for sample in group
            ],
        )
        SampleOwnershipRecorder.publish_model_companion_info(
            self.model,
            rollout_id=rollout_id,
            attempt=0,
            cell_index=0,
        )
        get_event_logger().log(
            TrainGroupStepEndEvent,
            dict(
                rollout_id=rollout_id,
                attempt=0,
                role="actor",
                cell_outcomes={0: [TrainStepOutcome.NORMAL]},
            ),
            print_log=False,
        )
        self.published.append(rollout_id)
        return []


def _checkpoint_args(path: Path, **overrides: object) -> Namespace:
    return make_args(save=str(path), load=str(path), rollout_batch_size=1, **overrides)


async def _generate_and_reward(_state, group: list[Sample], **_kwargs: Any) -> list[Sample]:
    for sample in group:
        sample.status = Sample.Status.COMPLETED
        sample.reward = 1
    return group


async def test_running_generation_is_restored_as_a_clean_retry(monkeypatch, tmp_path: Path) -> None:
    """A half-written generation is replayed from an untouched prompt after restore."""
    fn = make_fn(monkeypatch, _checkpoint_args(tmp_path), FakeDataSource())
    group = make_group(3)
    group[0].response = "partial"
    fn._running_tasks.append(_RunningTask(prompt_group=group, task=asyncio.Future()))

    fn.save(tmp_path)
    restored = make_fn(monkeypatch, _checkpoint_args(tmp_path), FakeDataSource())
    restored.load(tmp_path)

    [pending] = restored._retry_buffer
    assert all(sample.response == "" for sample in pending)


async def test_an_incomplete_batch_stays_in_the_checkpoint(monkeypatch, tmp_path: Path) -> None:
    """A drain waiting for a whole batch restores every buffered group exactly once."""
    args = _checkpoint_args(tmp_path)
    args.rollout_batch_size = 2
    fn = make_fn(monkeypatch, args, FakeDataSource())
    first = make_group(5)
    await fn._output.put(DataBufferInput(prompt_group=first, group=first))
    fn._worker = asyncio.create_task(asyncio.Event().wait())
    draining = asyncio.create_task(fn._drain(RolloutFnTrainInput(rollout_id=3, weight_version=1)))
    try:
        await asyncio.sleep(0.01)
        assert not draining.done()
        fn.save(tmp_path)
    finally:
        draining.cancel()
        fn._worker.cancel()
        await asyncio.gather(draining, fn._worker, return_exceptions=True)

    state = torch.load(tmp_path / "state.pt", weights_only=False)
    assert [sample.index for sample in state.output[0].group] == [50, 51]

    restored = make_fn(monkeypatch, args, FakeDataSource())
    restored.load(tmp_path)
    second = make_group(6)
    await restored._output.put(DataBufferInput(prompt_group=second, group=second))
    restored._worker = asyncio.create_task(asyncio.Event().wait())
    try:
        output = await asyncio.wait_for(
            restored._drain(RolloutFnTrainInput(rollout_id=3, weight_version=1)), timeout=5
        )
    finally:
        restored._worker.cancel()
        await asyncio.gather(restored._worker, return_exceptions=True)

    assert [[sample.index for sample in group] for group in output.samples] == [[50, 51], [60, 61]]
    assert restored._output.state_dict() == []


_DRAIN_WAKEUP_YIELDS = 100


async def test_a_save_taken_as_the_drain_wakes_cannot_lose_the_batch(monkeypatch, tmp_path: Path) -> None:
    """A batch that has left the buffer has already reached the drain, so no save sees it nowhere."""
    args = _checkpoint_args(tmp_path)
    fn = make_fn(monkeypatch, args, FakeDataSource())
    fn._worker = asyncio.create_task(asyncio.Event().wait())
    draining = asyncio.create_task(fn._drain(RolloutFnTrainInput(rollout_id=3, weight_version=1)))
    try:
        await asyncio.sleep(0.01)
        assert not draining.done()
        group = make_group(5)
        await fn._output.put(DataBufferInput(prompt_group=group, group=group))

        for _ in range(_DRAIN_WAKEUP_YIELDS):
            fn.save(tmp_path)
            state = torch.load(tmp_path / "state.pt", weights_only=False)
            assert state.running == []
            assert bool(state.output) != draining.done()
            if draining.done():
                break
            await asyncio.sleep(0)

        assert draining.done()
        output = await draining
    finally:
        draining.cancel()
        fn._worker.cancel()
        await asyncio.gather(draining, fn._worker, return_exceptions=True)

    assert [sample.index for sample in output.samples[0]] == [50, 51]


async def test_aborted_group_in_retry_queue_survives_checkpoint(monkeypatch, tmp_path: Path) -> None:
    """An aborted group saved after recycling resumes exactly once from its prompt."""
    fn = make_fn(monkeypatch, _checkpoint_args(tmp_path, async_unused_samples_handler="retry"), FakeDataSource())
    group = make_group(6)
    for sample in group:
        sample.status = Sample.Status.ABORTED
    await fn._output.put(DataBufferInput(prompt_group=group, group=group))

    fn.save(tmp_path)
    restored = make_fn(monkeypatch, fn.args, FakeDataSource())
    restored.load(tmp_path)

    [pending] = restored._retry_buffer
    assert [sample.index for sample in pending] == [60, 61]
    assert all(sample.response == "" for sample in pending)


async def test_a_group_blocked_in_put_is_restored_as_a_clean_retry(monkeypatch, tmp_path: Path) -> None:
    """A group saved while its put waits for buffer capacity is regenerated from its prompt after restore."""
    args = _checkpoint_args(tmp_path, async_data_buffer_capacity_factor=1)
    fn = make_fn(monkeypatch, args, FakeDataSource(), generate=_generate_and_reward)
    first, second = make_group(1), make_group(2)
    await fn._output.put(DataBufferInput(prompt_group=first, group=first))
    blocked = asyncio.create_task(fn._output.put(DataBufferInput(prompt_group=second, group=second)))
    fn._running_tasks.append(_RunningTask(prompt_group=second, task=blocked))
    await asyncio.sleep(0.01)
    assert not blocked.done()
    fn.save(tmp_path)
    blocked.cancel()
    await asyncio.gather(blocked, return_exceptions=True)

    restored = make_fn(monkeypatch, args, FakeDataSource(), generate=_generate_and_reward)
    restored.load(tmp_path)

    [pending] = restored._retry_buffer
    assert [sample.index for sample in pending] == [20, 21]
    assert all(sample.response == "" for sample in pending)
    assert [entry.group[0].group_index for entry in restored._output.state_dict()] == [1]
    try:
        outputs = [await asyncio.wait_for(restored(train_input(rollout_id=i)), timeout=5) for i in (0, 1)]
    finally:
        await restored.dispose()
    trained = [[sample.index for sample in group] for output in outputs for group in output.samples]
    assert trained == [[10, 11], [20, 21]]
    assert not restored._retry_buffer


async def test_retry_keeps_submission_order_after_restore(monkeypatch, tmp_path: Path) -> None:
    args = _checkpoint_args(tmp_path, async_data_buffer_selection="submit_fifo")
    source = FakeDataSource(scripted=[make_group(i) for i in (7, 4, 2)])
    fn = make_fn(monkeypatch, args, source)
    first = await fn._submit_one_group()
    second = await fn._submit_one_group()
    await fn._output.put(second)
    fn._running_tasks.clear()
    fn._recycle(first.prompt_group, UnusedReason.ABORTED)
    fn.save(tmp_path)

    restored = make_fn(monkeypatch, args, source, generate=_generate_and_reward)
    restored.load(tmp_path)
    await restored._output.put(await restored._submit_one_group())
    await restored._output.put(await restored._submit_one_group())
    entries = await asyncio.wait_for(restored._output.get(num_groups=3), timeout=2)
    assert [entry.prompt_group[0].group_index for entry in entries] == [7, 4, 2]
    assert [[p.submit_seq for p in entry.prompt_group] for entry in entries] == [[0, 0], [1, 1], [2, 2]]


async def test_restore_checkpoint_without_next_submit_seq(monkeypatch, tmp_path: Path) -> None:
    buffered = make_group(7)
    legacy = SimpleNamespace(retry_buffer=[], running=[], output=[DataBufferInput(buffered, buffered)])
    save_simple_checkpoint(directory=tmp_path, data=legacy)

    args = _checkpoint_args(tmp_path, async_data_buffer_selection="submit_fifo",
                            async_initial_active_groups=2, async_max_active_groups=4)
    restored = make_fn(monkeypatch, args, FakeDataSource(scripted=[make_group(4)]))
    restored.load(tmp_path)
    assert restored._effective_active_groups == 2 and restored._active_group_count() == 1
    await restored._output.put(await restored._submit_one_group())
    entries = await asyncio.wait_for(restored._output.get(num_groups=2), timeout=2)
    assert [entry.prompt_group[0].group_index for entry in entries] == [7, 4]
    assert [[p.submit_seq for p in entry.prompt_group] for entry in entries] == [[-1, -1], [0, 0]]


@pytest.mark.parametrize("initial,maximum", [(1, None), (None, 1), (1, 3), (4, 3)])
def test_active_group_limits_must_admit_one_batch(monkeypatch, initial, maximum):
    args = make_args(rollout_batch_size=2, async_initial_active_groups=initial, async_max_active_groups=maximum)
    with pytest.raises(ValueError, match="--async-.*active-groups"):
        make_fn(monkeypatch, args, FakeDataSource())


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("granularity", ["group", "sample"])
async def test_release_wakes_slot_limited_producer(monkeypatch, pending, granularity):
    source, generate = FakeDataSource(), _GatedGenerate()
    args = make_args(rollout_batch_size=1, async_max_active_groups=2, async_max_concurrent_samples=8,
                     rollout_submission_granularity=granularity)
    fn = make_fn(monkeypatch, args, source, generate=generate)
    step = asyncio.create_task(fn(train_input(rollout_id=0)))
    try:
        await _settle()
        assert len(generate.gates) == 2
        generate.release(0)
        if not pending:
            generate.release(1)
        output = await asyncio.wait_for(step, timeout=2)
        await _settle()
        assert output.metrics["rollout/fully_async/in_training_groups"] == 1
        assert fn._effective_active_groups == fn._active_group_count() == 2
        assert len(fn._running_tasks) == int(pending)
        assert fn._output.buffered_group_count() == int(not pending)
        assert source.num_get_calls == 2
        fn.release_trained_groups()
        await _settle()
        assert len(generate.gates) == 3
        assert fn._active_group_count() == 2
        assert fn.in_training_groups == 0
    finally:
        generate.release_all()
        await fn.dispose()


async def test_active_limit_grows_only_on_drained_batches(monkeypatch):
    source = FakeDataSource()
    args = make_args(rollout_batch_size=2, async_initial_active_groups=2, async_max_active_groups=5,
                     async_max_concurrent_samples=20, rollout_submission_granularity="group")
    fn = make_fn(monkeypatch, args, source)
    fn._worker = asyncio.create_task(fn._worker_loop())
    try:
        await _settle()
        assert source.num_get_calls == fn._active_group_count() == fn._effective_active_groups == 2
        for step, expected in enumerate([4, 5, 5]):
            before_drain = fn._active_group_count()
            output = await asyncio.wait_for(fn(train_input(rollout_id=step)), timeout=2)
            assert output.metrics["rollout/fully_async/effective_active_groups"] == expected
            assert output.metrics["rollout/fully_async/max_active_groups"] == 5
            assert output.metrics["rollout/fully_async/in_flight_groups"] == 0
            assert output.metrics["rollout/fully_async/in_training_groups"] == 2
            assert output.metrics["rollout/fully_async/active_groups"] == before_drain
            await _settle()
            assert fn._active_group_count() == expected
            assert fn._output.buffered_group_count() == expected - 2
            fn.release_trained_groups()
            await _settle()
    finally:
        await fn.dispose()


@pytest.mark.parametrize("handler", ["retry", "drop"])
async def test_stale_drop_unblocks_a_waiting_drain_at_initial_cap(monkeypatch, handler):
    args = make_args(rollout_batch_size=1, async_initial_active_groups=1, async_max_active_groups=4,
                     max_weight_staleness=0, async_unused_samples_handler=handler)
    source, generate = FakeDataSource(), _GatedGenerate()
    fn = make_fn(monkeypatch, args, source, generate=generate)
    stale = make_group(1, weight_versions=["0"])
    await fn._output.put(DataBufferInput(stale, stale))
    fn._worker = asyncio.create_task(fn._worker_loop())
    try:
        await _settle()
        assert source.num_get_calls == 0 and not fn._running_tasks
        step = asyncio.create_task(fn(train_input(rollout_id=0, weight_version=1)))
        await _settle()
        assert not step.done()
        assert len(generate.gates) == fn._effective_active_groups == fn._active_group_count() == 1
        assert source.num_get_calls == int(handler == "drop")
        for sample in fn._running_tasks[0].prompt_group:
            sample.reward = 1
        generate.release(0)
        await asyncio.wait_for(step, timeout=2)
        assert fn._effective_active_groups == 2
    finally:
        generate.release_all()
        await fn.dispose()


async def test_rejected_finished_group_is_replaced_without_growing_the_limit(monkeypatch):
    args = make_args(rollout_batch_size=1, async_initial_active_groups=1, async_max_active_groups=3)
    source = FakeDataSource(scripted=[make_group(1, reward=None), make_group(2)])
    generate = _GatedGenerate()
    fn = make_fn(monkeypatch, args, source, generate=generate)
    fn._worker = asyncio.create_task(fn._worker_loop())
    try:
        await _settle()
        generate.release(0)
        await _settle()
        assert source.num_get_calls == 2 and len(generate.gates) == 2
        assert fn._effective_active_groups == fn._active_group_count() == 1
        assert fn._output.buffered_group_count() == fn.in_training_groups == 0
        generate.release(1)
        batch = await asyncio.wait_for(fn(train_input(rollout_id=0)), timeout=2)
        assert batch.samples[0][0].group_index == 2
        assert fn._effective_active_groups == 2
    finally:
        generate.release_all()
        await fn.dispose()


@pytest.mark.parametrize("saved,expected", [(None, 2), (1, 2), (3, 3), (8, 4)])
async def test_checkpoint_restores_ramp_and_only_live_slots(monkeypatch, tmp_path, saved, expected):
    source, generate = FakeDataSource(), _GatedGenerate()
    args = _checkpoint_args(tmp_path, async_initial_active_groups=2, async_max_active_groups=4)
    fn = make_fn(monkeypatch, args, source)
    fn._effective_active_groups = saved
    fn._in_training_groups = 1
    fn._retry_buffer.append(make_group(1))
    fn._running_tasks.append(_RunningTask(make_group(2), asyncio.Future()))
    buffered = make_group(3)
    await fn._output.put(DataBufferInput(buffered, buffered))
    fn.save(tmp_path)
    assert fn.snapshot_for_background_save().effective_active_groups == saved

    restored = make_fn(monkeypatch, args, source, generate=generate)
    restored.load(tmp_path)
    assert restored._effective_active_groups == expected
    assert restored.in_training_groups == 0
    restored.release_trained_groups()  # A replayed snapshot bypassed the live drain.
    assert restored.in_training_groups == 0
    assert restored._active_group_count() == 3
    assert [g[0].group_index for g in restored._retry_buffer] == [1, 2]
    restored._worker = asyncio.create_task(restored._worker_loop())
    try:
        await _settle()
        assert [r.prompt_group[0].group_index for r in restored._running_tasks] == [1]
        assert len(restored._retry_buffer) == 1
        assert restored._active_group_count() == 3 and source.num_get_calls == 0
    finally:
        generate.release_all()
        await restored.dispose()


async def test_executor_releases_actual_group_count_for_partial_batch(monkeypatch):
    args = make_args(rollout_batch_size=1, async_initial_active_groups=2, async_max_active_groups=4)
    fn = make_fn(monkeypatch, args, FakeDataSource())
    for gid in (1, 2):
        group = make_group(gid)[:1]
        await fn._output.put(DataBufferInput(group, group, partial=True))
    fn._worker = asyncio.create_task(asyncio.Event().wait())
    executor = RolloutExecutor.__new__(RolloutExecutor)
    executor.generate_rollout = fn
    try:
        await asyncio.wait_for(fn(train_input(rollout_id=0)), timeout=2)
        assert fn.in_training_groups == 2 and fn._effective_active_groups == 4
        fn.release_trained_groups(0)
        assert fn.in_training_groups == 2
        await executor.release_trained_groups()
        assert fn._active_group_count() == 0
        await executor.release_trained_groups()  # A prefetched snapshot on resume has no live charge.
        assert fn.in_training_groups == 0
    finally:
        await fn.dispose()
