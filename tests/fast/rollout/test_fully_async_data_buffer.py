import logging
from argparse import Namespace
from types import SimpleNamespace

import pytest

from miles.rollout import fully_async_data_buffer
from miles.rollout.fully_async_data_buffer import (
    DataBuffer,
    DataBufferConstructorInput,
    DataBufferInput,
    DefaultMultiDataBuffer,
)


class _RecordingBuffer(DataBuffer):
    """A custom DataBuffer of the kind --custom-async-data-buffer-path-per-model names."""

    def __init__(self, input: DataBufferConstructorInput) -> None:
        self.input = input
        self.metrics_asked_about: list[str | None] = []

    async def put(self, input: DataBufferInput) -> None:
        raise NotImplementedError

    async def get(self, **context) -> DataBufferInput:
        raise NotImplementedError

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        self.metrics_asked_about.append(trainer_model_id)
        return {"asked": float(len(self.metrics_asked_about))}


def _multi_buffer(monkeypatch: pytest.MonkeyPatch, *, model_ids: list[str]) -> DefaultMultiDataBuffer:
    monkeypatch.setattr(
        fully_async_data_buffer, "resolve_megatron_config", lambda args: SimpleNamespace(model_ids=model_ids)
    )
    monkeypatch.setattr(fully_async_data_buffer, "load_function", lambda path: _RecordingBuffer)
    args = Namespace(custom_async_data_buffer_path_per_model=[f"{one}=recording.Buffer" for one in model_ids])
    return DefaultMultiDataBuffer(
        DataBufferConstructorInput(args=args, unused_handler_fn=lambda samples, reason: None)
    )


def _composed(multi: DefaultMultiDataBuffer, model_id: str) -> _RecordingBuffer:
    return multi._inners[model_id]


class TestTheMetricsOfOnePolicy:
    def test_the_policy_the_drain_asked_about_reaches_the_buffer_it_composes(self, monkeypatch):
        """A buffer that selects by policy saw None and could attribute its metrics to the wrong one."""
        multi = _multi_buffer(monkeypatch, model_ids=["solver", "verifier"])

        multi.get_metrics("solver")

        assert _composed(multi, "solver").metrics_asked_about == ["solver"]

    def test_a_policy_is_never_asked_about_another_one(self, monkeypatch):
        """Each policy keeps its own window counters, and a drain resets the ones it reads."""
        multi = _multi_buffer(monkeypatch, model_ids=["solver", "verifier"])

        multi.get_metrics("solver")
        multi.get_metrics("verifier")

        assert _composed(multi, "solver").metrics_asked_about == ["solver"]
        assert _composed(multi, "verifier").metrics_asked_about == ["verifier"]

    def test_the_metrics_returned_are_the_ones_that_policy_buffer_reported(self, monkeypatch):
        """Forwarding the policy may not cost the caller the numbers it came for."""
        multi = _multi_buffer(monkeypatch, model_ids=["solver", "verifier"])

        assert multi.get_metrics("solver") == {"asked": 1.0}
        assert multi.get_metrics("solver") == {"asked": 2.0}

    def test_a_policy_this_run_does_not_train_is_refused(self, monkeypatch):
        """The composed buffers are one per policy of the run, so any other name selects nothing."""
        multi = _multi_buffer(monkeypatch, model_ids=["solver"])

        with pytest.raises(AssertionError, match="trains no policy of this run"):
            multi.get_metrics("stranger")


from tests.fast.fixtures.megatron_config_fixtures import encode_megatron_config

from miles.utils.types import Sample


def _make_args() -> Namespace:
    return Namespace(
        async_data_buffer_capacity_factor=1.0,
        custom_async_data_buffer_path_per_model=None,
        dynamic_sampling_filter_path=None,
        max_weight_staleness=None,
        megatron_config=encode_megatron_config("solver", "verifier"),
        reward_key=None,
        rollout_batch_size=1,
        n_samples_per_prompt=2,
    )


def _make_sample(*, index: int, reward: float, trainer_model_id: str) -> Sample:
    sample = Sample(
        index=index,
        prompt="prompt",
        response="response",
        reward=reward,
        status=Sample.Status.COMPLETED,
    )
    sample.trainer_model_id = trainer_model_id
    return sample


def _ignore_group(group: list[Sample], reason: fully_async_data_buffer.UnusedReason) -> None:
    pass


class TestPerPolicyMetrics:
    async def test_collecting_one_policy_metrics_does_not_reset_another_policy_window(self) -> None:
        """Collecting one policy preserves another policy's resettable raw-reward window."""
        buffer = DefaultMultiDataBuffer(DataBufferConstructorInput(args=_make_args(), unused_handler_fn=_ignore_group))
        group = [
            _make_sample(index=1, reward=1.0, trainer_model_id="solver"),
            _make_sample(index=2, reward=3.0, trainer_model_id="verifier"),
        ]

        await buffer.put(DataBufferInput(prompt_group=group, group=group))

        assert buffer.buffered_group_count() == 2
        assert buffer.get_metrics("solver")["rollout/raw_reward_unfiltered"] == 1.0
        assert buffer.get_metrics("verifier")["rollout/raw_reward_unfiltered"] == 3.0
        assert "rollout/raw_reward_unfiltered" not in buffer.get_metrics("verifier")
        await buffer.get(trainer_model_id="solver", num_groups=1)
        assert buffer.buffered_group_count() == 1


# ================================ test setup ================================

import asyncio
from dataclasses import dataclass

from miles.rollout.filter_hub.base_types import DynamicFilterOutput
from miles.rollout.fully_async_data_buffer import DefaultDataBuffer, Group, UnusedReason
from miles.utils.types import WeightVersionSpan, WeightVersionsPerCall

GROUP_SIZE = 2


def _make_single_policy_args(**overrides) -> Namespace:
    defaults = dict(
        async_data_buffer_capacity_factor=1000.0,
        dynamic_sampling_filter_path=None,
        enable_sample_ownership_checker=False,
        max_weight_staleness=None,
        reward_key=None,
        rollout_batch_size=1,
        n_samples_per_prompt=GROUP_SIZE,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def _make_finished_group(
    group_index: int,
    *,
    status: Sample.Status = Sample.Status.COMPLETED,
    weight_version: int | None = None,
    reward: float = 1.0,
) -> list[Sample]:
    spans = (
        [WeightVersionSpan(version=str(weight_version), abs_start=0, abs_end=1)] if weight_version is not None else []
    )
    return [
        Sample(
            group_index=group_index,
            index=group_index * 10 + i,
            prompt=f"prompt {group_index}",
            response="ok",
            response_length=1,
            reward=reward,
            status=status,
            weight_versions=[WeightVersionsPerCall(spans=list(spans))] if spans else [],
        )
        for i in range(GROUP_SIZE)
    ]


@dataclass
class _BufferUnderTest:
    buffer: DefaultDataBuffer
    unused: list[tuple[list[Sample], UnusedReason]]


def _make_buffer(**overrides) -> _BufferUnderTest:
    unused: list[tuple[list[Sample], UnusedReason]] = []
    buffer = DefaultDataBuffer(
        DataBufferConstructorInput(
            args=_make_single_policy_args(**overrides),
            unused_handler_fn=lambda prompt_group, reason: unused.append((prompt_group, reason)),
        )
    )
    return _BufferUnderTest(buffer=buffer, unused=unused)


async def _put(buffer: DataBuffer, group: Group) -> None:
    await buffer.put(DataBufferInput(prompt_group=group, group=group))


async def _get_one(buffer: DataBuffer, **context) -> DataBufferInput:
    [entry] = await buffer.get(num_groups=1, **context)
    return entry


async def _settle(times: int = 20) -> None:
    for _ in range(times):
        await asyncio.sleep(0)


def _reject_group_1(args, group, **kwargs) -> DynamicFilterOutput:
    keep = group[0].group_index != 1
    return DynamicFilterOutput(keep=keep, reason=None if keep else "rejected")


# =============================== staleness ================================


class TestStalenessFiltering:
    async def test_a_group_exactly_at_the_staleness_limit_is_kept(self) -> None:
        """--max-weight-staleness names the oldest version still worth training on, inclusive."""
        under_test = _make_buffer(max_weight_staleness=2)
        group = _make_finished_group(1, weight_version=8)
        await _put(under_test.buffer, group)

        assert (await _get_one(under_test.buffer, current_version=10)).group is group
        assert under_test.unused == []

    async def test_a_group_one_version_past_the_limit_is_refused(self) -> None:
        """One version beyond the limit is the first group the consumer may not see."""
        under_test = _make_buffer(max_weight_staleness=2)
        stale = _make_finished_group(1, weight_version=7)
        fresh = _make_finished_group(2, weight_version=10)
        await _put(under_test.buffer, stale)
        await _put(under_test.buffer, fresh)

        assert (await _get_one(under_test.buffer, current_version=10)).group is fresh
        assert under_test.unused == [(stale, UnusedReason.STALE)]
        assert under_test.buffer.get_metrics()["rollout/fully_async/stale_groups_filtered"] == 1

    async def test_partial_train_step_waits_for_fresh_groups_after_a_stale_drop(self) -> None:
        under_test = _make_buffer(
            allow_partial_train_step=True,
            critic_context_mode="full_detach",
            max_tokens_per_gpu=None,
            actor_num_nodes=1,
            actor_num_gpus_per_node=1,
            tensor_model_parallel_size=1,
            max_weight_staleness=0,
            rollout_batch_size=2,
        )
        stale = _make_finished_group(1, weight_version=9)
        fresh = _make_finished_group(2, weight_version=10)
        await _put(under_test.buffer, stale)
        await _put(under_test.buffer, fresh)

        waiting = asyncio.create_task(under_test.buffer.get(num_groups=2, current_version=10))
        await _settle()
        assert under_test.unused == [(stale, UnusedReason.STALE)]
        assert not waiting.done()
        assert [entry.group for entry in under_test.buffer.state_dict()] == [fresh]

        replacement = _make_finished_group(3, weight_version=10)
        await _put(under_test.buffer, replacement)
        entries = await asyncio.wait_for(waiting, timeout=1)
        assert [entry.group for entry in entries] == [fresh, replacement]

    async def test_a_group_dropped_for_staleness_is_left_out_of_the_consumed_staleness_metrics(self) -> None:
        """A recycled group was never consumed, so counting it skews the staleness the trainer trained on."""
        under_test = _make_buffer(max_weight_staleness=2)
        await _put(under_test.buffer, _make_finished_group(1, weight_version=1))
        await _put(under_test.buffer, _make_finished_group(2, weight_version=8))

        assert (await _get_one(under_test.buffer, current_version=10)).group[0].group_index == 2

        metrics = under_test.buffer.get_metrics()
        assert metrics["rollout/fully_async/avg_staleness"] == 2
        assert metrics["rollout/fully_async/max_staleness"] == 2

    async def test_an_unset_max_staleness_keeps_every_group_however_old(self) -> None:
        """The filter is opt-in, and a run without it still wants the staleness it is training on."""
        under_test = _make_buffer(max_weight_staleness=None)
        group = _make_finished_group(1, weight_version=1)
        await _put(under_test.buffer, group)

        assert (await _get_one(under_test.buffer, current_version=1000)).group is group
        assert under_test.buffer.get_metrics()["rollout/fully_async/avg_staleness"] == 999

    async def test_a_group_with_no_weight_version_is_never_counted_as_stale(self) -> None:
        """A group whose generation reported no version has unknown staleness, not zero."""
        under_test = _make_buffer(max_weight_staleness=0)
        group = _make_finished_group(1)
        await _put(under_test.buffer, group)

        assert (await _get_one(under_test.buffer, current_version=5)).group is group
        assert "rollout/fully_async/avg_staleness" not in under_test.buffer.get_metrics()

    async def test_a_stale_group_is_recycled_without_waiting_for_the_consumer_to_reach_it(self) -> None:
        """A buffer filled with stale groups would block the producer while the consumer starves."""
        under_test = _make_buffer(max_weight_staleness=2)
        fresh, stale, later = (
            _make_finished_group(1, weight_version=10),
            _make_finished_group(2, weight_version=1),
            _make_finished_group(3, weight_version=10),
        )
        for group in (fresh, stale, later):
            await _put(under_test.buffer, group)

        assert (await _get_one(under_test.buffer, current_version=10)).group is fresh
        assert under_test.unused == [(stale, UnusedReason.STALE)]

        assert (await _get_one(under_test.buffer, current_version=10)).group is later

    async def test_a_stale_group_at_the_back_frees_a_slot_for_the_producer(self) -> None:
        """A stale group behind the one being consumed still occupies capacity until the get recycles it."""
        under_test = _make_buffer(max_weight_staleness=2, async_data_buffer_capacity_factor=2.0)
        fresh, stale = _make_finished_group(1, weight_version=10), _make_finished_group(2, weight_version=1)
        await _put(under_test.buffer, fresh)
        await _put(under_test.buffer, stale)

        blocked = asyncio.create_task(_put(under_test.buffer, _make_finished_group(3, weight_version=10)))
        await _settle()
        assert not blocked.done()

        assert (await _get_one(under_test.buffer, current_version=10)).group is fresh
        await blocked

        assert under_test.unused == [(stale, UnusedReason.STALE)]
        metrics = under_test.buffer.get_metrics()
        assert metrics["rollout/fully_async/stale_groups_filtered"] == 1
        assert metrics["rollout/fully_async/queue_size"] == 1

    async def test_the_version_of_the_last_get_is_the_clock_of_the_buffered_staleness_metrics(self) -> None:
        """Nothing else tells the buffer which weights the trainer is on when it reports what it holds."""
        under_test = _make_buffer()
        for group_index, weight_version in ((1, 4), (2, 6), (3, 8)):
            await _put(under_test.buffer, _make_finished_group(group_index, weight_version=weight_version))

        await _get_one(under_test.buffer, current_version=10)
        assert under_test.buffer.get_metrics()["rollout/fully_async/buffer_max_staleness"] == 4

        await _get_one(under_test.buffer, current_version=20)
        assert under_test.buffer.get_metrics()["rollout/fully_async/buffer_max_staleness"] == 12


# ============================== batched get ===============================


class TestBatchedGet:
    async def test_a_get_takes_the_oldest_whole_batch_and_leaves_the_surplus_buffered(self) -> None:
        """One get hands out exactly the batch asked for, oldest first, and the extra group stays for the next."""
        under_test = _make_buffer(rollout_batch_size=3)
        for group_index in (1, 2, 3, 4):
            await _put(under_test.buffer, _make_finished_group(group_index))

        entries = await under_test.buffer.get(num_groups=3)

        assert [entry.group[0].group_index for entry in entries] == [1, 2, 3]
        assert (await _get_one(under_test.buffer)).group[0].group_index == 4

    async def test_a_get_waiting_for_a_whole_batch_wakes_only_once_the_batch_is_complete(self) -> None:
        """The batch is assembled inside the buffer, so a partial one may not be handed out early."""
        under_test = _make_buffer(rollout_batch_size=3)
        waiting = asyncio.create_task(under_test.buffer.get(num_groups=3))

        for group_index in (1, 2):
            await _put(under_test.buffer, _make_finished_group(group_index))
            await _settle()
            assert not waiting.done()

        await _put(under_test.buffer, _make_finished_group(3))

        assert [entry.group[0].group_index for entry in await waiting] == [1, 2, 3]


# =============================== capacity =================================


class TestCapacity:
    @pytest.mark.parametrize("rejection", ["aborted", "overlength", "min_draws"])
    async def test_buffer_change_notifies_admission_on_rejection_and_drain(self, rejection):
        changed = asyncio.Event()
        args = _make_single_policy_args(
            async_min_group_draws=2, critic_context_mode="full_detach", critic_max_tokens_per_gpu=10
        )
        buffer = DefaultDataBuffer(DataBufferConstructorInput(args, _ignore_group, changed.set))
        group = _make_finished_group(1)
        if rejection == "min_draws":
            group = group[:1]
        elif rejection == "overlength":
            for sample in group:
                sample.critic_segments = [{"tokens": range(11)}]
        else:
            group[0].status = Sample.Status.ABORTED
        assert not await buffer.put(DataBufferInput(group, group))
        assert buffer.buffered_group_count() == 0 and changed.is_set()
        await _put(buffer, _make_finished_group(2))
        assert buffer.buffered_group_count() == 1
        changed.clear()
        await _get_one(buffer)
        assert buffer.buffered_group_count() == 0 and changed.is_set()

    @pytest.mark.parametrize(("factor", "rollout_batch_size", "expected"), [(1.5, 4, 6), (1.0, 3, 3), (2.0, 3, 6)])
    def test_the_capacity_is_the_floor_of_the_factor_times_the_rollout_batch_size(
        self, factor, rollout_batch_size, expected
    ) -> None:
        """The factor is expressed in training batches, and a partial group cannot be buffered."""
        under_test = _make_buffer(async_data_buffer_capacity_factor=factor, rollout_batch_size=rollout_batch_size)

        assert under_test.buffer._capacity == expected

    def test_a_capacity_factor_of_zero_is_refused(self) -> None:
        """A buffer that can hold nothing wedges the producer on its very first group."""
        with pytest.raises(AssertionError):
            _make_buffer(async_data_buffer_capacity_factor=0.0)

    def test_a_capacity_below_one_whole_batch_is_refused(self) -> None:
        """One get asks for a whole batch, so a smaller bound deadlocks the producer against the consumer."""
        with pytest.raises(AssertionError, match="below the rollout batch"):
            _make_buffer(async_data_buffer_capacity_factor=0.5, rollout_batch_size=4)

    async def test_queue_reward_snapshot_includes_taken_and_remaining_draws(self) -> None:
        buffer = _make_buffer(max_weight_staleness=5, reward_key="score").buffer
        stale = _make_finished_group(0, weight_version=0, reward={"score": 10})
        partial = _make_finished_group(1, weight_version=1, reward={"score": 3})[:1]
        full = _make_finished_group(2, weight_version=6, reward={"score": 2})
        await _put(buffer, stale)
        await buffer.put(DataBufferInput(partial, [[partial[0], partial[0]]], partial=True))
        await _put(buffer, full)
        entries = await buffer.get(num_groups=1, current_version=6)
        assert [len(entry.group) for entry in entries] == [1, 1]

        await _put(buffer, full)
        key = "rollout/fully_async/queue_reward_sum_at_get"
        assert buffer.get_metrics()[key] == 7
        assert key not in buffer.get_metrics()
        await buffer.get(num_groups=1, current_version=6)
        assert buffer.get_metrics()[key] == 6

    async def test_a_blocked_put_resumes_as_soon_as_a_get_frees_a_slot(self) -> None:
        """Back pressure is the whole point of the bound, and it has to lift without a poll."""
        under_test = _make_buffer(async_data_buffer_capacity_factor=2.0)
        await _put(under_test.buffer, _make_finished_group(1))
        await _put(under_test.buffer, _make_finished_group(2))

        blocked = asyncio.create_task(_put(under_test.buffer, _make_finished_group(3)))
        await _settle()
        assert not blocked.done()

        assert (await _get_one(under_test.buffer)).group[0].group_index == 1
        await blocked

        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 2

    async def test_one_batched_get_frees_a_slot_for_every_producer_it_unblocks(self) -> None:
        """A whole batch leaves at once, so every put waiting on the bound resumes, not just the first."""
        under_test = _make_buffer(async_data_buffer_capacity_factor=1.0, rollout_batch_size=4)
        for group_index in (1, 2, 3, 4):
            await _put(under_test.buffer, _make_finished_group(group_index))

        blocked = [
            asyncio.create_task(_put(under_test.buffer, _make_finished_group(group_index)))
            for group_index in (5, 6, 7)
        ]
        await _settle()
        assert not any(task.done() for task in blocked)

        assert len(await under_test.buffer.get(num_groups=4)) == 4
        await asyncio.gather(*blocked)

        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 3

    async def test_a_put_that_is_rejected_by_a_filter_never_takes_a_capacity_slot(self) -> None:
        """Both filters return before the lock, so a rejected group may not cost the producer its bound."""
        under_test = _make_buffer(
            async_data_buffer_capacity_factor=1.0,
            dynamic_sampling_filter_path=f"{__name__}._reject_group_1",
        )
        await _put(under_test.buffer, _make_finished_group(2, status=Sample.Status.ABORTED))
        await _put(under_test.buffer, _make_finished_group(1))

        accepted = asyncio.create_task(_put(under_test.buffer, _make_finished_group(3)))
        await _settle()

        assert accepted.done()
        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 1

    async def test_a_get_waiting_on_an_empty_buffer_wakes_on_the_next_put(self) -> None:
        """A consumer that ran ahead of the producer must be woken by the group, not by a timer."""
        under_test = _make_buffer()
        waiting = asyncio.create_task(_get_one(under_test.buffer, current_version=1))
        await _settle()
        assert not waiting.done()

        group = _make_finished_group(1)
        await _put(under_test.buffer, group)

        assert (await waiting).group is group


# =========================== no progress warning ============================


class TestNoProgressWarning:
    async def test_stale_arrivals_do_not_hold_the_warning_off(self, caplog, monkeypatch) -> None:
        """The window is absolute, so a producer whose groups never fill a batch is still reported."""
        monkeypatch.setattr(fully_async_data_buffer, "NO_PROGRESS_WARN_SECS", 0.05)
        under_test = _make_buffer(max_weight_staleness=0, rollout_batch_size=2)
        waiting = asyncio.create_task(under_test.buffer.get(num_groups=2, current_version=10))

        with caplog.at_level(logging.WARNING, logger="miles.rollout.fully_async_data_buffer"):
            for group_index in range(8):
                await _put(under_test.buffer, _make_finished_group(group_index, weight_version=1))
                await asyncio.sleep(0.02)

        assert "No completed rollout groups" in caplog.text
        waiting.cancel()

    async def test_a_batch_assembled_within_the_window_is_never_reported(self, caplog, monkeypatch) -> None:
        """Puts that make real progress may not be reported as a stall however many times they wake the get."""
        monkeypatch.setattr(fully_async_data_buffer, "NO_PROGRESS_WARN_SECS", 5.0)
        under_test = _make_buffer(rollout_batch_size=3)
        waiting = asyncio.create_task(under_test.buffer.get(num_groups=3, current_version=10))

        with caplog.at_level(logging.WARNING, logger="miles.rollout.fully_async_data_buffer"):
            for group_index in (1, 2, 3):
                await _put(under_test.buffer, _make_finished_group(group_index, weight_version=10))
                await _settle()
            assert len(await waiting) == 3

        assert "No completed rollout groups" not in caplog.text


# ================================ metrics =================================


class TestMetricWindows:
    async def test_a_second_metrics_collection_reports_a_fresh_window(self) -> None:
        """Every counter here is per training step, and a cumulative one draws the wrong curve."""
        under_test = _make_buffer(max_weight_staleness=0)
        await _put(under_test.buffer, _make_finished_group(1, status=Sample.Status.ABORTED))
        await _put(under_test.buffer, _make_finished_group(2, weight_version=1))
        await _put(under_test.buffer, _make_finished_group(3, weight_version=9))
        await _get_one(under_test.buffer, current_version=9)

        first = under_test.buffer.get_metrics()
        assert first["rollout/fully_async/aborted_groups_filtered"] == 1
        assert first["rollout/fully_async/stale_groups_filtered"] == 1
        assert first["rollout/raw_reward_unfiltered"] == 1.0

        second = under_test.buffer.get_metrics()
        assert second["rollout/fully_async/aborted_groups_filtered"] == 0
        assert second["rollout/fully_async/stale_groups_filtered"] == 0
        assert "rollout/fully_async/avg_staleness" not in second
        assert "rollout/raw_reward_unfiltered" not in second

    async def test_the_queue_size_metric_survives_the_window_reset(self) -> None:
        """Queue depth is a snapshot of what is held, not something accumulated since the last step."""
        under_test = _make_buffer()
        await _put(under_test.buffer, _make_finished_group(1))

        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 1
        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 1


# ============================= put time filters =============================


class TestPutTimeFilters:
    async def test_an_aborted_group_reports_the_aborted_reason_to_the_unused_handler(self) -> None:
        """The configured policy can tell a failed generation from output that merely went stale."""
        under_test = _make_buffer()
        group = _make_finished_group(1, status=Sample.Status.ABORTED)

        await _put(under_test.buffer, group)

        assert under_test.unused == [(group, UnusedReason.ABORTED)]
        assert under_test.buffer.get_metrics()["rollout/fully_async/aborted_groups_filtered"] == 1

    async def test_infra_failure_excludes_only_its_draw(self, monkeypatch) -> None:
        under_test = _make_buffer()
        group = _make_finished_group(1)
        group[-1].status = Sample.Status.ABORTED
        group[-1].metadata["terminal_infra_failure_type"] = "NewRemoteError"
        await _put(under_test.buffer, group)

        assert under_test.unused == []
        await _put(under_test.buffer, _make_finished_group(2))
        entries = await under_test.buffer.get(num_groups=1)
        assert [[s.index for s in entry.group] for entry in entries] == [[10], [20]]
        assert [s.index for s in under_test.buffer.state_dict()[0].group] == [21]
        metrics = under_test.buffer.get_metrics()
        assert metrics["rollout/fully_async/terminal_infra_failures"] == 1
        assert metrics["rollout/fully_async/terminal_infra_failures/NewRemoteError"] == 1
        assert metrics["infra/failed_draws"] == metrics["infra/by_type/NewRemoteError"] == 1
        assert under_test.buffer.get_metrics()["rollout/fully_async/terminal_infra_failures"] == 0

    async def test_a_group_rejected_by_the_dynamic_filter_never_reaches_the_unused_handler(self) -> None:
        """A filtered group carries no usable gradient signal, so regenerating it would only burn rollout."""
        under_test = _make_buffer(dynamic_sampling_filter_path=f"{__name__}._reject_group_1")

        await _put(under_test.buffer, _make_finished_group(1))

        assert under_test.unused == []
        assert under_test.buffer.get_metrics()["rollout/fully_async/queue_size"] == 0

    @pytest.mark.parametrize("allow_partial_train_step", [False, True])
    async def test_empty_infrastructure_group_is_skipped_while_consumer_waits(self, allow_partial_train_step):
        under_test = _make_buffer(
            async_data_buffer_capacity_factor=1.0,
            allow_partial_train_step=allow_partial_train_step,
            critic_context_mode="full_detach",
            max_tokens_per_gpu=None,
            actor_num_nodes=1,
            actor_num_gpus_per_node=1,
            tensor_model_parallel_size=1,
        )
        waiting = asyncio.create_task(_get_one(under_test.buffer))
        failed = _make_finished_group(1, status=Sample.Status.ABORTED)
        for draw in failed:
            draw.metadata["terminal_infra_failure_type"] = "ImageBuildError"
        await _put(under_test.buffer, failed)
        assert under_test.buffer.state_dict() == []
        await _settle()
        assert not waiting.done()
        valid = _make_finished_group(2)
        await _put(under_test.buffer, valid)
        assert (await waiting).group == valid
        assert under_test.unused == []
        metrics = under_test.buffer.get_metrics()
        assert metrics["rollout/fully_async/aborted_groups_filtered"] == 1
        assert metrics["rollout/fully_async/terminal_infra_failures"] == 2

    async def test_a_dynamic_filter_rejection_is_counted_with_its_reason(self) -> None:
        """A filter that rejects for several reasons is only debuggable if each one is counted apart."""
        under_test = _make_buffer(dynamic_sampling_filter_path=f"{__name__}._reject_group_1")

        await _put(under_test.buffer, _make_finished_group(1))
        await _put(under_test.buffer, _make_finished_group(2))

        assert under_test.buffer.get_metrics()["rollout/dynamic_filter/drop_rejected"] == 1


# =========================== composed buffers ============================


def _make_multi_buffer(**overrides) -> DefaultMultiDataBuffer:
    args = _make_single_policy_args(
        custom_async_data_buffer_path_per_model=None,
        megatron_config=encode_megatron_config("solver", "verifier"),
        **overrides,
    )
    return DefaultMultiDataBuffer(DataBufferConstructorInput(args=args, unused_handler_fn=_ignore_group))


def _make_policy_group(group_index: int, *trainer_model_ids: str) -> list[Sample]:
    group = _make_finished_group(group_index)
    for sample, trainer_model_id in zip(group, trainer_model_ids, strict=True):
        sample.trainer_model_id = trainer_model_id
    return group


class TestComposedCapacity:
    async def test_a_full_inner_buffer_blocks_the_put_of_every_policy(self) -> None:
        """One producer walks the policies in turn, so the policy behind a full one never gets its half."""
        multi = _make_multi_buffer(async_data_buffer_capacity_factor=1.0)
        await multi.put(DataBufferInput(prompt_group=[], group=_make_policy_group(1, "solver", "solver")))

        blocked = asyncio.create_task(
            multi.put(DataBufferInput(prompt_group=[], group=_make_policy_group(2, "solver", "verifier")))
        )
        await _settle()

        assert not blocked.done()
        assert multi.get_metrics("verifier")["rollout/fully_async/queue_size"] == 0
        blocked.cancel()

    async def test_every_inner_buffer_gets_its_own_capacity(self) -> None:
        """Policies consume at their own pace, and a shared bound would let the faster one starve the slower."""
        multi = _make_multi_buffer(async_data_buffer_capacity_factor=2.0, rollout_batch_size=1)

        assert [inner._capacity for inner in multi._inners.values()] == [2, 2]

        await multi._inners["solver"].put(DataBufferInput(prompt_group=[], group=_make_finished_group(1)))
        await multi._inners["solver"].put(DataBufferInput(prompt_group=[], group=_make_finished_group(2)))
        accepted = asyncio.create_task(
            multi._inners["verifier"].put(DataBufferInput(prompt_group=[], group=_make_finished_group(3)))
        )
        await _settle()

        assert accepted.done()
        assert multi.get_metrics("verifier")["rollout/fully_async/queue_size"] == 1


class TestCheckpointQueueOrder:
    async def test_restored_queue_preserves_sample_identities_and_fifo_order(self) -> None:
        """Restoring a queue preserves every accepted group in its original order."""
        args = _make_args()
        args.rollout_batch_size = 2
        constructor = DataBufferConstructorInput(args=args, unused_handler_fn=_ignore_group)
        buffer = fully_async_data_buffer.DefaultDataBuffer(constructor)
        groups = [[_make_sample(index=index, reward=1.0, trainer_model_id="solver")] for index in (8, 3)]
        for group in groups:
            await buffer.put(DataBufferInput(prompt_group=group, group=group))

        restored = fully_async_data_buffer.DefaultDataBuffer(constructor)
        restored.load_state_dict(buffer.state_dict())
        [first] = await restored.get(num_groups=1)
        [second] = await restored.get(num_groups=1)

        assert [[sample.index for sample in entry.group] for entry in (first, second)] == [[8], [3]]
        assert restored.state_dict() == []

    def test_multi_policy_buffers_skip_their_state_with_a_warning(self, caplog) -> None:
        """Multi-policy rollout state is skipped with a warning instead of blocking the checkpoint."""
        buffer = DefaultMultiDataBuffer(DataBufferConstructorInput(args=_make_args(), unused_handler_fn=_ignore_group))

        with caplog.at_level(logging.WARNING, logger="miles.rollout.fully_async_data_buffer"):
            assert buffer.state_dict() == []
            buffer.load_state_dict([])

        assert caplog.text.count("not checkpointed") == 2


async def test_filtered_batch_below_dp_minimum_is_skipped_as_a_unit():
    buffer = _make_buffer(critic_context_mode="full_detach", critic_max_tokens_per_gpu=8,
                          allow_partial_train_step=True, actor_num_nodes=1, actor_num_gpus_per_node=4,
                          tensor_model_parallel_size=1).buffer
    groups = [_make_finished_group(i) for i in range(4)]
    groups[0][0].critic_segments = [{"tokens": range(9)}]
    groups[1][0].metadata["terminal_infra_failure_type"] = "ImageBuildError"
    groups[1][0].status = Sample.Status.ABORTED
    for group in groups:
        await _put(buffer, group)
    entries = await asyncio.wait_for(buffer.get(num_groups=2), timeout=1)
    assert [entry.group for entry in entries] == groups[2:]


@pytest.mark.parametrize("restored", [False, True])
async def test_short_batch_keeps_next_prompt_intact(restored):
    options = dict(critic_context_mode="full_detach", critic_max_tokens_per_gpu=8, allow_partial_train_step=True,
                   actor_num_nodes=1, actor_num_gpus_per_node=1, tensor_model_parallel_size=1)
    buffer = _make_buffer(**options).buffer
    groups = [_make_finished_group(i) for i in range(4)]
    for group, lengths in zip(groups, [(9, 9), (8, 9), (8, 8), (8, 8)], strict=True):
        for row, length in zip(group, lengths, strict=True):
            row.critic_segments = [{"tokens": range(length)}]
    if restored:
        buffer.load_state_dict([DataBufferInput(prompt_group=group, group=group) for group in groups])
    else:
        for group in groups:
            await _put(buffer, group)
    assert buffer.get_metrics()["rollout/fully_async/queue_size"] == 3
    short = await asyncio.wait_for(buffer.get(num_groups=2), timeout=1)
    assert [entry.group for entry in short] == [[groups[1][0]], groups[2]]
    following = await asyncio.wait_for(buffer.get(num_groups=1), timeout=1)
    assert following[0].group == groups[3]


@pytest.mark.parametrize("mode", ["shared", "full_detach"])
async def test_empty_input_and_legacy_placeholder_are_dropped_without_a_packing_limit(mode):
    buffer = _make_buffer(
        critic_context_mode=mode, max_tokens_per_gpu=None, allow_partial_train_step=True,
        actor_num_nodes=1, actor_num_gpus_per_node=1, tensor_model_parallel_size=1,
    ).buffer
    await _put(buffer, [])
    assert buffer.state_dict() == []

    buffer.load_state_dict([DataBufferInput([], [], partial=True)])
    assert buffer.state_dict() == []


async def test_fully_oversized_replay_leaves_queued_groups_intact():
    buffer = _make_buffer(
        critic_context_mode="full_detach", critic_max_tokens_per_gpu=8, allow_partial_train_step=True,
        actor_num_nodes=1, actor_num_gpus_per_node=1, tensor_model_parallel_size=1,
    ).buffer
    fresh = _make_finished_group(2)
    await _put(buffer, fresh)
    oversized = _make_finished_group(1)
    for row in oversized:
        row.critic_segments = [{"tokens": range(9)}]

    assert buffer.requeue_oversized_replay(oversized)
    assert [entry.group for entry in buffer.state_dict().entries] == [fresh]


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize("mode", ["full_detach", "actor-summary"])
async def test_history_limit_drops_one_whole_draw_and_refills(monkeypatch, restored, caplog, mode):
    from dataclasses import replace

    limit = 240 * 1024
    under_test = _make_buffer(critic_context_mode=mode, critic_max_tokens_per_gpu=limit)
    buffer = under_test.buffer
    prompts = _make_finished_group(1)
    draws = []
    for excess, prompt in enumerate(prompts):
        rows = [replace(prompt), replace(prompt)]
        for row in rows:
            row.metadata = {"task_path": "tasks/example", "trial_dir": "example__1", "source_index": 7}
            row.critic_segments = [{"tokens": range(limit - 10)}, {"tokens": range(10 + excess)}]
            # Concatenated actor rows can disagree with the exact memory in either direction.
            row.critic_tokens = range(1 if excess else limit + 1)
        draws.append(rows)
    entry = DataBufferInput(prompt_group=prompts, group=draws)
    if restored:
        buffer.load_state_dict([entry])
    else:
        await buffer.put(entry)

    refill = _make_finished_group(2)
    for row in refill:
        row.critic_segments = [{"tokens": range(1)}]
    await _put(buffer, refill)
    consumed = await asyncio.wait_for(buffer.get(num_groups=1), timeout=1)
    assert [draw for group in consumed for draw in group.group] == [draws[0], refill[0]]
    assert [p.index for group in consumed for p in group.prompt_group] == [10, 20]
    saved = buffer.state_dict()
    assert saved.entries[0].group == [refill[1]]
    assert under_test.unused == []
    metrics = buffer.get_metrics()
    assert {k: v for k, v in metrics.items() if k.startswith("critic_overlength/")} == {
        "critic_overlength/dropped": 1, "critic_overlength/tokens": limit + 1,
        "critic_overlength/limit": limit, "critic_overlength/sample_index": 11, "critic_overlength/source_index": 7,
    }
    assert "example__1" in caplog.text
    metric = "rollout/fully_async/critic_overlength_dropped"
    assert metrics[metric] == 1
    assert buffer.get_metrics()[metric] == 0
    resumed = _make_buffer(critic_context_mode=mode, critic_max_tokens_per_gpu=limit).buffer
    resumed.load_state_dict(saved)
    assert resumed.get_metrics()[metric] == 1
    await resumed.put(DataBufferInput(prompt_group=prompts, group=draws))
    assert resumed.get_metrics()["critic_overlength/dropped"] == 2


@pytest.mark.parametrize("mode,kept", [("full_history", False), ("actor-summary", True)])
async def test_critic_draw_filter_uses_effective_row_budget(mode, kept):
    under_test = _make_buffer(critic_context_mode=mode, max_tokens_per_gpu=8)
    group = _make_finished_group(1)
    group[0].critic_tokens = range(9)
    group[1].tokens = list(range(9))
    await _put(under_test.buffer, group)
    assert bool(under_test.buffer.get_metrics()["rollout/fully_async/queue_size"]) == kept
    assert under_test.unused == []


@pytest.mark.parametrize("mode", ["full_detach", "actor-summary"])
async def test_legacy_prefetch_snapshot_salvages_only_fitting_episodes(tmp_path, mode):
    from miles.ray.rollout.output_snapshotter import _RolloutExecutorOutputSnapshotter

    args = Namespace(ci_inject_missing_prefetched_batch_bug=False)
    old = _RolloutExecutorOutputSnapshotter(args=args)
    group = _make_finished_group(1)
    for i, row in enumerate(group):
        row.critic_segments = [{"tokens": range(8 + i)}]
    old.capture(trainer_model_id=None, rollout_id=3, data=group, metadata={})
    old.capture(trainer_model_id=None, rollout_id=4, data=[group[0]], metadata={"kept": True})
    old.save(tmp_path)
    restored = _RolloutExecutorOutputSnapshotter(args=args)
    restored.load(tmp_path)
    buffer = _make_buffer(critic_context_mode=mode, max_tokens_per_gpu=8).buffer
    restored.requeue_loaded_batches(buffer.requeue_oversized_replay)
    assert restored.get(trainer_model_id=None, rollout_id=3) is None
    assert restored.get(trainer_model_id=None, rollout_id=4).metadata == {"kept": True}
    await _put(buffer, _make_finished_group(2))
    chosen = await asyncio.wait_for(buffer.get(num_groups=1), timeout=1)
    assert [p.index for entry in chosen for p in entry.prompt_group] == [10, 20]
    assert chosen[0].group[0][0].reward == 1.0
    assert chosen[0].prompt_group[0].reward is None
    assert buffer.get_metrics()["rollout/fully_async/critic_overlength_dropped"] == 1


async def test_minimum_surviving_draws_and_submission_order():
    buffer = _make_buffer(
        n_samples_per_prompt=12, rollout_batch_size=32, async_min_group_draws=6,
        async_data_buffer_selection="submit_fifo",
        actor_num_nodes=1, actor_num_gpus_per_node=6, tensor_model_parallel_size=2,
        critic_context_mode="full_detach", critic_max_tokens_per_gpu=10, allow_partial_train_step=True,
    ).buffer
    for seq in reversed(range(34)):
        survivors = 5 if seq == 0 else 6 + seq % 7
        draws = [Sample(submit_seq=seq, index=seq * 12 + i, status=Sample.Status.COMPLETED, reward=1)
                 for i in range(12)]
        for i, draw in enumerate(draws[survivors:]):
            if i % 2:
                draw.critic_segments = [{"tokens": range(11)}]
            else:
                draw.status = Sample.Status.ABORTED
                draw.metadata = {"terminal_infra_failure_type": "ConnectionError"}
        admitted = await buffer.put(DataBufferInput(draws, draws))
        assert admitted == (survivors >= 6)

    entries = await buffer.get(num_groups=32)
    for seq, entry in zip(range(1, 33), entries, strict=True):
        assert [draw.index for draw in entry.group] == list(range(seq * 12, seq * 12 + 6 + seq % 7))
    [remaining] = await buffer.get(num_groups=1)
    assert remaining.prompt_group[0].submit_seq == 33


async def test_prefetched_batch_drops_undersized_group_within_token_budget():
    buffer = _make_buffer(
        n_samples_per_prompt=12, critic_context_mode="full_detach",
        critic_max_tokens_per_gpu=8, async_min_group_draws=6, allow_partial_train_step=True,
        actor_num_nodes=1, actor_num_gpus_per_node=6, tensor_model_parallel_size=2,
    ).buffer
    groups = [
        [Sample(group_index=g, index=g * 12 + i, status=Sample.Status.COMPLETED)
         for i in range(n)]
        for g, n in enumerate([5, 6])
    ]
    assert buffer.requeue_oversized_replay(groups[0] + groups[1])
    assert buffer.get_metrics()["rollout/fully_async/queue_size"] == 1
    [entry] = await asyncio.wait_for(buffer.get(num_groups=1), timeout=1)
    assert [sample.index for sample in entry.prompt_group] == list(range(12, 18))


class TestBufferSelection:
    async def test_default_fifo_keeps_completion_order(self) -> None:
        buffer = _make_buffer().buffer
        for seq in [2, 0, 1]:
            group = _make_finished_group(seq)
            for sample in group:
                sample.submit_seq = seq
            await _put(buffer, group)

        entries = await buffer.get(num_groups=2)
        assert [entry.prompt_group[0].submit_seq for entry in entries] == [2, 0]

    async def test_submit_fifo_keeps_completion_order_for_unstamped_groups_and_ties(self) -> None:
        buffer = _make_buffer(async_data_buffer_selection="submit_fifo").buffer
        for group_index, seq in [(4, 1), (8, -1), (3, 1), (6, -1), (9, 0)]:
            group = _make_finished_group(group_index)
            for sample in group:
                sample.submit_seq = seq
            await _put(buffer, group)

        entries = await buffer.get(num_groups=5)
        assert [entry.prompt_group[0].group_index for entry in entries] == [8, 6, 9, 4, 3]

    async def test_random_selection_matches_seeded_sample_and_preserves_order(self) -> None:
        import random

        under_test = _make_buffer(
            rollout_batch_size=4,
            async_data_buffer_capacity_factor=3.0,
            async_data_buffer_selection="random",
            rollout_seed=123,
        )
        for gid in range(10):
            await _put(under_test.buffer, _make_finished_group(gid))

        expected_first = sorted(random.Random(123).sample(range(10), 4))
        first = await under_test.buffer.get(num_groups=4)
        assert [entry.group[0].group_index for entry in first] == expected_first

        remaining_expected = [gid for gid in range(10) if gid not in expected_first]
        rest = await under_test.buffer.get(num_groups=6)
        assert [entry.group[0].group_index for entry in rest] == remaining_expected

    async def test_random_selection_drops_stale_before_sampling(self) -> None:
        under_test = _make_buffer(
            rollout_batch_size=2,
            async_data_buffer_capacity_factor=3.0,
            max_weight_staleness=2,
            async_data_buffer_selection="random",
            rollout_seed=7,
        )
        for gid, version in [(0, 1), (1, 1), (2, 8), (3, 9), (4, 10)]:
            await _put(under_test.buffer, _make_finished_group(gid, weight_version=version))

        chosen = await under_test.buffer.get(num_groups=2, current_version=10)
        chosen_ids = [entry.group[0].group_index for entry in chosen]
        assert len(chosen_ids) == 2
        assert set(chosen_ids).issubset({2, 3, 4})
        assert [prompt[0].group_index for prompt, reason in under_test.unused] == [0, 1]
        assert all(reason == UnusedReason.STALE for _, reason in under_test.unused)

    async def test_random_selection_with_short_batch_and_min_group_draws(self) -> None:
        import random

        buffer = _make_buffer(
            n_samples_per_prompt=12,
            rollout_batch_size=4,
            async_data_buffer_capacity_factor=3.0,
            async_min_group_draws=6,
            async_data_buffer_selection="random",
            rollout_seed=99,
            actor_num_nodes=1,
            actor_num_gpus_per_node=6,
            tensor_model_parallel_size=2,
            critic_context_mode="full_detach",
            critic_max_tokens_per_gpu=10,
            allow_partial_train_step=True,
        ).buffer
        for gid in range(8):
            survivors = 6 + gid % 7
            draws = [Sample(group_index=gid, index=gid * 12 + i, status=Sample.Status.COMPLETED, reward=1)
                     for i in range(12)]
            for draw in draws[survivors:]:
                draw.critic_segments = [{"tokens": range(11)}]
            assert await buffer.put(DataBufferInput(draws, draws))

        expected = sorted(random.Random(99).sample(range(8), 4))
        chosen = await buffer.get(num_groups=4)
        assert [entry.group[0].group_index for entry in chosen] == expected

    async def test_random_selection_with_partial_groups_and_full_batch(self) -> None:
        buffer = _make_buffer(
            n_samples_per_prompt=4,
            rollout_batch_size=2,
            async_data_buffer_capacity_factor=3.0,
            async_data_buffer_selection="random",
            rollout_seed=5,
            critic_context_mode="full_detach",
            critic_max_tokens_per_gpu=10,
            allow_partial_train_step=False,
        ).buffer
        # Put 3 groups totaling 3 + 4 + 4 = 11 draws (batch requires 2 * 4 = 8 draws).
        for gid, n_good in [(0, 3), (1, 4), (2, 4)]:
            draws = [Sample(group_index=gid, index=gid * 10 + i, status=Sample.Status.COMPLETED, reward=1)
                     for i in range(4)]
            for draw in draws[n_good:]:
                draw.critic_segments = [{"tokens": range(11)}]
            assert await buffer.put(DataBufferInput(draws, draws))

        chosen = await buffer.get(num_groups=2)
        chosen_indices = [sample.index for entry in chosen for sample in entry.group]
        assert len(chosen_indices) == 8
        remaining_indices = [sample.index for entry in buffer._buffer for sample in entry.group]
        assert len(remaining_indices) == 3
        assert sorted(chosen_indices + remaining_indices) == sorted(
            [0, 1, 2, 10, 11, 12, 13, 20, 21, 22, 23]
        )

    def test_invalid_selection_mode_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported --async-data-buffer-selection"):
            _make_buffer(async_data_buffer_selection="bogus")
