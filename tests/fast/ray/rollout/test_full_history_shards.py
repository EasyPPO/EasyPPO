"""CPU tests of joint full-history placement and the unchanged shared path."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from agentic_critic.critic_input import Segment
from agentic_critic.miles_samples import critic_episode
from miles.backends.training_utils.data.rollout import DataIterator
from miles.ray.rollout import train_data_conversion as conversion
from miles.utils.dp_schedule import TrainParallelConfig
from miles.utils.types import Sample


def _parallel(**overrides):
    return TrainParallelConfig(
        **(
            dict(
                dp_size=1,
                cp_size=1,
                vpp_size=None,
                microbatch_group_size_per_vp_stage=None,
                independent_dp=False,
                supports_precomputed_schedule=True,
            )
            | overrides
        )
    )


def _args(**overrides):
    return SimpleNamespace(
        **{
            "critic_context_mode": "full_history",
            "use_dynamic_batch_size": True,
            "global_batch_size": 8,
            "balance_data": False,
            "max_tokens_per_gpu": 1000,
            "critic_num_steps_per_rollout": 2,
            "seed": 42,
            **overrides,
        }
    )


def _data(num_episodes=8):
    samples = []
    for episode in range(num_episodes):
        segments = [
            Segment(list(range(1000 * episode + 20 * i, 1000 * episode + 20 * i + 4 + i)), 2, [0, 1])
            for i in range(1 + episode % 3)
        ]
        critic, spans = critic_episode(segments)
        for segment, span in zip(segments, spans, strict=True):
            sample = Sample(
                index=len(samples),
                rollout_id=100 + episode,
                tokens=segment.tokens,
                response_length=2,
                loss_mask=segment.loss_mask,
                reward=episode / 10,
            )
            sample.critic_tokens = critic.tokens
            sample.critic_response_length = critic.response_length
            sample.critic_loss_mask = critic.loss_mask
            sample.critic_span = span
            samples.append(sample)
    # Noncontiguous siblings test lookup by episode rather than by row adjacency.
    samples = samples[::2] + samples[1::2]
    critic_samples, spans = conversion.build_critic_samples(samples)

    def rows(values):
        return {
            "tokens": [s.tokens for s in values],
            "response_lengths": [s.response_length for s in values],
            "loss_masks": [s.loss_mask for s in values],
            "rewards": [s.reward for s in values],
            "rollout_ids": [s.rollout_id for s in values],
            "sample_indices": [s.index for s in values],
        }

    return rows(samples), rows(critic_samples), spans


@pytest.mark.parametrize("dp_size", [1, 2, 4])
@pytest.mark.parametrize("balance", [False, True])
@pytest.mark.parametrize("num_episodes", [8, 16])
def test_every_segment_and_value_is_local_and_visited_once(dp_size, balance, num_episodes):
    actor, critic, spans = _data(num_episodes)
    original = deepcopy((actor, critic, spans))
    actors, critics = conversion.split_full_history_shards(
        _args(balance_data=balance), actor, critic, spans, _parallel(dp_size=dp_size), rollout_id=0
    )
    assert (actor, critic, spans) == original
    seen_actor, seen_critic = [], []
    for a, c in zip(actors, critics, strict=True):
        seen_actor.extend(a["partition"])
        seen_critic.extend(c["partition"])
        assert len(c["tokens"]) == num_episodes // dp_size
        assert set(a["rollout_ids"]) == set(c["rollout_ids"])
        assert a["num_microbatches"] == c["num_microbatches"] == [1] * (num_episodes // 8)
        assert a["num_rollouts"] == c["num_rollouts"] == [8] * (num_episodes // 8)
        # Each original field survives placement byte for byte, with no replicated/dropped samples.
        for shard, source in ((a, actor), (c, critic)):
            for key in ("tokens", "loss_masks", "rewards", "rollout_ids"):
                assert shard[key] == [source[key][i] for i in shard["partition"]]
            assert sorted(i for mb in shard["micro_batch_indices"] for i in mb) == list(range(len(shard["tokens"])))
        # Use token IDs as identifiable critic values and verify the actual outgoing slice order.
        values = [tokens[-length:] for tokens, length in zip(c["tokens"], c["response_lengths"], strict=True)]
        shipped = [values[i][start : start + length] for i, start, length in c["value_slices"]]
        assert shipped == [tokens[-length:] for tokens, length in zip(a["tokens"], a["response_lengths"], strict=True)]
        iterator = DataIterator(a, micro_batch_indices=a["micro_batch_indices"])
        for _ in range(sum(a["num_microbatches"])):
            micro_batch = iterator.get_next(["rollout_ids", "tokens"])
            assert len(set(micro_batch["rollout_ids"])) == 8 // dp_size
            assert sum(map(len, micro_batch["tokens"])) <= 1000
    assert sorted(seen_actor) == list(range(len(actor["tokens"])))
    assert sorted(seen_critic) == list(range(num_episodes))


def test_regression_independent_splits_fail_but_joint_split_succeeds():
    actor, critic, spans = _data()
    args = _args()
    actors = conversion.split_train_data_by_dp_raw(args, deepcopy(actor), dp_size=2)
    critics = conversion.split_train_data_by_dp_raw(args, deepcopy(critic), dp_size=2)
    with pytest.raises(AssertionError, match="different data-parallel ranks"):
        conversion.attach_value_slices(actors, critics, spans)
    conversion.split_full_history_shards(args, actor, critic, spans, _parallel(dp_size=2), rollout_id=0)


@pytest.mark.parametrize("balance", [False, True])
def test_shared_critic_steps_do_not_enable_episode_aligned_sharding(monkeypatch, balance):
    args = _args(critic_context_mode="shared", balance_data=balance, critic_num_steps_per_rollout=4)
    actor, _, _ = _data()
    # The legacy balanced path requires an even number of sample rows.
    actor = {key: values[:-1] for key, values in actor.items()}
    monkeypatch.setattr(conversion, "can_precompute_dp_schedule", lambda *a: False)
    expected = conversion.split_train_data_by_dp_raw(args, deepcopy(actor), dp_size=2)
    actual = conversion.split_train_data_by_dp(args, deepcopy(actor), _parallel(dp_size=2))
    assert actual == expected
    assert all("micro_batch_indices" not in shard for shard in actual)


def test_shared_rollout_schedule_remains_selected(monkeypatch):
    args = _args(critic_context_mode="shared", critic_num_steps_per_rollout=4)
    actor, _, _ = _data()
    sentinel = [object()]
    monkeypatch.setattr(conversion, "can_precompute_dp_schedule", lambda *a: True)
    monkeypatch.setattr(conversion, "split_train_data_by_dp_scheduled_raw", lambda *a, **kw: sentinel)
    assert conversion.split_train_data_by_dp(args, actor, _parallel(dp_size=2)) is sentinel


@pytest.mark.parametrize(
    "overrides,parallel,match",
    [
        ({"critic_context_mode": "shared"}, {}, "requires.*full_history"),
        ({"global_batch_size": 3}, {}, "divisible"),
        ({"global_batch_size": 6}, {}, "complete logical"),
        ({"critic_num_steps_per_rollout": 3}, {}, "critic mini-batch"),
        ({"use_dynamic_batch_size": False}, {}, "dynamic-batch-size"),
        ({"max_tokens_per_gpu": 3}, {}, "row.*exceeds"),
        ({}, {"cp_size": 2}, "context parallel"),
        ({}, {"vpp_size": 2}, "virtual pipeline"),
    ],
)
def test_unsupported_layouts_fail_explicitly(overrides, parallel, match):
    actor, critic, spans = _data()
    with pytest.raises(ValueError, match=match):
        conversion.split_full_history_shards(
            _args(**overrides), actor, critic, spans, _parallel(dp_size=2, **parallel), rollout_id=0
        )


def test_invalid_span_fails_before_publishing_shards():
    actor, critic, spans = _data()
    spans[0] = (500, 0, 2)
    with pytest.raises(ValueError, match="Invalid full_history critic span"):
        conversion.split_full_history_shards(_args(), actor, critic, spans, _parallel(dp_size=2), rollout_id=0)


def test_flops_balance_uses_episode_costs(monkeypatch):
    actor, critic, spans = _data()
    lengths_seen = []

    def estimate(lengths, args):
        lengths_seen.extend(lengths)
        return sum(x * x for x in lengths)

    monkeypatch.setattr(conversion, "calculate_fwd_flops", estimate)
    conversion.split_full_history_shards(
        _args(balance_by_flops=True), actor, critic, spans, _parallel(dp_size=2), rollout_id=0
    )
    assert lengths_seen == list(map(len, critic["tokens"]))


@pytest.mark.parametrize(
    "rank_episode_lengths,expected_counts",
    [
        # Rank 0 needs two bins. Rank 1 splits its single packed bin to match.
        ([[[7, 4], [3]], [[3], [5]]], [2]),
        # Greedy packing would need three bins on rank 0. The two original
        # episodes fit and rank 1 has only two indivisible rows.
        ([[[2, 2, 6], [2, 3, 5]], [[10], [10]]], [2]),
    ],
)
def test_token_budget_and_dp_alignment(rank_episode_lengths, expected_counts):
    shards, partitions, episode_rows = [], [], []
    for rank_lengths in rank_episode_lengths:
        partition, tokens = [], []
        for lengths in rank_lengths:
            partition.append(len(episode_rows))
            episode_rows.append(list(range(len(tokens), len(tokens) + len(lengths))))
            tokens.extend([0] * length for length in lengths)
        partitions.append(partition)
        shards.append({"tokens": tokens})

    conversion._pack_shard_steps(shards, partitions, episode_rows, step_counts=[[2, 2]], budget=10)
    for shard in shards:
        assert shard["num_microbatches"] == expected_counts
        assert shard["num_rollouts"] == [4]
        bins = shard["micro_batch_indices"]
        assert sorted(i for group in bins for i in group) == list(range(len(shard["tokens"])))
        assert all(0 < sum(len(shard["tokens"][i]) for i in group) <= 10 for group in bins)


@pytest.mark.parametrize("mode", ["full_detach", "actor-summary"])
def test_actor_and_critic_pack_at_independent_recipe_limits(mode):
    segment_length = 75 * 1024
    actor = {"tokens": [range(segment_length)] * 2, "response_lengths": [1, 1], "rollout_ids": [0, 0]}
    if mode == "full_detach":
        critic = {"tokens": [range(2 * segment_length)], "response_lengths": [segment_length + 1], "rollout_ids": [0]}
        spans = [(0, 0, 1), (0, segment_length, 1)]
    else:
        critic = actor
        spans = [(0, 0, 1), (1, 0, 1)]
    args = _args(critic_context_mode=mode, global_batch_size=1, critic_num_steps_per_rollout=1,
                 max_tokens_per_gpu=120 * 1024, critic_max_tokens_per_gpu=150 * 1024)
    (actor_shard,), (critic_shard,) = conversion.split_full_history_shards(
        args, actor, critic, spans, _parallel(), rollout_id=0
    )
    assert actor_shard["micro_batch_indices"] == [[0], [1]]
    assert critic_shard["micro_batch_indices"] == [list(range(len(critic["tokens"])))]
    assert critic_shard["value_slices"] == spans

    if mode == "full_detach":
        args.critic_max_tokens_per_gpu -= 1
        with pytest.raises(ValueError, match="exceeds --critic-max-tokens-per-gpu=153599"):
            conversion.split_full_history_shards(args, actor, critic, spans, _parallel(), rollout_id=0)


def test_align_step_partition_bins_prevents_partial_batch_overflow():
    from miles.ray.rollout.train_data_conversion import _align_step_partition_bins
    from miles.utils.seqlen_balancing import first_fit_decreasing_pack

    budget = 196_608
    # Rank 0 has 8 episodes of 100k each (8 bins, sum 800k); Rank 1 has 7 episodes (sum 800k, 5 bins).
    lengths = [100_000] * 8 + [180_000, 180_000, 180_000, 180_000, 30_000, 30_000, 20_000]
    parts = [list(range(8)), list(range(8, 15))]
    aligned = _align_step_partition_bins(parts, lengths, budget)
    assert sorted(e for p in aligned for e in p) == list(range(15))
    min_rows = min(len(p) for p in aligned)
    for p in aligned:
        assert len(first_fit_decreasing_pack([lengths[e] for e in p], budget)) <= min_rows


def test_pack_rows_under_budget_recovers_from_ffd_suboptimality():
    from miles.ray.rollout.train_data_conversion import _pack_rows_under_budget
    from miles.utils.seqlen_balancing import first_fit_decreasing_pack

    budget = 100
    lengths = [52, 30, 28, 25, 25, 20, 20]
    assert len(first_fit_decreasing_pack(lengths, budget)) == 3
    bins = _pack_rows_under_budget(lengths, budget, target_bins=2)
    assert len(bins) == 2
    assert sorted(i for group in bins for i in group) == list(range(len(lengths)))
    assert all(sum(lengths[i] for i in group) <= budget for group in bins)


def test_align_actor_step_partitions_fixes_segment_count_imbalance():
    from miles.ray.rollout.train_data_conversion import _align_actor_step_partitions, _pack_rows_under_budget

    # Rank 0 has 4 single-segment episodes (4 actor rows); Rank 1 has 4 heavy 6-segment episodes (24 actor rows, 6 bins).
    siblings = [[i] for i in range(4)] + [list(range(4 + 6 * j, 4 + 6 * (j + 1))) for j in range(4)]
    actor_lengths = [10] * 4 + [25] * 24
    critic_lengths = [40] * 4 + [150] * 4
    step_partitions = [[[0, 1, 2, 3], [4, 5, 6, 7]]]
    aligned = _align_actor_step_partitions(step_partitions, siblings, actor_lengths, 100, critic_lengths, 200)
    rows = [[actor_lengths[i] for ep in aligned[0][r] for i in siblings[ep]] for r in range(2)]
    bins = [len(_pack_rows_under_budget(r, 100)) for r in rows]
    assert max(bins) <= min(len(r) for r in rows)
