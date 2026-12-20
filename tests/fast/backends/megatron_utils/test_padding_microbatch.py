from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from miles.backends.training_utils.data.rollout import DataIterator, get_batch, get_critic_train_schedule, get_data_iterator
from miles.backends.training_utils.loss.objective import compute_advantages_and_returns, get_values, loss_function
from miles.backends.training_utils.metrics.log_utils import compute_explained_variance_stats, explained_variance_from_stats
from miles.platforms import current_platform
from miles.ray.rollout.train_data_conversion import process_rollout_data_shard, split_full_history_shards
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args
from tests.fast.backends.training_utils.test_data import _parallel_state


@pytest.fixture
def cpu_state(monkeypatch):
    from miles.backends.training_utils import parallel

    state = _parallel_state(dp_size=6)
    monkeypatch.setattr(parallel, "_parallel_state", state)
    monkeypatch.setattr(current_platform, "current_device", lambda: torch.device("cpu"))
    return state


@pytest.mark.parametrize("mode", ["full_detach", "actor-summary"])
def test_partial_batch_executes_every_slot_and_ships_only_real_old_values(mode, cpu_state, monkeypatch):
    from miles.backends.megatron_utils import model as megatron

    n = 383
    length = 90_000
    args = make_args(
        critic_context_mode=mode,
        advantage_estimator="ppo",
        kl_coef=0.0,
        gamma=1.0,
        lambd=1.0,
        seed=42,
        allow_partial_train_step=True,
        balance_data=True,
        use_dynamic_batch_size=True,
        global_batch_size=384,
        max_tokens_per_gpu=163_840,
        critic_num_steps_per_rollout=8,
        data_pad_size_multiplier=8,
        use_rollout_entropy=False,
        enable_witness=False,
        micro_batch_size=1,
        seq_length=length,
        custom_megatron_before_log_prob_hook_path=None,
    )
    # Expanded views retain the production lengths without allocating 383 copies of the input.
    data = {
        "tokens": [torch.tensor(i * 4).expand(length) for i in range(n)],
        "response_lengths": [2] * n,
        "loss_masks": [torch.ones(2, dtype=torch.int)] * n,
        "critic_loss_weights": [1 + i / n for i in range(n)],
        "rollout_ids": list(range(n)),
        "rewards": [float(i % 3) for i in range(n)],
    }
    critic_data = dict(data)
    if mode == "full_detach":
        critic_data["critic_segment_lengths"] = [[length // 2] * 2] * n
    actor_data = dict(data)
    offsets = [i % 2 if mode == "full_detach" else 0 for i in range(n)]
    actor_data["response_lengths"] = [2 - offset for offset in offsets]
    actor_data["loss_masks"] = [mask[offset:] for mask, offset in zip(data["loss_masks"], offsets, strict=True)]
    actor, critic = split_full_history_shards(
        args,
        actor_data,
        critic_data,
        [(i, offset, 2 - offset) for i, offset in enumerate(offsets)],
        cpu_state.train_parallel_config(supports_precomputed_schedule=True),
        rollout_id=1,
    )
    for shards, counts, rollouts in ((actor, [64], [383]), (critic, [8] * 8, [48] * 7 + [47])):
        assert sorted(i for shard in shards for i in shard["partition"]) == list(range(n))
        assert sum(shard["micro_batch_indices"].count([]) for shard in shards) == 1
        for shard in shards:
            assert shard["num_microbatches"] == counts and shard["num_rollouts"] == rollouts
            rows = [i for group in shard["micro_batch_indices"] for i in group]
            assert sorted(rows) == list(range(len(shard["tokens"])))
            assert all(len(group) <= 1 for group in shard["micro_batch_indices"])
            assert shard["critic_loss_weights"] == [data["critic_loss_weights"][i] for i in shard["partition"]]

    counts = []

    def forward_only_engine(*, forward_step_func, data_iterator, model, num_microbatches, collect_non_loss_data, **_):
        assert collect_non_loss_data
        counts.append(num_microbatches)
        results = []
        for _ in range(num_microbatches):
            logits, callback = forward_step_func(data_iterator[0], model[0])
            results.append(callback(logits, non_loss_data=True))
        return results

    class ValueHead(torch.nn.Module):
        def forward(self, input_ids, loss_mask, **_):
            if input_ids.size(1) < length:
                assert loss_mask.count_nonzero() == 0
            return (input_ids + torch.arange(input_ids.size(1)) % 2).float().unsqueeze(-1)

    dumper = Mock()
    dumper.wrap_forward_step.side_effect = lambda fn: fn
    monkeypatch.setattr(megatron, "DumperMegatronUtil", lambda *a, **kw: dumper)
    monkeypatch.setattr(megatron, "get_model_config", lambda _: SimpleNamespace())
    monkeypatch.setattr(megatron, "get_forward_backward_func", lambda: forward_only_engine)
    monkeypatch.setattr(megatron.mpu, "is_pipeline_last_stage", lambda: True)
    rank = next(r for r, shard in enumerate(critic) if [] in shard["micro_batch_indices"])
    shard = process_rollout_data_shard(args, critic[rank])
    it, num_mb = get_data_iterator(args, None, shard)
    values = megatron.forward_only(get_values, args, [ValueHead()], it, num_mb, rollout_id=1)["values"]
    assert counts == [8] * 8
    assert [v.tolist() for v in values] == [[4 * i + 1, 4 * i] for i in shard["rollout_ids"]]
    shipped = [values[i][start : start + size].tolist() for i, start, size in shard["value_slices"]]
    assert shipped == [[4 * i + 1, 4 * i][offsets[i] :] for i in actor[rank]["rollout_ids"]]
    shard["values"] = values
    compute_advantages_and_returns(args, shard)
    returns = torch.cat(shard["returns"])
    residual = torch.tensor(shard["rewards"]).repeat_interleave(2) - torch.cat(values)
    assert torch.equal(returns, torch.tensor(shard["rewards"]).repeat_interleave(2))
    assert torch.equal(torch.cat(shard["advantages"]), residual)
    stats = compute_explained_variance_stats(shard["returns"], values, shard["loss_masks"])
    assert stats[0] == 2 * len(shard["rollout_ids"])
    assert explained_variance_from_stats(stats) == pytest.approx(1 - residual.var() / (returns.var() + 1e-5))
    train_it, train_counts, _ = get_critic_train_schedule(args, shard, rollout_id=1, num_rollouts=shard["num_rollouts"])
    assert train_counts == counts and train_it[0].micro_batch_indices == it[0].micro_batch_indices


@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("objective", ["value_loss", "policy_loss", "score_centering"])
@pytest.mark.parametrize("qkv_format", ["thd", "bshd"])
def test_padding_has_zero_gradient_and_normalizer(cpu_state, per_token, objective, qkv_format):
    data = {
        "tokens": [torch.tensor([2, 0, 1])],
        "loss_masks": [torch.tensor([1, 1])],
        "critic_segment_lengths": [[1, 2]],
        "critic_loss_weights": [3.0],
        "total_lengths": [3],
        "response_lengths": [2],
        "returns": [torch.ones(2)],
        "advantages": [torch.ones(2)],
    }
    if qkv_format == "bshd":
        data["max_seq_lens"] = [4]
        del data["critic_segment_lengths"]
    it = DataIterator(data, micro_batch_indices=[[0], []])
    keys = list(data)
    real = get_batch(it, keys, pad_multiplier=4, qkv_format=qkv_format)
    pad = get_batch(it, keys, pad_multiplier=4, qkv_format=qkv_format)
    assert real["input_loss_masks"].sum() == 2 and pad["input_loss_masks"].count_nonzero() == 0
    assert pad["response_lengths"] == [0]
    if qkv_format == "thd":
        assert pad["critic_segment_lengths"] == [[1]]
    assert not pad["critic_loss_weights"] and not pad["returns"] and not pad["advantages"]
    args = make_args(calculate_per_token_loss=per_token, loss_type=objective, qkv_format=qkv_format)
    head = torch.nn.Linear(1, 1 if objective == "value_loss" else 3)
    logits = head(pad["tokens"].float().unsqueeze(-1))
    logits.retain_grad()
    loss, count, metrics = loss_function(args, pad, 8, logits, apply_megatron_loss_scaling=True, num_rollouts=47)
    assert loss.item() == count.item() == 0 and metrics == {}
    loss.backward()
    assert torch.count_nonzero(logits.grad) == 0
    assert all(p.grad is not None and p.grad.count_nonzero() == 0 for p in head.parameters())


@pytest.mark.parametrize("per_token", [False, True])
def test_padded_optimizer_step_matches_unpadded_weighted_critic_step(cpu_state, per_token, monkeypatch):
    from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss

    from miles.backends.megatron_utils import model as megatron

    args = make_args(
        calculate_per_token_loss=per_token,
        loss_type="value_loss",
        critic_return_std_floor=0.075,
        data_pad_size_multiplier=4,
        enable_witness=False,
        micro_batch_size=1,
        seq_length=4,
        decoder_seq_length=None,
    )
    data = {
        "tokens": [torch.tensor([1, 2, 3]), torch.tensor([4, 5])],
        "total_lengths": [3, 2],
        "response_lengths": [2, 1],
        "loss_masks": [torch.tensor([1, 1]), torch.tensor([1])],
        "values": [torch.zeros(2), torch.zeros(1)],
        "returns": [torch.ones(2), torch.tensor([-1.0])],
        "critic_loss_weights": [2.0, 0.5],
    }
    head = torch.nn.Parameter(torch.tensor(0.5))
    observed = []

    def model(input_ids, **kwargs):
        return input_ids.unsqueeze(-1).float() * head

    def engine(*, forward_step_func, data_iterator, model, num_microbatches, **kwargs):
        metrics, losses, counts = [], [], []
        for _ in range(num_microbatches):
            output, callback = forward_step_func(data_iterator[0], model[0])
            loss, count = forward_step_calc_loss(
                model[0],
                output,
                callback,
                SimpleNamespace(calculate_per_token_loss=per_token, timers=None),
                None,
                False,
                num_microbatches,
                metrics,
                cp_group_size=1,
                is_last_stage=True,
            )
            losses.append(loss)
            counts.append(count)
        loss = sum(losses)
        if per_token:
            loss = loss / sum(counts)
        loss.backward()
        observed.append((loss.item(), head.grad.item(), int(sum(counts))))
        return metrics

    monkeypatch.setattr(megatron, "get_forward_backward_func", lambda: engine)
    dumper = SimpleNamespace(wrap_forward_step=lambda fn: fn)

    def step(schedule):
        head.grad = None
        it = DataIterator(data, micro_batch_indices=schedule)
        return megatron.run_forward_backward_pass(args, dumper, [it], [model], len(schedule), num_rollouts=47)

    real_metrics = step([[1, 0]])
    padded_metrics = step([[1, 0], []])
    assert observed[0] == observed[1]
    assert observed[0][1] != 0 and observed[0][2] == (3 if per_token else 1)
    assert len(real_metrics) == len(padded_metrics) == 1
    assert real_metrics[0]["keys"] == padded_metrics[0]["keys"]
    assert torch.equal(real_metrics[0]["values"], padded_metrics[0]["values"])
    assert padded_metrics[0]["values"][0] == (3 if per_token else 2)


@pytest.mark.parametrize("forward_only,pp,overlap,role,chunks,graph,expected_cache", [
    (False, 1, False, "critic", 1, "none", True),
    (True, 1, False, "critic", 1, "none", False),
    (False, 2, False, "critic", 1, "none", False),
    (False, 1, True, "critic", 1, "none", False),
    (False, 1, False, "actor", 1, "none", False),
    (False, 1, False, "critic", 2, "none", False),
    (False, 1, False, "critic", 1, "local", False),
])
def test_detached_fa4_cache_scope_and_microbatch_lifetime(monkeypatch, forward_only, pp, overlap, role, chunks, graph, expected_cache):
    from miles.backends.megatron_utils import model as megatron
    from miles_plugins.models import detached_fa4

    args = make_args(
        critic_context_mode="full_detach", loss_type="value_loss", data_pad_size_multiplier=1, enable_witness=False,
        micro_batch_size=1, seq_length=2, decoder_seq_length=None, trainer_role=role,
    )
    monkeypatch.setattr(megatron.mpu, "get_pipeline_model_parallel_world_size", lambda: pp)
    config = SimpleNamespace(overlap_moe_expert_parallel_comm=overlap, cuda_graph_impl=graph)
    monkeypatch.setattr(megatron, "get_model_config", lambda _: config)
    monkeypatch.setattr(megatron, "get_packed_seq_params", lambda *_: None)
    monkeypatch.setattr(megatron, "get_batch", lambda iterator, *a, **kw: next(iterator))
    layer = torch.nn.Identity()
    layer._fa4_replay = None

    def model(**kwargs):
        assert layer._fa4_replay is None
        capture = detached_fa4.capture_layers()
        assert (capture is not None) == expected_cache
        if capture is not None:
            capture.add(layer)
            layer._fa4_replay = torch.ones(1)
        return kwargs["input_ids"]

    def schedule(*, forward_step_func, data_iterator, model, num_microbatches, **kw):
        # Simulate a layer whose backward did not consume the slot on either microbatch.
        for _ in range(num_microbatches):
            forward_step_func(data_iterator[0], model[0])
        return []

    monkeypatch.setattr(megatron, "get_forward_backward_func", lambda: schedule)
    batch = {"tokens": torch.ones(2), "input_loss_masks": None, "multimodal_train_inputs": None}
    batches = iter([batch, {**batch, "is_padding_microbatch": True}])
    dumper = SimpleNamespace(wrap_forward_step=lambda fn: fn)
    megatron.run_forward_backward_pass(args, dumper, [batches], [model] * chunks, 2, 1, forward_only=forward_only)
    assert layer._fa4_replay is None and detached_fa4.capture_layers() is None
