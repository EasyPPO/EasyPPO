"""Real torch gradients with CPU reference kernels at the optional TE/FLA boundary.

The production layer classes are loaded from their AST because the CPU test
image has no Megatron/TE/FLA. GPU tests exercise those actual kernels separately.
"""

import ast
import copy
import logging
import weakref
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, make_dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from miles_plugins.models import detached_fa4
from miles_plugins.models.detached_memory import (
    MemorySegment,
    detached_attention,
    detached_stateful_segments,
    memory_segments,
)

ROOT = Path(__file__).resolve().parents[3]


def _load_class(path, name, namespace):
    tree = ast.parse((ROOT / path).read_text())
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / path), "exec"), namespace)
    return namespace[name]


def _packed(lengths=((2, 3), (3,)), *, padding=1):
    cu = [0]
    for own in lengths:
        cu.append(cu[-1] + sum(own))
    if padding:
        cu.append(cu[-1] + padding)
    return SimpleNamespace(
        critic_segment_lengths=lengths,
        cu_seqlens_host=tuple(cu),
        cu_seqlens_q=torch.tensor(cu, dtype=torch.int32),
        qkv_format="thd",
    )


def _attention(q, k, v):
    # Explicit bottom-right alignment is also an oracle for the TE mask choice.
    mask = torch.arange(k.shape[0])[None, :] <= torch.arange(q.shape[0])[:, None] + k.shape[0] - q.shape[0]
    return F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=mask, enable_gqa=True
    ).transpose(0, 1)


class _Mask(Enum):
    causal = 1
    causal_bottom_right = 2


class _NativeTE(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(context_parallel_size=1)
        self.flash_attention = nn.Identity()
        self.calls = []

    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        *,
        attn_mask_type,
        attention_bias=None,
        packed_seq_params=None,
        **kwargs
    ):
        self.calls.append((query.shape, key.shape, attn_mask_type, packed_seq_params, kwargs))
        if packed_seq_params is not None:
            cu = packed_seq_params.cu_seqlens_host
            outputs = [_attention(query[a:b], key[a:b], value[a:b]) for a, b in zip(cu[:-1], cu[1:], strict=True)]
            return torch.cat(outputs).flatten(1)
        assert query.ndim == key.ndim == value.ndim == 4
        assert attn_mask_type == _Mask.causal_bottom_right
        assert all(tensor.storage_offset() == 0 for tensor in (query, key, value))
        return _attention(query[:, 0], key[:, 0], value[:, 0]).flatten(1).unsqueeze(1)


def _memory_attention():
    causal_cls = _load_class(
        "miles_plugins/models/qwen3_5_memory.py",
        "QwenCausalDotProductAttention",
        dict(torch=torch, TEDotProductAttention=_NativeTE),
    )
    cls = _load_class(
        "miles_plugins/models/qwen3_5_memory.py",
        "DetachedMemoryDotProductAttention",
        dict(
            torch=torch,
            QwenCausalDotProductAttention=causal_cls,
            AttnMaskType=_Mask,
            memory_segments=memory_segments,
            detached_attention=detached_attention,
            detached_fa4=detached_fa4,
            logger=logging.getLogger(__name__),
        ),
    )
    return cls()


@pytest.mark.parametrize("offset,strided", [(0, False), (3, False), (3, True)])
def test_attention_forward_preserves_prefix_values_and_stops_history_gradients(offset, strided):
    torch.manual_seed(17)
    step = 2 if strided else 1
    q, k, v = [
        torch.randn(9 + offset, heads, 3 * step, dtype=torch.double)[offset:, :, ::step].requires_grad_()
        for heads in (4, 2, 2)
    ]
    packed = _packed()
    layer = _memory_attention()
    output = layer(q, k, v, None, _Mask.causal, packed_seq_params=packed)
    reference = torch.cat([_attention(q[a:b], k[a:b], v[a:b]) for a, b in ((0, 5), (5, 8), (8, 9))])
    torch.testing.assert_close(output, reference.flatten(1))
    output[2:5].square().sum().backward()
    assert torch.count_nonzero(k.grad[:2]) == torch.count_nonzero(v.grad[:2]) == 0
    assert torch.count_nonzero(k.grad[2:5]) > 0 and torch.count_nonzero(v.grad[2:5]) > 0
    assert torch.count_nonzero(q.grad[2:5]) > 0
    # Each local TP head partition stays local; the prefix only changes token length.
    assert [call[0][:3] for call in layer.calls] == [(2, 1, 4), (3, 1, 4), (3, 1, 4), (1, 1, 4)]
    assert [call[1][0] for call in layer.calls] == [2, 5, 3, 1]


@pytest.mark.parametrize("base_offset", [0, 3])
def test_packed_prefixes_share_episode_storage_and_match_suffix_only_gradients(base_offset):
    packed = _packed(((2, 3, 1), (3, 1, 2)), padding=2)
    segments = memory_segments(packed, 14)
    generator = torch.Generator().manual_seed(25)
    inputs = [torch.randn(14 + base_offset, heads, 3, dtype=torch.double, generator=generator)[base_offset:]
              .requires_grad_() for heads in (4, 2, 2)]
    q, k, v = [tensor.detach().clone().requires_grad_() for tensor in inputs]
    reference = []
    for segment in segments:
        a, b, ep = segment.start, segment.end, segment.episode_start
        reference.append(_attention(q[a:b], torch.cat((k[ep:a].detach(), k[a:b])),
                                    torch.cat((v[ep:a].detach(), v[a:b]))))
    reference = torch.cat(reference)

    storage = []
    def attend(query, key, value):
        assert key.storage_offset() == value.storage_offset() == 0
        storage.append((key.data_ptr(), value.data_ptr()))
        return _attention(query, key, value)

    result = detached_attention(*inputs, segments, attend)
    assert len(set(storage[:3])) == len(set(storage[3:6])) == 1
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    grad = torch.randn(result.shape, dtype=result.dtype, generator=generator)
    reference.backward(grad)
    result.backward(grad)
    for actual, expected in zip(inputs, (q, k, v), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)


def test_attention_without_metadata_delegates_native_arguments_unchanged():
    layer = _memory_attention()
    packed = _packed()
    packed.critic_segment_lengths = None
    q = torch.randn(9, 2, 3)
    output = layer(q, q, q, None, _Mask.causal, packed_seq_params=packed, num_splits=1)
    assert len(layer.calls) == 1
    assert layer.calls[0][2:] == (_Mask.causal, packed, {"num_splits": 1})
    assert output.shape == (9, 6)


@pytest.mark.parametrize(
    "mask,window,version,head_dim,arch,expected",
    [
        ("causal_bottom_right", (-1, 0), 4, 256, (10, 0), (None, 0)),
        ("padding_causal", (-1, 0), 4, 256, (10, 0), (None, 0)),
        ("padding", (-1, 0), 4, 256, (10, 0), (-1, 0)),
        ("causal_bottom_right", (128, 0), 4, 256, (10, 0), (128, 0)),
        ("causal_bottom_right", (-1, 0), 3, 256, (10, 0), (-1, 0)),
        ("causal_bottom_right", (-1, 0), 4, 128, (10, 0), (-1, 0)),
        ("causal_bottom_right", (-1, 0), 4, 256, (9, 0), (-1, 0)),
    ],
)
def test_fa4_window_at_flash_dispatch(monkeypatch, mask, window, version, head_dim, arch, expected):
    layer = _memory_attention()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: arch)
    monkeypatch.setattr(layer.flash_attention, "forward", lambda q, **kwargs: kwargs["window_size"])
    assert layer.flash_attention(
        torch.empty((8, 2, head_dim) if mask == "padding_causal" else (8, 1, 2, head_dim)),
        attn_mask_type=mask,
        window_size=window,
        flash_attention_backend=SimpleNamespace(major=version),
    ) == expected


@pytest.mark.parametrize("reentrant", [False, True])
def test_attention_checkpoint_replays_with_no_persistent_memory(reentrant):
    torch.manual_seed(20)
    layer = _memory_attention()
    packed = _packed()
    inputs = [torch.randn(9, 2, 3, requires_grad=True) for _ in range(3)]

    def forward(*inputs):
        return layer(*inputs, None, _Mask.causal, packed_seq_params=packed)

    plain = forward(*inputs)
    expected = torch.autograd.grad(plain.square().sum(), inputs)
    replay = checkpoint(forward, *inputs, use_reentrant=reentrant)
    replay.square().sum().backward()
    torch.testing.assert_close(replay, plain)
    for value, grad in zip(inputs, expected, strict=True):
        torch.testing.assert_close(value.grad, grad)
    torch.testing.assert_close(forward(*inputs), plain)


def _conv_reference(x, weight, bias=None, initial_state=None, output_final_state=False, activation="silu", **kwargs):
    channels, width = weight.shape
    previous = x.new_zeros(1, channels, width) if initial_state is None else initial_state
    history = torch.cat((previous.transpose(1, 2), x), dim=1)
    extended = history[:, -(x.shape[1] + width - 1) :]
    result = F.conv1d(extended.transpose(1, 2), weight[:, None], bias, groups=channels).transpose(1, 2)
    if activation is not None:
        result = F.silu(result)
    return result, history[:, -width:].transpose(1, 2) if output_final_state else None


def _delta_reference(q, k, v, g, beta, initial_state=None, output_final_state=False, **kwargs):
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    if q.shape[2] != v.shape[2]:
        q, k = (value.repeat_interleave(v.shape[2] // q.shape[2], dim=2) for value in (q, k))
    state = q.new_zeros(1, q.shape[2], q.shape[3], v.shape[3]) if initial_state is None else initial_state
    outputs = []
    for t in range(q.shape[1]):
        state = state * g[:, t].exp()[..., None, None]
        prediction = torch.einsum("bhk,bhkv->bhv", k[:, t], state)
        update = beta[:, t, :, None] * (v[:, t] - prediction)
        state = state + k[:, t, :, :, None] * update[..., None, :]
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state) / q.shape[-1] ** 0.5)
    return torch.stack(outputs, dim=1), state if output_final_state else None


def _varlen_kernel(kernel, *inputs, cu_seqlens=None, **kwargs):
    if cu_seqlens is None:
        return kernel(*inputs, **kwargs)
    cu = cu_seqlens.tolist()
    outputs = []
    for a, b in zip(cu[:-1], cu[1:], strict=True):
        sliced = {key: value[:, a:b] if key in ("g", "beta") else value for key, value in kwargs.items()}
        result, _ = kernel(*(value[:, a:b] for value in inputs), **sliced)
        outputs.append(result)
    return torch.cat(outputs, dim=1), None


class _Conv(nn.Conv1d):
    activation = "silu"
    backend = "triton"

    def forward(self, x, cu_seqlens=None, **kwargs):
        return _varlen_kernel(
            _conv_reference, x, cu_seqlens=cu_seqlens, weight=self.weight.squeeze(1), bias=self.bias
        )[0]


class _Norm(nn.Module):
    def forward(self, x, z):
        return F.rms_norm(x, (x.shape[-1],)) * F.silu(z)


def _gdn(num_k_heads=1, num_v_heads=2):
    scope = dict(
        torch=torch,
        nn=nn,
        F=F,
        NamedTuple=NamedTuple,
        abstractmethod=abstractmethod,
        ABC=ABC,
        MegatronModule=nn.Module,
        LinearAttnHeads=object,
        detached_stateful_segments=detached_stateful_segments,
        causal_conv1d=_conv_reference,
        gdn_kernel=lambda backend: lambda *a, **kw: _varlen_kernel(_delta_reference, *a, **kw),
        copy_to_tensor_model_parallel_region=lambda value, **kw: value,
        rms_norm_gated=lambda x, z, weight, bias, activation, eps: F.rms_norm(x, (x.shape[-1],), weight, eps)
        * F.silu(z),
    )
    path = ROOT / "miles_plugins/models/linear_attn.py"
    names = {"gdn_recurrence", "Projections", "LinearAttention", "GatedDeltaNet"}
    nodes = [n for n in ast.parse(path.read_text()).body if getattr(n, "name", None) in names]
    # The source uses postponed annotations for optional Megatron-only types.
    import __future__

    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]), str(path), "exec", flags=__future__.annotations.compiler_flag
        ),
        scope,
    )
    cls = _load_class("miles_plugins/models/qwen3_5.py", "Qwen3_5GatedDeltaNet", scope)
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    value_dim = num_v_heads * 2
    qkv_dim = num_k_heads * 4 + value_dim
    model.local = SimpleNamespace(
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=2,
        head_v_dim=2,
        group_value_dim=value_dim // num_k_heads,
    )
    model.heads = model.local
    model.backend, model.tp_group = "fla", None
    model.in_proj_widths = (qkv_dim, value_dim, num_v_heads, num_v_heads)
    model.in_proj_padding = -sum(model.in_proj_widths) % 8
    model.in_proj_qkv, model.in_proj_z = nn.Linear(4, qkv_dim, bias=False), nn.Linear(4, value_dim, bias=False)
    model.in_proj_a, model.in_proj_b = nn.Linear(4, num_v_heads, bias=False), nn.Linear(4, num_v_heads, bias=False)
    model.conv1d = _Conv(qkv_dim, qkv_dim, 3, groups=qkv_dim, bias=False)
    model.A_log = nn.Parameter(torch.zeros(num_v_heads))
    model.dt_bias = nn.Parameter(torch.zeros(num_v_heads))
    model.out_proj, model.norm = nn.Linear(value_dim, 4, bias=False), nn.RMSNorm(2, eps=1e-6)
    model.norm.bias = None
    model.norm_eps, model.norm_activation = 1e-6, "silu"
    return model.double()


def _run_gdn(model, x, cu_seqlens, packed=None):
    core = model(x, cu_seqlens, segments=memory_segments(packed, x.shape[1]))
    return model.out_proj(core)


def test_gdn_split_preserves_multiple_group_major_value_heads():
    model = _gdn(num_k_heads=2, num_v_heads=6)
    q, k, v = model.split_qkv(torch.arange(20, dtype=torch.double).reshape(1, 1, 20))
    torch.testing.assert_close(q[0, 0], torch.tensor([[0, 1], [10, 11]], dtype=torch.double))
    torch.testing.assert_close(k[0, 0], torch.tensor([[2, 3], [12, 13]], dtype=torch.double))
    torch.testing.assert_close(
        v[0, 0], torch.tensor([[4, 5], [6, 7], [8, 9], [14, 15], [16, 17], [18, 19]], dtype=torch.double)
    )


def test_gdn_detached_memory_uses_triton_when_regular_conv_defaults_to_mix(monkeypatch):
    torch.manual_seed(25)
    model, packed = _gdn(num_k_heads=2, num_v_heads=6), _packed(((1, 1, 3), (3,)))
    model.conv1d.backend = "mix"
    backends = []

    def capture_conv(*args, **kwargs):
        backends.append(kwargs["backend"])
        return _conv_reference(*args, **kwargs)

    monkeypatch.setitem(model.memory_core.__func__.__globals__, "causal_conv1d", capture_conv)
    x = torch.randn(1, 9, 4, dtype=torch.double, requires_grad=True)
    memory = _run_gdn(model, x, packed.cu_seqlens_q, packed)
    native = _run_gdn(model, x, packed.cu_seqlens_q)
    torch.testing.assert_close(memory, native)
    assert backends == ["triton"] * 5
    assert model.conv1d.backend == "mix"
    grad = torch.autograd.grad(memory[:, 2:5].square().sum(), x)[0]
    assert torch.count_nonzero(grad[:, :2]) == 0
    assert torch.count_nonzero(grad[:, 2:5]) > 0


@pytest.mark.parametrize("num_k_heads,num_v_heads", [(1, 2), (2, 6)])
def test_gdn_preserves_conv_and_recurrent_values_but_detaches_both_states(num_k_heads, num_v_heads):
    torch.manual_seed(23)
    model, packed = _gdn(num_k_heads, num_v_heads), _packed(((1, 1, 3), (3,)))
    x = torch.randn(1, 9, 4, dtype=torch.double, requires_grad=True)
    memory = _run_gdn(model, x, packed.cu_seqlens_q, packed)
    native = _run_gdn(model, x, packed.cu_seqlens_q)
    torch.testing.assert_close(memory, native)
    grad = torch.autograd.grad(memory[:, 2:5].square().sum(), x, retain_graph=True)[0]
    assert torch.count_nonzero(grad[:, :2]) == 0
    assert torch.count_nonzero(grad[:, 2:5]) > 0
    native_grad = torch.autograd.grad(native[:, 2:5].square().sum(), x)[0]
    assert torch.count_nonzero(native_grad[:, :2]) > 0
    # Changing a previous episode must never affect the next episode or padding.
    changed = x.detach().clone()
    changed[:, :5] += 3
    torch.testing.assert_close(_run_gdn(model, changed, packed.cu_seqlens_q, packed)[:, 5:], memory[:, 5:])


@pytest.mark.parametrize("reentrant", [False, True])
@pytest.mark.parametrize("num_k_heads,num_v_heads", [(1, 2), (2, 6)])
def test_gdn_checkpoint_preserves_parameter_and_input_gradients(reentrant, num_k_heads, num_v_heads):
    torch.manual_seed(29)
    model, packed = _gdn(num_k_heads, num_v_heads), _packed(((1, 1, 3), (3,)))
    x = torch.randn(1, 9, 4, dtype=torch.double, requires_grad=True)

    def forward(value):
        return _run_gdn(model, value, packed.cu_seqlens_q, packed)

    plain = forward(x)
    plain.square().sum().backward()
    expected_x = x.grad.clone()
    expected_parameters = [parameter.grad.clone() for parameter in model.parameters()]
    model.zero_grad(set_to_none=True)
    x.grad = None
    replay = checkpoint(forward, x, use_reentrant=reentrant)
    replay.square().sum().backward()
    torch.testing.assert_close(plain, replay)
    torch.testing.assert_close(x.grad, expected_x)
    for parameter, grad in zip(model.parameters(), expected_parameters, strict=True):
        torch.testing.assert_close(parameter.grad, grad)


def test_segment_metadata_isolates_padding_and_rejects_incomplete_coverage():
    assert memory_segments(_packed(), 9) == (
        MemorySegment(0, 2, 0),
        MemorySegment(2, 5, 0),
        MemorySegment(5, 8, 5),
        MemorySegment(8, 9, 8),
    )
    bad = _packed()
    bad.critic_segment_lengths = ((2, 2), (3,))
    with pytest.raises(ValueError, match="cover their episode"):
        memory_segments(bad, 9)


def test_packed_metadata_ingress_freezes_segment_lengths_for_recompute():
    path = ROOT / "miles/backends/megatron_utils/parallel.py"
    names = {"PackedSeqParamsWithHostCuSeqlens", "get_packed_seq_params"}
    nodes = [node for node in ast.parse(path.read_text()).body if getattr(node, "name", None) in names]
    base = make_dataclass(
        "PackedSeqParams",
        [
            (name, object)
            for name in (
                "cu_seqlens_q",
                "cu_seqlens_kv",
                "max_seqlen_q",
                "max_seqlen_kv",
                "qkv_format",
                "total_tokens",
            )
        ],
    )
    namespace = dict(dataclass=dataclass, field=field, PackedSeqParams=base, torch=torch, Namespace=SimpleNamespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    source = [[2, 3], [3]]
    batch = dict(
        cu_seqlens=torch.tensor([0, 5, 8, 9]),
        cu_seqlens_host=(0, 5, 8, 9),
        max_seqlen=5,
        critic_segment_lengths=source,
    )
    packed = namespace["get_packed_seq_params"](batch, SimpleNamespace(qkv_format="thd"))
    source[0][0] = 100
    assert packed.critic_segment_lengths == ((2, 3), (3,))
    assert memory_segments(packed, 9)[-1] == MemorySegment(8, 9, 8)
    del batch["critic_segment_lengths"]
    assert namespace["get_packed_seq_params"](batch, SimpleNamespace(qkv_format="thd")).critic_segment_lengths is None


@pytest.mark.parametrize("mode", ["shared", "actor-summary", "full_detach"])
@pytest.mark.parametrize("role", [None, "actor", "critic"])
def test_qwen_spec_only_installs_memory_core_for_full_detach(mode, role):
    path = ROOT / "miles_plugins/models/qwen3_5.py"
    node = next(node for node in ast.parse(path.read_text()).body if getattr(node, "name", None) == "get_qwen3_5_spec")
    native_core, memory_core, linear_attention = object(), object(), object()
    seed = SimpleNamespace(
        layer_specs=[
            SimpleNamespace(
                submodules=SimpleNamespace(
                    self_attention=SimpleNamespace(submodules=SimpleNamespace(core_attention=native_core))
                )
            )
            for _ in range(2)
        ]
    )
    module_spec = make_dataclass("ModuleSpec", [("module", object), ("params", object, field(default=None))])
    namespace = dict(
        copy=copy,
        ModuleSpec=module_spec,
        get_gpt_decoder_block_spec=lambda *_args, **_kwargs: seed,
        get_num_layers_to_build=lambda *_args, **_kwargs: 2,
        get_transformer_layer_offset=lambda *_args, **_kwargs: 0,
        AutoConfig=SimpleNamespace(
            from_pretrained=lambda *_args, **_kwargs: SimpleNamespace(
                layer_types=["linear_attention", "full_attention"]
            )
        ),
        _get_text_config=lambda value: value,
        Attention=linear_attention,
        DetachedMemoryDotProductAttention=memory_core,
        QwenCausalDotProductAttention=object(),
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    config = SimpleNamespace(num_layers=2, pipeline_model_parallel_layout=None)
    args = SimpleNamespace(num_experts=0, hf_checkpoint="unused", critic_context_mode=mode)
    if role is not None:
        args.trainer_role = role
    result = namespace["get_qwen3_5_spec"](args, config, None)
    assert result.layer_specs[0].submodules.self_attention.module is linear_attention
    core = result.layer_specs[1].submodules.self_attention.submodules.core_attention
    if mode == "shared":
        assert core is native_core
    elif mode == "full_detach" and role != "actor":
        assert core is memory_core
    else:
        assert core is namespace["QwenCausalDotProductAttention"]


def _reference_varlen_kernels(calls):
    # Use the kernel contract explicitly: the diagonal backward consumes the
    # full softmax normalizer and output even though it visits fewer pairs.
    def blocks(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal):
        assert causal and cu_seqlens_q.dtype == torch.int32 and torch.equal(cu_seqlens_q, cu_seqlens_k)
        assert int(cu_seqlens_q.diff().max()) == max_seqlen_q == max_seqlen_k
        assert all(t.is_contiguous() and t.storage_offset() == 0 for t in (q, k, v))
        groups = q.shape[1] // k.shape[1]
        for a, b in zip(cu_seqlens_q.tolist()[:-1], cu_seqlens_q.tolist()[1:], strict=True):
            idx = slice(a, b)
            qb, kb, vb = (t[idx].transpose(0, 1) for t in (q, k, v))
            kb, vb = (t.repeat_interleave(groups, dim=0) for t in (kb, vb))
            scores = (qb @ kb.mT) * softmax_scale
            yield idx, qb, kb, vb, scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)

    def forward(q, k, v, *, return_lse, **kwargs):
        calls.append(("fwd", return_lse, kwargs["cu_seqlens_q"].tolist()))
        out, lse = [], []
        for _, _, _, vb, scores in blocks(q, k, v, **kwargs):
            out.append((scores.softmax(-1) @ vb).transpose(0, 1))
            lse.append(scores.logsumexp(-1))
        return torch.cat(out), torch.cat(lse, dim=1) if return_lse else None

    def backward(q, k, v, out, dout, lse, **kwargs):
        calls.append(("bwd", kwargs["cu_seqlens_q"].tolist()))
        dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
        for idx, qb, kb, vb, scores in blocks(q, k, v, **kwargs):
            prob = (scores - lse[:, idx, None]).exp()
            dy, y = (t[idx].transpose(0, 1) for t in (dout, out))
            ds = prob * ((dy @ vb.mT) - (dy * y).sum(-1, keepdim=True)) * kwargs["softmax_scale"]
            dq[idx] = (ds @ kb).transpose(0, 1)
            for grad, expanded in ((dk, ds.mT @ qb), (dv, prob.mT @ dy)):
                grad[idx] = expanded.reshape(k.shape[1], -1, *expanded.shape[1:]).sum(1).transpose(0, 1)
        return dq, dk, dv

    return forward, backward


@pytest.mark.parametrize("cache_enabled", [False, True])
@pytest.mark.parametrize("mode", ["values", "single_segment", "detached"])
@pytest.mark.parametrize("stride", [1, 2])
def test_varlen_checkpoint_matches_reference(monkeypatch, mode, stride, cache_enabled):
    detached = mode == "detached"
    layer = _memory_attention()
    calls = []
    monkeypatch.setattr(layer, "_fa4_kernels", lambda *args: _reference_varlen_kernels(calls))

    def split(mode, native, *args, **kwargs):
        dq, dk, dv = native(*args, **kwargs)
        calls[-1] = (mode, kwargs["cu_seqlens_q"].tolist())
        return (dq, None, None) if mode == "dq" else (None, dk, dv)

    monkeypatch.setattr(detached_fa4, "split_backward", split)
    packed = _packed(((2, 1, 3), (3,), (2, 3)), padding=2)
    packed.cu_seqlens_kv = packed.cu_seqlens_q.clone()
    packed.max_seqlen_q = packed.max_seqlen_kv = 6
    episodes = list(packed.cu_seqlens_host)
    if mode == "values":
        packed.critic_segment_lengths = None
    elif mode == "single_segment":
        packed.critic_segment_lengths = ((6,), (3,), (5,))
    generator = torch.Generator().manual_seed(78)
    inputs = [torch.randn(17, h, 4 * stride, dtype=torch.double, generator=generator)[1:, :, ::stride]
              .requires_grad_() for h in (4, 2, 2)]
    segments = memory_segments(packed, 16)
    if detached:
        ref = detached_attention(*inputs, segments, _attention)
    else:
        ref = torch.cat([_attention(*(x[a:b] for x in inputs)) for a, b in zip(episodes[:-1], episodes[1:], strict=True)])
    probe = torch.randn(ref.shape, dtype=ref.dtype, generator=generator)
    expected = torch.autograd.grad(ref, inputs, probe)

    def forward(*values):
        return layer(*values, None, _Mask.causal, packed_seq_params=packed)

    with detached_fa4.detached_fa4_recompute_cache() if cache_enabled else nullcontext():
        replay = checkpoint(forward, *inputs, use_reentrant=True)
        torch.testing.assert_close(replay, ref.flatten(1), rtol=1e-12, atol=1e-12)
        replay.backward(probe.flatten(1))
    for x, grad in zip(inputs, expected, strict=True):
        torch.testing.assert_close(x.grad, grad, rtol=1e-12, atol=1e-12)
    assert calls == [
        *([] if cache_enabled and detached else [("fwd", False, episodes)]),
        ("fwd", True, episodes),
        ("dq" if detached else "bwd", episodes),
        *([("dkdv", [0, 2, 3, 6, 9, 11, 14, 16])] if detached else []),
    ]


def test_recompute_replays_each_microbatch_on_the_backward_thread(monkeypatch):
    layer = _memory_attention()
    calls = []
    packed = _packed()
    kernels = _reference_varlen_kernels(calls)
    monkeypatch.setattr(layer, "_fa4_kernels", lambda *_: kernels)
    monkeypatch.setattr(detached_fa4, "split_backward", lambda mode, native, *a, **kw: native(*a, **kw))

    def forward(q, k, v):
        return layer(q, k, v, None, _Mask.causal, packed_seq_params=packed)

    with detached_fa4.detached_fa4_recompute_cache() as next_microbatch, ThreadPoolExecutor(1) as worker:
        for _ in range(2):
            next_microbatch()
            inputs = [torch.randn(9, 2, 4, requires_grad=True) for _ in range(3)]
            expected = forward(*inputs)
            grads = torch.autograd.grad(expected.sum(), inputs)
            calls.clear()
            actual = checkpoint(forward, *inputs, use_reentrant=True)
            worker.submit(actual.sum().backward).result()
            torch.testing.assert_close(actual, expected)
            for x, grad in zip(inputs, grads, strict=True):
                torch.testing.assert_close(x.grad, grad)
            assert [c[0] for c in calls] == ["fwd", "bwd", "bwd"]
            assert layer._fa4_replay is None


def test_recompute_cache_drops_unconsumed_microbatch_and_releases_tensors_on_exception(monkeypatch):
    layer = _memory_attention()
    calls = []
    monkeypatch.setattr(layer, "_fa4_kernels", lambda *_: _reference_varlen_kernels(calls))
    packed = _packed()

    def forward():
        x = torch.randn(9, 2, 4, requires_grad=True)
        return layer(x, x, x, None, _Mask.causal, packed_seq_params=packed)

    with pytest.raises(RuntimeError, match="interrupted"):
        with detached_fa4.detached_fa4_recompute_cache() as next_microbatch:
            with torch.no_grad():
                forward()
            old_out = weakref.ref(layer._fa4_replay[1][0])
            next_microbatch()
            assert old_out() is None
            # An uncheckpointed layer with identical boundaries must use its own inputs.
            plain = forward()
            assert plain.requires_grad and len(calls) == 2
            with torch.no_grad():
                forward()
            stale_lse = weakref.ref(layer._fa4_replay[1][1])
            raise RuntimeError("interrupted")

    assert layer._fa4_replay is None and stale_lse() is None
    with torch.no_grad():
        forward()
    layer.eval()
    with detached_fa4.detached_fa4_recompute_cache(), torch.no_grad():
        forward()
        assert layer._fa4_replay is None
    assert [call[1] for call in calls] == [True, True, True, False, False]


def test_repeated_capture_of_shared_layer_falls_back_for_the_microbatch(monkeypatch):
    layer = _memory_attention()
    calls = []
    kernels = _reference_varlen_kernels(calls)
    monkeypatch.setattr(layer, "_fa4_kernels", lambda *_: kernels)
    packed = _packed()
    x = torch.randn(9, 2, 4, requires_grad=True)

    def forward(x):
        return layer(x, x, x, None, _Mask.causal, packed_seq_params=packed)

    with detached_fa4.detached_fa4_recompute_cache():
        with torch.no_grad():
            first = forward(x)
            second = forward(x + 10)
        torch.testing.assert_close(forward(x), first)
        torch.testing.assert_close(forward(x + 10), second)
    assert [c[1] for c in calls] == [True, False, True, True]


@pytest.mark.parametrize("mismatch", ["episode", "segment", "dtype", "max_length"])
def test_recompute_cache_checks_inputs_before_replay(mismatch, caplog):
    layer = _memory_attention()
    x = torch.randn(6, 2, 4, requires_grad=True)
    calls = []
    kernels = _reference_varlen_kernels(calls)

    def bounds(values):
        cu = torch.tensor(values, dtype=torch.int32)
        return cu, int(cu.diff().max())

    ep, seg = bounds([0, 2, 6]), bounds([0, 1, 2, 4, 6])
    with detached_fa4.detached_fa4_recompute_cache():
        with torch.no_grad():
            layer._varlen(x, x, x, ep, seg, kernels)
        if mismatch == "episode":
            ep = bounds([0, 4, 6])
        elif mismatch == "segment":
            seg = bounds([0, 2, 3, 4, 6])
        elif mismatch == "dtype":
            x = x.double()
        else:
            seg = (seg[0], seg[1] + 1)
        # Distinct values make accidental reuse visible even if all shapes agree.
        y = x + 10
        actual = layer._varlen(y, y, y, ep, seg, kernels)
        assert layer._fa4_replay is None
    assert "Recomputing attention" in caplog.text and len(calls) == 2
    expected = layer._varlen(y, y, y, ep, seg, kernels)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("lengths,expected_calls", [(((2, 3), (3,)), 1), (((3, 2), (3,)), 2)])
def test_replay_validates_host_segment_boundaries_without_tensor_comparisons(monkeypatch, lengths, expected_calls):
    layer = _memory_attention()
    calls = []

    def fwd(q, k, v, **kwargs):
        calls.append(kwargs["return_lse"])
        return q.clone(), q.new_zeros(q.shape[1], q.shape[0])

    monkeypatch.setattr(layer, "_fa4_kernels", lambda *_: (fwd, None))
    monkeypatch.setattr(torch, "equal", lambda *_: pytest.fail("host validation called torch.equal"))
    x = torch.randn(9, 2, 4, requires_grad=True)
    with detached_fa4.detached_fa4_recompute_cache():
        with torch.no_grad():
            layer(x, x, x, None, _Mask.causal, packed_seq_params=_packed())
        # Swapping 2 and 3 preserves both maximum lengths and episode boundaries.
        layer(x, x, x, None, _Mask.causal, packed_seq_params=_packed(lengths))
    assert len(calls) == expected_calls


def test_linear_for_last_layer_marks_weight_and_bias_sequence_parallel():
    cls = _load_class(
        "miles/backends/megatron_utils/model_provider.py",
        "LinearForLastLayer",
        dict(torch=torch, TransformerConfig=object, Literal=object, tensor_parallel=None),
    )
    sp_layer = cls(8, 1, config=SimpleNamespace(sequence_parallel=True), bias=True)
    assert getattr(sp_layer.weight, "sequence_parallel", False) is True
    assert getattr(sp_layer.bias, "sequence_parallel", False) is True
    no_sp_layer = cls(8, 1, config=SimpleNamespace(sequence_parallel=False), bias=True)
    assert getattr(no_sp_layer.weight, "sequence_parallel", False) is False
    assert getattr(no_sp_layer.bias, "sequence_parallel", False) is False
