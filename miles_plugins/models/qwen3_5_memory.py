"""Qwen causal attention with detached episode memory and Blackwell varlen kernels."""

import logging

import torch
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.transformer.enums import AttnMaskType

from miles_plugins.models import detached_fa4
from miles_plugins.models.detached_memory import detached_attention, memory_segments

logger = logging.getLogger(__name__)


class QwenCausalDotProductAttention(TEDotProductAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.flash_attention.register_forward_pre_hook(self._fa4_causal_window, with_kwargs=True)

    @staticmethod
    def _fa4_causal_window(module, inputs, kwargs):
        # NVIDIA/TransformerEngine#3540 represents an unbounded side as None at
        # the FA4 boundary. Keep the causal mask and right bound intact.
        query = inputs[0]
        if (
            kwargs.get("attn_mask_type") in {"causal_bottom_right", "padding_causal", "causal", "padding_causal_bottom_right"}
            and kwargs.get("window_size") == (-1, 0)
            and getattr(kwargs.get("flash_attention_backend"), "major", None) == 4
            and query.ndim in (3, 4)
            and query.shape[-1] == 256
            and torch.cuda.get_device_capability(query.device) == (10, 0)
        ):
            return inputs, {**kwargs, "window_size": (None, 0)}


class DetachedMemoryDotProductAttention(QwenCausalDotProductAttention):
    _fa4_replay = None
    _ambiguous_replay = object()

    def _fa4_kernels(self, query, key, value, attention_mask, attention_bias, attn_mask_type):
        if not (
            query.ndim == key.ndim == value.ndim == 3
            and query.is_cuda
            and query.device == key.device == value.device
            and torch.cuda.get_device_capability(query.device) == (10, 0)
            and query.shape[0] == key.shape[0] == value.shape[0] > 0
            and key.shape[1:] == value.shape[1:]
            and query.shape[-1] == key.shape[-1] == 256
            and query.dtype == key.dtype == value.dtype in (torch.bfloat16, torch.float16)
            and self.config.context_parallel_size == 1
            and attention_mask is None and attention_bias is None
            and getattr(self.config, "attention_dropout", 0.0) == 0.0
            and getattr(attn_mask_type, "name", "") in {
                "causal", "padding_causal", "causal_bottom_right", "padding_causal_bottom_right"
            }
        ):
            return None
        try:
            from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd
        except ImportError:
            return None
        return _flash_attn_fwd, _flash_attn_bwd

    @staticmethod
    def _boundaries(segments, device):
        from itertools import accumulate, groupby

        def cumulative(lengths):
            return torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32, device=device), max(lengths)

        episodes = [
            sum(s.end - s.start for s in group)
            for _, group in groupby(segments, key=lambda s: s.episode_start)
        ]
        return cumulative(episodes), cumulative([s.end - s.start for s in segments])

    @staticmethod
    def _kernel_tensor(x):
        if x.is_contiguous() and x.storage_offset() != 0:
            return x.clone(memory_format=torch.contiguous_format)
        return x.contiguous()

    @staticmethod
    def _kernel_args(cu, max_len, head_dim):
        return dict(
            cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len, max_seqlen_k=max_len,
            softmax_scale=head_dim**-0.5, causal=True,
        )

    class _Varlen(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, cu, max_len, segment_cu, segment_max, kernels):
            cls = DetachedMemoryDotProductAttention
            fwd, ctx.bwd = kernels
            out, lse, *_ = fwd(q, k, v, **cls._kernel_args(cu, max_len, q.shape[-1]), return_lse=True)
            ctx.save_for_backward(q, k, v, out, lse, cu, segment_cu)
            ctx.max_len, ctx.segment_max = max_len, segment_max
            return out

        @staticmethod
        def backward(ctx, dout):
            cls = DetachedMemoryDotProductAttention
            q, k, v, out, lse, cu, segment_cu = ctx.saved_tensors
            args = (q, k, v, out, cls._kernel_tensor(dout), lse)
            episode_args = cls._kernel_args(cu, ctx.max_len, q.shape[-1])
            if segment_cu is None:
                dq, dk, dv = ctx.bwd(*args, **episode_args)[:3]
            else:
                # Both passes consume the full-episode output and softmax normalizer.
                dq = detached_fa4.split_backward("dq", ctx.bwd, *args, **episode_args)[0]
                segment_args = cls._kernel_args(segment_cu, ctx.segment_max, q.shape[-1])
                dk, dv = detached_fa4.split_backward("dkdv", ctx.bwd, *args, **segment_args)[1:3]
            return dq, dk, dv, None, None, None, None, None

    def _replay_forward(self, key, episodes, segments, fwd, raw_segments):
        if self._fa4_replay is self._ambiguous_replay:
            return fwd
        cached, self._fa4_replay = self._fa4_replay, None
        cached_key, (out, lse, ep, seg, cached_raw_segments) = cached
        if cached_key == key and (
            cached_raw_segments == raw_segments
            if raw_segments is not None
            else torch.equal(ep, episodes[0]) and torch.equal(seg, segments[0])
        ):

            def replay(*args, **kwargs):
                return out, lse

            return replay
        logger.warning("Detached FA4 recompute inputs changed. Recomputing attention.")
        return fwd

    def _varlen(self, query, key, value, episodes, segments, kernels, *, raw_segments=None):
        q, k, v = (self._kernel_tensor(x) for x in (query, key, value))
        fwd, bwd = kernels
        detached = self.training and segments[0] is not None
        cache_key = (q.shape, q.dtype, q.device, episodes[1], segments[1])
        if torch.is_grad_enabled():
            if detached and self._fa4_replay is not None:
                fwd = self._replay_forward(cache_key, episodes, segments, fwd, raw_segments)
            out = self._Varlen.apply(q, k, v, *episodes, *segments, (fwd, bwd))
        else:
            layers = detached_fa4.capture_layers() if detached else None
            if layers is not None and self._fa4_replay is not None:
                # Multiple outstanding forwards of a shared layer cannot be distinguished by layout.
                self._fa4_replay = self._ambiguous_replay
                layers = None
            result = fwd(q, k, v, **self._kernel_args(*episodes, q.shape[-1]), return_lse=layers is not None)
            out = result[0]
            if layers is not None:
                layers.add(self)
                self._fa4_replay = cache_key, (out.detach(), result[1].detach(), episodes[0], segments[0], raw_segments)
        return out.reshape(q.shape[0], -1)

    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        attn_mask_type,
        attention_bias=None,
        packed_seq_params=None,
        **kwargs,
    ):
        segments = memory_segments(packed_seq_params, query.shape[0])
        kernels = self._fa4_kernels(query, key, value, attention_mask, attention_bias, attn_mask_type)
        if segments is None:
            if kernels and getattr(packed_seq_params, "qkv_format", None) == "thd":
                cu_q = getattr(packed_seq_params, "cu_seqlens_q", None)
                cu_kv = getattr(packed_seq_params, "cu_seqlens_kv", None)
                max_q = getattr(packed_seq_params, "max_seqlen_q", None)
                max_kv = getattr(packed_seq_params, "max_seqlen_kv", None)
                if (
                    cu_q is not None and cu_kv is not None and (cu_q is cu_kv or torch.equal(cu_q, cu_kv))
                    and max_q is not None and max_kv is not None and int(max_q) == int(max_kv) > 0
                ):
                    return self._varlen(query, key, value, (cu_q, int(max_q)), (None, None), kernels)
            return super().forward(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                **kwargs,
            )
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("Detached critic attention requires native THD Q/K/V tensors")
        if self.config.context_parallel_size != 1:
            raise ValueError("Detached critic attention currently requires CP=1")
        if attention_mask is not None or attention_bias is not None:
            raise ValueError("Detached critic attention supports the causal mask without an extra bias")

        if kernels:
            episodes, diagonal = self._boundaries(segments, query.device)
            return self._varlen(query, key, value, episodes, diagonal, kernels, raw_segments=segments)

        # TE supports rectangular bottom-right causal SBHD directly. Converting
        # one segment to batch size one avoids adding a THD-specific mask enum
        # to Megatron or allocating a dense attention mask/padded dummy queries.
        native_forward = super().forward

        def attend(own_query, own_key, own_value):
            # Contiguous token slices can retain nonzero storage offsets. TE's
            # contiguous() fallback leaves those views unchanged and rejects them.
            if own_query.storage_offset():
                own_query = own_query.clone(memory_format=torch.contiguous_format)
            output = native_forward(
                own_query.unsqueeze(1),
                own_key.unsqueeze(1),
                own_value.unsqueeze(1),
                None,
                attn_mask_type=AttnMaskType.causal_bottom_right,
                packed_seq_params=None,
                **kwargs,
            )
            return output.reshape(own_query.shape[0], -1)

        return detached_attention(query, key, value, segments, attend)
