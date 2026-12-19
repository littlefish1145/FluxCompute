"""Fused SDPA dispatch and first-order VJP."""
import math
import torch


class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, scale, causal, tiled):
        ctx.scale = scale
        ctx.causal = causal
        if tiled:
            compact = torch.ops.flux_compute.compact_attention([q, k, v], scale, causal)
            if compact:
                y, stats = compact
                ctx.save_for_backward(q, k, v, y, stats)
                return y
        y, p = torch.ops.flux_compute.short_attention(q, k, v, scale, causal, True)
        ctx.save_for_backward(q, k, v, p)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        saved = ctx.saved_tensors
        if len(saved) == 5:
            q, k, v, y, stats = saved
            grads = torch.ops.flux_compute.compact_attention(
                [q, k, v, y, grad, stats], ctx.scale, ctx.causal)
            return *grads, None, None, None
        q, k, v, p = saved
        dp = grad @ v.transpose(-1, -2)
        ds = torch.ops.aten._softmax_backward_data(dp, p, -1, p.dtype) * ctx.scale
        return ds @ k, ds.transpose(-1, -2) @ q, p.transpose(-1, -2) @ grad, None, None, None


def _sdpa(query, key, value, attn_mask=None, dropout_p=0., is_causal=False,
          *, scale=None, enable_gqa=False):
    q, k, v = query, key, value
    if (attn_mask is None and dropout_p == 0 and not enable_gqa
            and q.ndim == k.ndim == v.ndim == 4 and q.device == k.device == v.device
            and q.dtype == k.dtype == v.dtype == torch.float32
            and q.shape[:2] == k.shape[:2] and k.shape == v.shape
            and q.numel() and k.numel() and q.size(-1) == k.size(-1)
            and k.size(-2) <= 8192 and k.size(-1) <= 128):
        tiled = (q.size(-1) == 64 and q.size(-2) >= 8 and k.size(-2) >= 128
                 and all(t.stride(-1) == 1 for t in (q, k, v)))
        # Long, dense prefill regresses with a single workgroup per row.
        if not tiled and (k.size(-2) > 2048 or
                          (not is_causal and k.size(-2) > 128 and q.size(-2) >= 128)):
            return torch.ops.flux_compute.composite_sdpa(
                q, k, v, attn_mask, dropout_p, is_causal, scale, enable_gqa)
        factor = 1 / math.sqrt(q.size(-1)) if scale is None else scale
        if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
            if torch.ops.flux_compute.attention_training_available():
                return _Attention.apply(q, k, v, factor, is_causal, tiled)
        else:
            return torch.ops.flux_compute.short_attention(q, k, v, factor, is_causal, False)[0]
    return torch.ops.flux_compute.composite_sdpa(
        q, k, v, attn_mask, dropout_p, is_causal, scale, enable_gqa)


_library = torch.library.Library("aten", "IMPL")
for _key in ("PrivateUse1", "AutogradPrivateUse1"):
    _library.impl("scaled_dot_product_attention", _sdpa, _key)
