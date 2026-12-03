"""Fused Rotary Position Embedding (RoPE) Triton forward & backward kernel (zero atomic_add, f64_ops=0)."""

import torch
import triton
import triton.language as tl

from .capture import capture


@triton.jit
def _rope_kernel(
    X,
    Cos,
    Sin,
    Out,
    H,
    N,
    stride_xb,
    stride_xh,
    stride_xn,
    stride_xd,
    stride_cn,
    stride_cd,
    stride_sn,
    stride_sd,
    stride_ob,
    stride_oh,
    stride_on,
    stride_od,
    HALF_D: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    """Fused half-split RoPE kernel supporting both forward (R(theta)) and backward (R(-theta))."""
    tl.static_assert(BLOCK_HD >= 16)
    tl.assume(H > 0)
    tl.assume(N > 0)
    tl.assume(stride_xd == 1)
    tl.assume(stride_cd == 1)
    tl.assume(stride_sd == 1)
    tl.assume(stride_od == 1)

    tok = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    offs = tl.arange(0, BLOCK_HD)
    mask = offs < HALF_D

    x_base = (
        tl.cast(b_idx, tl.int64) * stride_xb
        + tl.cast(h_idx, tl.int64) * stride_xh
        + tl.cast(tok, tl.int64) * stride_xn
    )
    o_base = (
        tl.cast(b_idx, tl.int64) * stride_ob
        + tl.cast(h_idx, tl.int64) * stride_oh
        + tl.cast(tok, tl.int64) * stride_on
    )
    c_base = tl.cast(tok, tl.int64) * stride_cn
    s_base = tl.cast(tok, tl.int64) * stride_sn

    x1 = tl.load(X + x_base + offs * stride_xd, mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X + x_base + (offs + HALF_D) * stride_xd, mask=mask, other=0.0).to(tl.float32)
    cos = tl.load(Cos + c_base + offs * stride_cd, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(Sin + s_base + offs * stride_sd, mask=mask, other=0.0).to(tl.float32)

    if BACKWARD:
        y1 = x1 * cos + x2 * sin
        y2 = x2 * cos - x1 * sin
    else:
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin

    tl.store(Out + o_base + offs * stride_od, y1, mask=mask)
    tl.store(Out + o_base + (offs + HALF_D) * stride_od, y2, mask=mask)


def build_rope_cache(seq_len, head_dim, *, base=10000.0, device="cpu", dtype=torch.float32):
    """Build ``(cos, sin)`` tables of shape ``[seq_len, head_dim // 2]`` in FP32/target dtype."""
    if head_dim % 2 != 0:
        raise ValueError("RoPE requires even head_dim")
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def _run_rope(x, cos, sin, *, backward=False):
    b, h, n, d = x.shape
    half_d = d // 2
    cos_2d = cos[:n, :half_d].contiguous() if cos.ndim == 2 else cos.reshape(-1, cos.shape[-1])[:n, :half_d].contiguous()
    sin_2d = sin[:n, :half_d].contiguous() if sin.ndim == 2 else sin.reshape(-1, sin.shape[-1])[:n, :half_d].contiguous()
    out = torch.empty((b, h, n, d), device=x.device, dtype=x.dtype)
    block_hd = max(16, triton.next_power_of_2(half_d))
    compiled = _rope_kernel[(n, b * h)](
        x,
        cos_2d,
        sin_2d,
        out,
        h,
        n,
        *x.stride(),
        cos_2d.stride(0),
        cos_2d.stride(1),
        sin_2d.stride(0),
        sin_2d.stride(1),
        *out.stride(),
        half_d,
        block_hd,
        backward,
        num_warps=4,
        num_stages=2,
    )
    capture(compiled, "rope-bwd" if backward else "rope-fwd")
    return out


def rope(x, cos, sin):
    """Apply fused RoPE to 4D ``[B, H, N, D]`` tensor (supports strided views with stride(-1)==1)."""
    return _run_rope(x, cos, sin, backward=False)


def rope_backward(grad_out, cos, sin):
    """Apply exact orthogonal inverse RoPE to ``grad_out``."""
    return _run_rope(grad_out, cos, sin, backward=True)
