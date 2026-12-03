"""Fused RMSNorm Triton forward & backward kernels (Liger-Kernel parity, zero atomic_add, f64_ops=0)."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .capture import capture


def _choose_warps(block_d):
    if block_d >= 2048:
        return 8
    return 4


@triton.jit
def _rmsnorm_fwd(
    X,
    W,
    Out,
    Rstd,
    N,
    D,
    stride_x,
    stride_o,
    EPS,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Row-wise RMSNorm: FP16/BF16 I/O + FP32 rsqrt(mean(x^2) + eps), saves rstd for backward."""
    tl.static_assert(BLOCK_D >= 16)
    tl.assume(N > 0)
    tl.assume(D > 0)
    tl.assume(stride_x > 0)
    tl.assume(stride_o > 0)

    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    eps = tl.cast(EPS, tl.float32)

    x_ptr = X + tl.cast(row, tl.int64) * stride_x + cols
    x = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / tl.cast(D, tl.float32)
    rstd = libdevice.rsqrt(mean_sq + eps)
    y = x * rstd
    if HAS_WEIGHT:
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    tl.store(Out + tl.cast(row, tl.int64) * stride_o + cols, y, mask=mask)
    tl.store(Rstd + row, rstd)


@triton.jit
def _rmsnorm_bwd_dx(
    X,
    W,
    DY,
    Rstd,
    DX,
    DW_part,
    N,
    D,
    stride_x,
    stride_dy,
    stride_dx,
    HAS_WEIGHT: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Race-free RMSNorm backward Stage 1: computes dX and partial dW per CTA (zero atomic_add)."""
    tl.static_assert(BLOCK_D >= 16)
    tl.static_assert(ROWS_PER_CTA >= 1)
    tl.assume(N > 0)
    tl.assume(D > 0)

    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    inv_d = tl.cast(1.0, tl.float32) / tl.cast(D, tl.float32)

    if HAS_WEIGHT:
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    else:
        w = tl.full((BLOCK_D,), 1.0, dtype=tl.float32)

    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    row_start = pid * ROWS_PER_CTA
    row_end = tl.minimum(N, row_start + ROWS_PER_CTA)

    for row in range(row_start, row_end):
        r64 = tl.cast(row, tl.int64)
        x = tl.load(X + r64 * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + r64 * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(Rstd + row)

        x_hat = x * rstd
        m = dy * w
        c = tl.sum(m * x_hat, axis=0) * inv_d
        dx = (m - x_hat * c) * rstd
        tl.store(DX + r64 * stride_dx + cols, dx, mask=mask)
        if HAS_WEIGHT:
            dw_acc += dy * x_hat

    if HAS_WEIGHT:
        tl.store(DW_part + tl.cast(pid, tl.int64) * D + cols, dw_acc, mask=mask)


@triton.jit
def _rmsnorm_bwd_dw_reduce(
    DW_part,
    DW,
    NUM_PARTS,
    D,
    BLOCK_D: tl.constexpr,
):
    """Race-free RMSNorm backward Stage 2: reduces partial dW across CTAs."""
    tl.static_assert(BLOCK_D >= 16)
    tl.assume(NUM_PARTS > 0)
    tl.assume(D > 0)

    pid = tl.program_id(0)
    cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = cols < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for p in range(0, NUM_PARTS):
        acc += tl.load(DW_part + tl.cast(p, tl.int64) * D + cols, mask=mask, other=0.0)
    tl.store(DW + cols, acc, mask=mask)


def rmsnorm_fwd_rstd(x, weight=None, eps=1e-6):
    """Compute RMSNorm forward and return ``(out, rstd_fp32)``."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.contiguous().view(-1, d)
    n = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d)
    rstd = torch.empty((n,), device=x.device, dtype=torch.float32)
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    w_ptr = weight.contiguous() if weight is not None else x_2d
    compiled = _rmsnorm_fwd[(n,)](
        x_2d,
        w_ptr,
        out_2d,
        rstd,
        n,
        d,
        x_2d.stride(0),
        out_2d.stride(0),
        float(eps),
        weight is not None,
        block_d,
        num_warps=warps,
        num_stages=2,
    )
    capture(compiled, "rmsnorm-fwd")
    return out_2d.view(orig_shape), rstd


def rmsnorm(x, weight=None, eps=1e-6):
    """Compute fused RMSNorm forward."""
    out, _ = rmsnorm_fwd_rstd(x, weight=weight, eps=eps)
    return out


def rmsnorm_backward(grad_out, x, weight, rstd):
    """Compute race-free ``(grad_x, grad_weight)`` for RMSNorm."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.contiguous().view(-1, d)
    dy_2d = grad_out.contiguous().view(-1, d)
    n = x_2d.shape[0]
    dx_2d = torch.empty_like(x_2d)
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    rows_per_cta = max(1, min(16, (n + 63) // 64))
    num_parts = triton.cdiv(n, rows_per_cta)
    has_weight = weight is not None
    w_ptr = weight.contiguous() if has_weight else x_2d
    dw_part = (
        torch.empty((num_parts, d), device=x.device, dtype=torch.float32)
        if has_weight
        else torch.empty((1,), device=x.device, dtype=torch.float32)
    )
    c1 = _rmsnorm_bwd_dx[(num_parts,)](
        x_2d,
        w_ptr,
        dy_2d,
        rstd,
        dx_2d,
        dw_part,
        n,
        d,
        x_2d.stride(0),
        dy_2d.stride(0),
        dx_2d.stride(0),
        has_weight,
        rows_per_cta,
        block_d,
        num_warps=warps,
        num_stages=2,
    )
    capture(c1, "rmsnorm-bwd-dx")

    dw = None
    if has_weight:
        dw = torch.empty((d,), device=weight.device, dtype=weight.dtype)
        red_block = min(256, block_d)
        c2 = _rmsnorm_bwd_dw_reduce[(triton.cdiv(d, red_block),)](
            dw_part,
            dw,
            num_parts,
            d,
            red_block,
            num_warps=4,
            num_stages=2,
        )
        capture(c2, "rmsnorm-bwd-dw")

    return dx_2d.view(orig_shape), dw
