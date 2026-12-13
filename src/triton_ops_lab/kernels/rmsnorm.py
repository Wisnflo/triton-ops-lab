"""Fused RMSNorm & Residual+RMSNorm Triton forward & backward kernels (Liger-Kernel SOTA parity).

Features:
- Inference fast path (STORE_RSTD=False) skipping rstd allocation & global write
- Fused Residual + RMSNorm (eliminates 1 full [B*N, D] HBM read+write per Transformer sub-layer)
- Guaranteed coalesced LDG.128/STG.128 vectorization via tl.max_contiguous/tl.multiple_of
- Race-free 2-stage backward (zero atomic_add, f64_ops=0, 0 spills)
- Transparent C++ CUBIN v3 fast-dispatch cache + fixed-out binding for CubinSequence
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .capture import capture
from .cpp_launcher import fast_launch_cubin
from .launch import bind_compiled_kernel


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
    STORE_RSTD: tl.constexpr = True,
):
    """Row-wise RMSNorm: FP16/BF16 I/O + FP32 rsqrt(mean(x^2) + eps)."""
    tl.static_assert(BLOCK_D >= 16)
    tl.assume(N > 0)
    tl.assume(D > 0)
    tl.assume(stride_x > 0)
    tl.assume(stride_o > 0)

    row = tl.program_id(0)
    cols = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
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
    if STORE_RSTD:
        tl.store(Rstd + row, rstd)


@triton.jit
def _residual_rmsnorm_fwd(
    X,
    Residual,
    W,
    Out,
    HiddenOut,
    N,
    D,
    stride_x,
    stride_r,
    stride_o,
    stride_h,
    EPS,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused Residual Add + RMSNorm: h = x + residual; y = rmsnorm(h, w, eps)."""
    tl.static_assert(BLOCK_D >= 16)
    tl.assume(N > 0)
    tl.assume(D > 0)
    tl.assume(stride_x > 0)
    tl.assume(stride_r > 0)
    tl.assume(stride_o > 0)
    tl.assume(stride_h > 0)

    row = tl.program_id(0)
    r64 = tl.cast(row, tl.int64)
    cols = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
    mask = cols < D
    eps = tl.cast(EPS, tl.float32)

    x = tl.load(X + r64 * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(Residual + r64 * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
    h = x + res
    tl.store(HiddenOut + r64 * stride_h + cols, h, mask=mask)

    mean_sq = tl.sum(h * h, axis=0) / tl.cast(D, tl.float32)
    rstd = libdevice.rsqrt(mean_sq + eps)
    y = h * rstd
    if HAS_WEIGHT:
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    tl.store(Out + r64 * stride_o + cols, y, mask=mask)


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
    cols = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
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
    cols = tl.max_contiguous(tl.multiple_of(pid * BLOCK_D + tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
    mask = cols < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for p in range(0, NUM_PARTS):
        acc += tl.load(DW_part + tl.cast(p, tl.int64) * D + cols, mask=mask, other=0.0)
    tl.store(DW + cols, acc, mask=mask)


def rmsnorm_fwd_rstd(x, weight=None, eps=1e-6):
    """Compute RMSNorm forward and return ``(out, rstd_fp32)``."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = (x if x.is_contiguous() else x.contiguous()).view(-1, d)
    n = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d)
    rstd = torch.empty((n,), device=x.device, dtype=torch.float32)
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    has_w = weight is not None
    w_ptr = (weight if weight.is_contiguous() else weight.contiguous()) if has_w else x_2d
    grid = (n,)
    args = (
        x_2d,
        w_ptr,
        out_2d,
        rstd,
        n,
        d,
        x_2d.stride(0),
        out_2d.stride(0),
        float(eps),
        has_w,
        block_d,
        True,
    )
    key = ("rmsnorm_fwd_rstd", x_2d.dtype, w_ptr.dtype, out_2d.dtype, has_w, block_d)
    if not fast_launch_cubin(key, _rmsnorm_fwd, grid, args, num_warps=warps, num_stages=2, label="rmsnorm-fwd"):
        compiled = _rmsnorm_fwd[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, "rmsnorm-fwd")
    return out_2d.view(orig_shape), rstd


def rmsnorm(x, weight=None, eps=1e-6, *, out=None):
    """Compute fused RMSNorm forward (inference fast path: skips rstd allocation/store)."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = (x if x.is_contiguous() else x.contiguous()).view(-1, d)
    n = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d) if out is None else out.view(-1, d)
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    has_w = weight is not None
    w_ptr = (weight if weight.is_contiguous() else weight.contiguous()) if has_w else x_2d
    grid = (n,)
    args = (
        x_2d,
        w_ptr,
        out_2d,
        x_2d,
        n,
        d,
        x_2d.stride(0),
        out_2d.stride(0),
        float(eps),
        has_w,
        block_d,
        False,
    )
    key = ("rmsnorm_fwd_infer", x_2d.dtype, w_ptr.dtype, out_2d.dtype, has_w, block_d)
    if not fast_launch_cubin(key, _rmsnorm_fwd, grid, args, num_warps=warps, num_stages=2, label="rmsnorm-fwd"):
        compiled = _rmsnorm_fwd[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, "rmsnorm-fwd")
    return out_2d.view(orig_shape) if out is None else out


def residual_rmsnorm(x, residual, weight=None, eps=1e-6, *, out=None, hidden_out=None):
    """Compute fused ``h = x + residual; y = rmsnorm(h, weight, eps)`` in a single memory pass."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = (x if x.is_contiguous() else x.contiguous()).view(-1, d)
    r_2d = (residual if residual.is_contiguous() else residual.contiguous()).view(-1, d)
    n = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d) if out is None else out.view(-1, d)
    hid_2d = torch.empty_like(x_2d) if hidden_out is None else hidden_out.view(-1, d)
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    has_w = weight is not None
    w_ptr = (weight if weight.is_contiguous() else weight.contiguous()) if has_w else x_2d
    grid = (n,)
    args = (
        x_2d,
        r_2d,
        w_ptr,
        out_2d,
        hid_2d,
        n,
        d,
        x_2d.stride(0),
        r_2d.stride(0),
        out_2d.stride(0),
        hid_2d.stride(0),
        float(eps),
        has_w,
        block_d,
    )
    key = ("residual_rmsnorm_fwd", x_2d.dtype, r_2d.dtype, w_ptr.dtype, out_2d.dtype, hid_2d.dtype, has_w, block_d)
    if not fast_launch_cubin(
        key, _residual_rmsnorm_fwd, grid, args, num_warps=warps, num_stages=2, label="residual-rmsnorm-fwd"
    ):
        compiled = _residual_rmsnorm_fwd[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, "residual-rmsnorm-fwd")
    y_res = out_2d.view(orig_shape) if out is None else out
    h_res = hid_2d.view(orig_shape) if hidden_out is None else hidden_out
    return y_res, h_res


def bind_rmsnorm_fixed_out(x, out, weight=None, eps=1e-6):
    """Pre-bind RMSNorm writing directly into fixed ``out`` for C++ CubinSequence."""
    d = x.shape[-1]
    x_2d = x.view(-1, d)
    out_2d = out.view(-1, d)
    n = x_2d.shape[0]
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    has_w = weight is not None
    w_ptr = weight if has_w else x_2d
    return bind_compiled_kernel(
        _rmsnorm_fwd,
        (n,),
        (
            x_2d,
            w_ptr,
            out_2d,
            x_2d,
            n,
            d,
            x_2d.stride(0),
            out_2d.stride(0),
            float(eps),
            has_w,
            block_d,
            False,
        ),
        num_warps=warps,
        num_stages=2,
        label="rmsnorm-fixed",
        out_index=None,
    )


def bind_residual_rmsnorm_fixed_out(x, residual, out, hidden_out, weight=None, eps=1e-6):
    """Pre-bind Residual+RMSNorm writing directly into fixed ``(out, hidden_out)`` for CubinSequence."""
    d = x.shape[-1]
    x_2d = x.view(-1, d)
    r_2d = residual.view(-1, d)
    out_2d = out.view(-1, d)
    hid_2d = hidden_out.view(-1, d)
    n = x_2d.shape[0]
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    has_w = weight is not None
    w_ptr = weight if has_w else x_2d
    return bind_compiled_kernel(
        _residual_rmsnorm_fwd,
        (n,),
        (
            x_2d,
            r_2d,
            w_ptr,
            out_2d,
            hid_2d,
            n,
            d,
            x_2d.stride(0),
            r_2d.stride(0),
            out_2d.stride(0),
            hid_2d.stride(0),
            float(eps),
            has_w,
            block_d,
        ),
        num_warps=warps,
        num_stages=2,
        label="residual-rmsnorm-fixed",
        out_index=None,
    )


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
    grid1 = (num_parts,)
    args1 = (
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
    )
    key1 = ("rmsnorm_bwd_dx", x_2d.dtype, w_ptr.dtype, dy_2d.dtype, rstd.dtype, has_weight, rows_per_cta, block_d)
    if not fast_launch_cubin(
        key1, _rmsnorm_bwd_dx, grid1, args1, num_warps=warps, num_stages=2, label="rmsnorm-bwd-dx"
    ):
        c1 = _rmsnorm_bwd_dx[grid1](*args1, num_warps=warps, num_stages=2)
        capture(c1, "rmsnorm-bwd-dx")

    dw = None
    if has_weight:
        dw = torch.empty((d,), device=weight.device, dtype=weight.dtype)
        red_block = min(256, block_d)
        grid2 = (triton.cdiv(d, red_block),)
        args2 = (dw_part, dw, num_parts, d, red_block)
        key2 = ("rmsnorm_bwd_dw", dw.dtype, red_block)
        if not fast_launch_cubin(
            key2, _rmsnorm_bwd_dw_reduce, grid2, args2, num_warps=4, num_stages=2, label="rmsnorm-bwd-dw"
        ):
            c2 = _rmsnorm_bwd_dw_reduce[grid2](*args2, num_warps=4, num_stages=2)
            capture(c2, "rmsnorm-bwd-dw")

    return dx_2d.view(orig_shape), dw
