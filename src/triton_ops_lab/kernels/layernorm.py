"""Fused LayerNorm and Residual+LayerNorm Triton kernels with FP32 stats and libdevice.rsqrt."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..contracts import BoundTensorGuard
from .capture import capture
from .cpp_launcher import fast_launch_cubin
from .launch import bind_compiled_kernel
from .matmul import _gelu_act


def _choose_warps(block_d):
    if block_d <= 128:
        return 2
    if block_d <= 1024:
        return 4
    return 8


@triton.jit
def _layernorm(
    X,
    W,
    B,
    Out,
    N,
    D,
    stride_x,
    stride_o,
    EPS,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-pass fused LayerNorm: FP16/BF16 native I/O, FP32 stats, libdevice.rsqrt."""
    tl.static_assert(BLOCK_D >= 16)
    tl.assume(N > 0)
    tl.assume(D > 0)
    tl.assume(stride_x > 0)
    tl.assume(stride_o > 0)

    row = tl.program_id(0)
    cols = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
    mask = cols < D
    row_x = tl.cast(row, tl.int64) * stride_x
    row_o = tl.cast(row, tl.int64) * stride_o

    x = tl.load(X + row_x + cols, mask=mask, other=0.0).to(tl.float32)
    inv_d = tl.cast(1.0, tl.float32) / tl.cast(D, tl.float32)
    mean = tl.sum(x, axis=0) * inv_d
    diff = tl.where(mask, x - mean, tl.cast(0.0, tl.float32))
    var = tl.sum(diff * diff, axis=0) * inv_d
    eps = tl.cast(EPS, tl.float32)
    rstd = libdevice.rsqrt(var + eps)
    y = diff * rstd

    if HAS_WEIGHT:
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    if HAS_BIAS:
        b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
        y = y + b

    tl.store(Out + row_o + cols, y, mask=mask)


@triton.jit
def _residual_layernorm(
    X,
    Residual,
    W,
    B,
    Out,
    H_out,
    N,
    D,
    stride_x,
    stride_r,
    stride_o,
    stride_h,
    EPS,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused Residual + LayerNorm: writes h_out = x + residual and y = LayerNorm(h_out) in 1 pass."""
    tl.static_assert(BLOCK_D >= 16)
    tl.assume(N > 0)
    tl.assume(D > 0)
    tl.assume(stride_x > 0)
    tl.assume(stride_r > 0)
    tl.assume(stride_o > 0)
    tl.assume(stride_h > 0)

    row = tl.program_id(0)
    cols = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
    mask = cols < D
    row_x = tl.cast(row, tl.int64) * stride_x
    row_r = tl.cast(row, tl.int64) * stride_r
    row_o = tl.cast(row, tl.int64) * stride_o
    row_h = tl.cast(row, tl.int64) * stride_h

    x = tl.load(X + row_x + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(Residual + row_r + cols, mask=mask, other=0.0).to(tl.float32)
    h = x + r
    # Round residual stream in registers to match native FP16/BF16 residual boundary semantics.
    h_native = h.to(Out.dtype.element_ty)
    tl.store(H_out + row_h + cols, h_native, mask=mask)

    hf = h_native.to(tl.float32)
    inv_d = tl.cast(1.0, tl.float32) / tl.cast(D, tl.float32)
    mean = tl.sum(hf, axis=0) * inv_d
    diff = tl.where(mask, hf - mean, tl.cast(0.0, tl.float32))
    var = tl.sum(diff * diff, axis=0) * inv_d
    eps = tl.cast(EPS, tl.float32)
    rstd = libdevice.rsqrt(var + eps)
    y = diff * rstd

    if HAS_WEIGHT:
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    if HAS_BIAS:
        b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
        y = y + b

    tl.store(Out + row_o + cols, y, mask=mask)


def layernorm(x, weight=None, bias=None, eps=1e-5):
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.reshape(-1, d)
    n = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d)
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    has_w = weight is not None
    has_b = bias is not None
    w_ptr = weight if has_w else x_2d
    b_ptr = bias if has_b else x_2d
    grid = (n,)
    args = (
        x_2d,
        w_ptr,
        b_ptr,
        out_2d,
        n,
        d,
        x_2d.stride(0),
        out_2d.stride(0),
        float(eps),
        has_w,
        has_b,
        block_d,
    )
    key = ("layernorm_fwd", x_2d.dtype, w_ptr.dtype, b_ptr.dtype, out_2d.dtype, has_w, has_b, block_d)
    if not fast_launch_cubin(key, _layernorm, grid, args, num_warps=warps, num_stages=2, label="layernorm"):
        compiled = _layernorm[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, "layernorm")
    return out_2d.view(orig_shape)


def bind_layernorm_fixed_out(x_2d, out_2d, weight=None, bias=None, eps=1e-5):
    """Pre-bind 2D LayerNorm writing into a fixed pre-allocated scratch tensor."""
    n, d = x_2d.shape
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    w_ptr = weight if weight is not None else x_2d
    b_ptr = bias if bias is not None else x_2d
    return bind_compiled_kernel(
        _layernorm,
        (n,),
        (
            x_2d,
            w_ptr,
            b_ptr,
            out_2d,
            n,
            d,
            x_2d.stride(0),
            out_2d.stride(0),
            float(eps),
            weight is not None,
            bias is not None,
            block_d,
        ),
        num_warps=warps,
        num_stages=2,
        label="layernorm-fixed",
        out_index=None,
    )


def prepare_layernorm(x, weight=None, bias=None, eps=1e-5):
    """Pre-bind CUDA LayerNorm inputs and CompiledKernel launch parameters."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.reshape(-1, d)
    n = x_2d.shape[0]
    tensors = [x]
    if weight is not None:
        tensors.append(weight)
    if bias is not None:
        tensors.append(bias)
    guard = BoundTensorGuard(tuple(tensors))
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    device = x.device
    dtype = x.dtype
    dummy_out = torch.empty((n, d), device=device, dtype=dtype)
    w_ptr = weight if weight is not None else x_2d
    b_ptr = bias if bias is not None else x_2d
    launch = bind_compiled_kernel(
        _layernorm,
        (n,),
        (
            x_2d,
            w_ptr,
            b_ptr,
            dummy_out,
            n,
            d,
            x_2d.stride(0),
            dummy_out.stride(0),
            float(eps),
            weight is not None,
            bias is not None,
            block_d,
        ),
        num_warps=warps,
        num_stages=2,
        label="layernorm-prepared",
        out_index=3,
    )

    def invoke():
        guard.check()
        return launch(torch.empty((n, d), device=device, dtype=dtype)).view(orig_shape)

    invoke.compiled = launch.compiled
    return invoke


def residual_layernorm(x, residual, weight=None, bias=None, eps=1e-5):
    """Fused Residual + LayerNorm returning (normed_out, residual_sum_out)."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.reshape(-1, d)
    r_2d = residual.reshape(-1, d)
    n = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d)
    h_2d = torch.empty_like(x_2d)
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    has_w = weight is not None
    has_b = bias is not None
    w_ptr = weight if has_w else x_2d
    b_ptr = bias if has_b else x_2d
    grid = (n,)
    args = (
        x_2d,
        r_2d,
        w_ptr,
        b_ptr,
        out_2d,
        h_2d,
        n,
        d,
        x_2d.stride(0),
        r_2d.stride(0),
        out_2d.stride(0),
        h_2d.stride(0),
        float(eps),
        has_w,
        has_b,
        block_d,
    )
    key = (
        "residual_layernorm_fwd",
        x_2d.dtype,
        r_2d.dtype,
        w_ptr.dtype,
        b_ptr.dtype,
        out_2d.dtype,
        has_w,
        has_b,
        block_d,
    )
    if not fast_launch_cubin(
        key, _residual_layernorm, grid, args, num_warps=warps, num_stages=2, label="residual-layernorm"
    ):
        compiled = _residual_layernorm[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, "residual-layernorm")
    return out_2d.view(orig_shape), h_2d.view(orig_shape)


def bind_residual_layernorm_fixed_out(x_2d, r_2d, out_2d, h_2d, weight=None, bias=None, eps=1e-5):
    """Pre-bind 2D Residual+LayerNorm writing into fixed scratch tensors."""
    n, d = x_2d.shape
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    has_w = weight is not None
    has_b = bias is not None
    w_ptr = weight if has_w else x_2d
    b_ptr = bias if has_b else x_2d
    return bind_compiled_kernel(
        _residual_layernorm,
        (n,),
        (
            x_2d,
            r_2d,
            w_ptr,
            b_ptr,
            out_2d,
            h_2d,
            n,
            d,
            x_2d.stride(0),
            r_2d.stride(0),
            out_2d.stride(0),
            h_2d.stride(0),
            float(eps),
            has_w,
            has_b,
            block_d,
        ),
        num_warps=warps,
        num_stages=2,
        label="residual-layernorm-fixed",
        out_index=None,
    )


def prepare_residual_layernorm(x, residual, weight=None, bias=None, eps=1e-5):
    """Pre-bind CUDA Residual + LayerNorm inputs and CompiledKernel launch parameters."""
    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.reshape(-1, d)
    r_2d = residual.reshape(-1, d)
    n = x_2d.shape[0]
    tensors = [x, residual]
    if weight is not None:
        tensors.append(weight)
    if bias is not None:
        tensors.append(bias)
    guard = BoundTensorGuard(tuple(tensors))
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    device = x.device
    dtype = x.dtype
    dummy_out = torch.empty((n, d), device=device, dtype=dtype)
    dummy_h = torch.empty((n, d), device=device, dtype=dtype)
    w_ptr = weight if weight is not None else x_2d
    b_ptr = bias if bias is not None else x_2d
    launch = bind_compiled_kernel(
        _residual_layernorm,
        (n,),
        (
            x_2d,
            r_2d,
            w_ptr,
            b_ptr,
            dummy_out,
            dummy_h,
            n,
            d,
            x_2d.stride(0),
            r_2d.stride(0),
            dummy_out.stride(0),
            dummy_h.stride(0),
            float(eps),
            weight is not None,
            bias is not None,
            block_d,
        ),
        num_warps=warps,
        num_stages=2,
        label="residual-layernorm-prepared",
        out_index=(4, 5),
    )

    def invoke():
        guard.check()
        out_2d = torch.empty((n, d), device=device, dtype=dtype)
        h_2d = torch.empty((n, d), device=device, dtype=dtype)
        launch(out_2d, h_2d)
        return out_2d.view(orig_shape), h_2d.view(orig_shape)

    invoke.compiled = launch.compiled
    return invoke


@triton.jit
def _layernorm_matmul(
    X,
    W,
    Bias,
    Out,
    M,
    N,
    D,
    SX_M,
    SX_D,
    SW_D,
    SW_N,
    EPS,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    FAST_GELU: tl.constexpr,
):
    """Fused LayerNorm + Linear (+ optional Bias + MUFU.TANH GELU) for D <= 256.

    Normalizes each [BM, D] input tile in FP32 registers via libdevice.rsqrt,
    rounds to native input dtype (matching unfused LN -> GEMM boundary), and
    immediately issues tl.dot without writing intermediate normalized activations
    to global memory.
    """
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.static_assert(BLOCK_D >= 16)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(D > 0)
    tl.assume(SX_M > 0)
    tl.assume(SX_D == 1)
    tl.assume(SW_D > 0)
    tl.assume(SW_N > 0)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = tl.max_contiguous(tl.multiple_of(pid_m * BM + tl.arange(0, BM), BM), BM)
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    offs_d = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_d = offs_d < D

    x = tl.load(
        X + offs_m[:, None] * SX_M + offs_d[None, :] * SX_D,
        mask=mask_m[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    inv_d = tl.cast(1.0, tl.float32) / tl.cast(D, tl.float32)
    mean = tl.sum(x, axis=1) * inv_d
    diff = tl.where(mask_d[None, :], x - mean[:, None], tl.cast(0.0, tl.float32))
    var = tl.sum(diff * diff, axis=1) * inv_d
    eps = tl.cast(EPS, tl.float32)
    rstd = libdevice.rsqrt(var + eps)
    x_norm = (diff * rstd[:, None]).to(X.dtype.element_ty)

    w = tl.load(
        W + offs_d[:, None] * SW_D + offs_n[None, :] * SW_N,
        mask=mask_d[:, None] & mask_n[None, :],
        other=0.0,
    )
    acc = tl.dot(x_norm, w)
    if HAS_BIAS:
        acc += tl.load(Bias + offs_n, mask=mask_n, other=0.0)[None, :].to(tl.float32)
    if GELU:
        acc = _gelu_act(acc, FAST_GELU)
    tl.store(
        Out + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask_m[:, None] & mask_n[None, :]
    )


def bind_layernorm_matmul_fixed_out(
    x_2d, weight_2d, out_2d, bias=None, activation=None, eps=1e-5, config=None
):
    """Pre-bind fused LayerNorm+Linear writing into a fixed pre-allocated scratch tensor."""
    m, d = x_2d.shape
    n = weight_2d.shape[1]
    if d > 256:
        raise ValueError("Fused layernorm_matmul requires hidden dimension D <= 256")
    cfg = dict(config or {"bm": 32, "bn": 64, "warps": 4, "stages": 2})
    block_d = max(16, triton.next_power_of_2(d))
    bias_ptr = bias if bias is not None else x_2d
    fast_gelu = x_2d.dtype in (torch.float16, torch.bfloat16)
    grid = (triton.cdiv(m, cfg["bm"]), triton.cdiv(n, cfg["bn"]))
    return bind_compiled_kernel(
        _layernorm_matmul,
        grid,
        (
            x_2d,
            weight_2d,
            bias_ptr,
            out_2d,
            m,
            n,
            d,
            x_2d.stride(0),
            x_2d.stride(1),
            weight_2d.stride(0),
            weight_2d.stride(1),
            float(eps),
            cfg["bm"],
            cfg["bn"],
            block_d,
            bias is not None,
            activation == "gelu",
            fast_gelu,
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="layernorm-matmul-fixed",
        out_index=None,
    )
