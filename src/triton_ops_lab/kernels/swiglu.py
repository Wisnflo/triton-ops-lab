"""Fused SwiGLU (SiLU(gate) * up) & Packed SwiGLU Triton forward & backward kernels.

Features:
- Vectorized BLOCK=2048, num_warps=8 with full LDG.128/STG.128 alignment hints
- Hardware MUFU.EX2 + optional MUFU.RCP (tl.fdiv approx=True on Triton 3.7-3.9+)
- swiglu_packed([..., 2*D]) for zero-copy fused Gate+Up projection outputs
- Transparent C++ CUBIN v3 fast-dispatch cache eliminating ~60us Python overhead
"""

import torch
import triton
import triton.language as tl

from .capture import capture
from .cpp_launcher import fast_launch_cubin
from .launch import has_approx_fdiv

LOG2E = 1.4426950408889634


@triton.jit
def _swiglu_fwd(
    Gate,
    Up,
    Out,
    SIZE,
    BLOCK: tl.constexpr,
    USE_APPROX_FDIV: tl.constexpr = False,
):
    """Compute Out = silu(Gate) * Up in FP32 using hardware MUFU.EX2 (+ MUFU.RCP)."""
    tl.static_assert(BLOCK >= 32)
    tl.assume(SIZE > 0)

    base = tl.cast(tl.program_id(0), tl.int64) * BLOCK
    offs_i = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), BLOCK), BLOCK)
    offs = base + offs_i
    mask = offs < SIZE
    g = tl.load(Gate + base + offs_i, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(Up + base + offs_i, mask=mask, other=0.0).to(tl.float32)
    one = tl.cast(1.0, tl.float32)
    neg_log2e = tl.cast(-1.4426950408889634, tl.float32)
    denom = one + tl.math.exp2(g * neg_log2e)
    if USE_APPROX_FDIV:
        sig = tl.fdiv(one, denom, approx=True)
    else:
        sig = one / denom
    out = (g * sig) * u
    tl.store(Out + base + offs_i, out, mask=mask)


@triton.jit
def _swiglu_packed_fwd(
    GateUp,
    Out,
    M,
    D,
    stride_gum,
    stride_om,
    BLOCK_D: tl.constexpr,
    USE_APPROX_FDIV: tl.constexpr = False,
    EVEN_D: tl.constexpr = False,
    EVICT_STREAM: tl.constexpr = False,
):
    """Compute Out[m, d] = silu(GateUp[m, d]) * GateUp[m, D + d] without chunk copies."""
    tl.static_assert(BLOCK_D >= 32)
    tl.assume(M > 0)
    tl.assume(D > 0)

    # Row along grid.x (limit 2^31-1) so 128K+ context M >= 65536 never exceeds gridDim.y (65535).
    row = tl.program_id(0)
    pid_d = tl.program_id(1)
    cols = tl.max_contiguous(tl.multiple_of(pid_d * BLOCK_D + tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
    gu_base = tl.cast(row, tl.int64) * stride_gum
    if EVEN_D:
        if EVICT_STREAM:
            g = tl.load(GateUp + gu_base + cols, eviction_policy="evict_first").to(tl.float32)
            u = tl.load(GateUp + gu_base + D + cols, eviction_policy="evict_first").to(tl.float32)
        else:
            g = tl.load(GateUp + gu_base + cols).to(tl.float32)
            u = tl.load(GateUp + gu_base + D + cols).to(tl.float32)
    else:
        mask = cols < D
        if EVICT_STREAM:
            g = tl.load(GateUp + gu_base + cols, mask=mask, other=0.0, eviction_policy="evict_first").to(
                tl.float32
            )
            u = tl.load(
                GateUp + gu_base + D + cols, mask=mask, other=0.0, eviction_policy="evict_first"
            ).to(tl.float32)
        else:
            g = tl.load(GateUp + gu_base + cols, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(GateUp + gu_base + D + cols, mask=mask, other=0.0).to(tl.float32)
    one = tl.cast(1.0, tl.float32)
    neg_log2e = tl.cast(-1.4426950408889634, tl.float32)
    denom = one + tl.math.exp2(g * neg_log2e)
    if USE_APPROX_FDIV:
        sig = tl.fdiv(one, denom, approx=True)
    else:
        sig = one / denom
    out = (g * sig) * u
    out_ptr = Out + tl.cast(row, tl.int64) * stride_om + cols
    if EVEN_D:
        if EVICT_STREAM:
            tl.store(out_ptr, out, eviction_policy="evict_first")
        else:
            tl.store(out_ptr, out)
    else:
        if EVICT_STREAM:
            tl.store(out_ptr, out, mask=cols < D, eviction_policy="evict_first")
        else:
            tl.store(out_ptr, out, mask=cols < D)


@triton.jit
def _swiglu_bwd(
    GradOut,
    Gate,
    Up,
    GradGate,
    GradUp,
    SIZE,
    BLOCK: tl.constexpr,
    USE_APPROX_FDIV: tl.constexpr = False,
):
    """Fused SwiGLU backward: computes dGate and dUp in a single memory pass."""
    tl.static_assert(BLOCK >= 32)
    tl.assume(SIZE > 0)

    base = tl.cast(tl.program_id(0), tl.int64) * BLOCK
    offs_i = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), BLOCK), BLOCK)
    offs = base + offs_i
    mask = offs < SIZE
    dy = tl.load(GradOut + base + offs_i, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(Gate + base + offs_i, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(Up + base + offs_i, mask=mask, other=0.0).to(tl.float32)
    one = tl.cast(1.0, tl.float32)
    neg_log2e = tl.cast(-1.4426950408889634, tl.float32)
    denom = one + tl.math.exp2(g * neg_log2e)
    if USE_APPROX_FDIV:
        sig = tl.fdiv(one, denom, approx=True)
    else:
        sig = one / denom
    silu_g = g * sig
    du = dy * silu_g
    dg = dy * u * sig * (one + g * (one - sig))
    tl.store(GradGate + base + offs_i, dg, mask=mask)
    tl.store(GradUp + base + offs_i, du, mask=mask)


def swiglu(gate, up, *, out=None):
    """Compute fused SwiGLU forward: ``silu(gate) * up``."""
    g_c = gate if gate.is_contiguous() else gate.contiguous()
    u_c = up if up.is_contiguous() else up.contiguous()
    out_buf = torch.empty_like(g_c) if out is None else out
    size = g_c.numel()
    block = 2048 if size >= 8192 else 1024
    warps = 8 if block >= 2048 else 4
    approx = has_approx_fdiv() and g_c.dtype in (torch.float16, torch.bfloat16)
    grid = (triton.cdiv(size, block),)
    args = (g_c, u_c, out_buf, size, block, approx)
    key = ("swiglu_fwd", g_c.dtype, u_c.dtype, out_buf.dtype, block, approx)
    if not fast_launch_cubin(key, _swiglu_fwd, grid, args, num_warps=warps, num_stages=2, label="swiglu-fwd"):
        compiled = _swiglu_fwd[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, "swiglu-fwd")
    return out_buf


def swiglu_packed(gate_up, *, out=None):
    """Compute ``silu(gate_up[..., :D]) * gate_up[..., D:]`` directly on packed ``[..., 2*D]``."""
    orig_shape = gate_up.shape
    two_d = orig_shape[-1]
    if two_d % 2 != 0:
        raise ValueError("swiglu_packed requires even last dimension (2 * D)")
    d = two_d // 2
    gu_2d = (gate_up if gate_up.is_contiguous() else gate_up.contiguous()).view(-1, two_d)
    m = gu_2d.shape[0]
    out_shape = (*orig_shape[:-1], d)
    out_2d = (
        torch.empty((m, d), device=gu_2d.device, dtype=gu_2d.dtype)
        if out is None
        else out.view(m, d)
    )
    total_bytes = 3 * m * d * gu_2d.element_size()
    large_stream = total_bytes > (24 * 1024 * 1024)
    evict_stream = False
    if d >= 2048 and large_stream:
        block_d = 2048
        warps = 8
    else:
        block_d = 1024 if d >= 1024 else max(64, triton.next_power_of_2(d))
        warps = 4 if block_d <= 1024 else 8
    even_d = (d % block_d) == 0
    approx = has_approx_fdiv() and gu_2d.dtype in (torch.float16, torch.bfloat16)
    grid = (m, triton.cdiv(d, block_d))
    args = (gu_2d, out_2d, m, d, gu_2d.stride(0), out_2d.stride(0), block_d, approx, even_d, evict_stream)
    key = ("swiglu_packed_fwd", gu_2d.dtype, out_2d.dtype, block_d, approx, even_d, evict_stream)
    if not fast_launch_cubin(
        key, _swiglu_packed_fwd, grid, args, num_warps=warps, num_stages=2, label="swiglu-packed-fwd"
    ):
        compiled = _swiglu_packed_fwd[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, "swiglu-packed-fwd")
    return out_2d.view(out_shape) if out is None else out


def swiglu_backward(grad_out, gate, up):
    """Compute fused SwiGLU backward ``(grad_gate, grad_up)``."""
    dy_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
    g_c = gate if gate.is_contiguous() else gate.contiguous()
    u_c = up if up.is_contiguous() else up.contiguous()
    d_gate = torch.empty_like(g_c)
    d_up = torch.empty_like(u_c)
    size = g_c.numel()
    block = 2048 if size >= 8192 else 1024
    warps = 8 if block >= 2048 else 4
    approx = has_approx_fdiv() and g_c.dtype in (torch.float16, torch.bfloat16)
    grid = (triton.cdiv(size, block),)
    args = (dy_c, g_c, u_c, d_gate, d_up, size, block, approx)
    key = ("swiglu_bwd", dy_c.dtype, g_c.dtype, u_c.dtype, block, approx)
    if not fast_launch_cubin(key, _swiglu_bwd, grid, args, num_warps=warps, num_stages=2, label="swiglu-bwd"):
        compiled = _swiglu_bwd[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, "swiglu-bwd")
    return d_gate, d_up


def bind_swiglu_packed_fixed_out(gate_up, out):
    """Pre-bind packed SwiGLU writing directly into fixed ``out`` for C++ CubinSequence."""
    from .launch import bind_compiled_kernel

    d = gate_up.shape[-1] // 2
    m = gate_up.numel() // (2 * d)
    gu_2d = gate_up.view(m, 2 * d)
    out_2d = out.view(m, d)
    total_bytes = 3 * m * d * gu_2d.element_size()
    large_stream = total_bytes > (24 * 1024 * 1024)
    evict_stream = False
    if d >= 2048 and large_stream:
        block_d = 2048
        warps = 8
    else:
        block_d = 1024 if d >= 1024 else max(64, triton.next_power_of_2(d))
        warps = 4 if block_d <= 1024 else 8
    even_d = (d % block_d) == 0
    approx = has_approx_fdiv() and gu_2d.dtype in (torch.float16, torch.bfloat16)
    return bind_compiled_kernel(
        _swiglu_packed_fwd,
        (m, triton.cdiv(d, block_d)),
        (gu_2d, out_2d, m, d, gu_2d.stride(0), out_2d.stride(0), block_d, approx, even_d, evict_stream),
        num_warps=warps,
        num_stages=2,
        label="swiglu-packed-fixed",
        out_index=None,
    )
