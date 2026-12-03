"""Fused SwiGLU (SiLU(gate) * up) Triton forward & backward kernels (zero atomic_add, f64_ops=0)."""

import torch
import triton
import triton.language as tl

from .capture import capture

LOG2E = 1.4426950408889634


@triton.jit
def _swiglu_fwd(
    Gate,
    Up,
    Out,
    SIZE,
    BLOCK: tl.constexpr,
):
    """Compute Out = silu(Gate) * Up in FP32 using hardware MUFU.EX2."""
    tl.static_assert(BLOCK >= 32)
    tl.assume(SIZE > 0)

    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < SIZE
    g = tl.load(Gate + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(Up + offs, mask=mask, other=0.0).to(tl.float32)
    one = tl.cast(1.0, tl.float32)
    neg_log2e = tl.cast(-1.4426950408889634, tl.float32)
    sig = one / (one + tl.math.exp2(g * neg_log2e))
    out = (g * sig) * u
    tl.store(Out + offs, out, mask=mask)


@triton.jit
def _swiglu_bwd(
    GradOut,
    Gate,
    Up,
    GradGate,
    GradUp,
    SIZE,
    BLOCK: tl.constexpr,
):
    """Fused SwiGLU backward: computes dGate and dUp in a single memory pass."""
    tl.static_assert(BLOCK >= 32)
    tl.assume(SIZE > 0)

    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < SIZE
    dy = tl.load(GradOut + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(Gate + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(Up + offs, mask=mask, other=0.0).to(tl.float32)
    one = tl.cast(1.0, tl.float32)
    neg_log2e = tl.cast(-1.4426950408889634, tl.float32)
    sig = one / (one + tl.math.exp2(g * neg_log2e))
    silu_g = g * sig
    du = dy * silu_g
    dg = dy * u * sig * (one + g * (one - sig))
    tl.store(GradGate + offs, dg, mask=mask)
    tl.store(GradUp + offs, du, mask=mask)


def swiglu(gate, up):
    """Compute fused SwiGLU forward: ``silu(gate) * up``."""
    g_c = gate.contiguous()
    u_c = up.contiguous()
    out = torch.empty_like(g_c)
    size = g_c.numel()
    block = 1024
    compiled = _swiglu_fwd[(triton.cdiv(size, block),)](
        g_c,
        u_c,
        out,
        size,
        block,
        num_warps=4,
        num_stages=2,
    )
    capture(compiled, "swiglu-fwd")
    return out


def swiglu_backward(grad_out, gate, up):
    """Compute fused SwiGLU backward ``(grad_gate, grad_up)``."""
    dy_c = grad_out.contiguous()
    g_c = gate.contiguous()
    u_c = up.contiguous()
    d_gate = torch.empty_like(g_c)
    d_up = torch.empty_like(u_c)
    size = g_c.numel()
    block = 1024
    compiled = _swiglu_bwd[(triton.cdiv(size, block),)](
        dy_c,
        g_c,
        u_c,
        d_gate,
        d_up,
        size,
        block,
        num_warps=4,
        num_stages=2,
    )
    capture(compiled, "swiglu-bwd")
    return d_gate, d_up
