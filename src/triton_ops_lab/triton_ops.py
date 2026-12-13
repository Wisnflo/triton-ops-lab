"""PyTorch torch.library.triton_op + wrap_triton + register_autograd custom operator registrations.

Importing this module registers the ``triton_ops_lab::*`` custom operators, their
fake/meta kernels, and autograd backward formulas without eagerly importing Triton,
so CPU/Meta schema and FakeTensor checks run on any host while CUDA execution
lowers cleanly through ``torch.compile(fullgraph=True)``, CUDA Graphs, and
``torch.autograd``.
"""

import math
from typing import Optional

import torch
from torch.library import triton_op, wrap_triton

LOG2E = 1.4426950408889634


@triton_op("triton_ops_lab::matmul", mutates_args=())
def triton_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    activation: str = "",
    bm: int = 32,
    bn: int = 64,
    bk: int = 32,
    warps: int = 4,
    stages: int = 2,
    group: int = 8,
) -> torch.Tensor:
    import triton

    from .kernels.matmul import _gemm

    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    bias_ptr = bias if bias is not None else a
    res_ptr = residual if residual is not None else a
    rm, rn = residual.stride() if residual is not None else (n, 1)
    fast_gelu = a.dtype in (torch.float16, torch.bfloat16)
    even_k = k % bk == 0
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    wrap_triton(_gemm)[grid](
        a,
        b,
        bias_ptr,
        res_ptr,
        out,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        rm,
        rn,
        bm,
        bn,
        bk,
        group,
        bias is not None,
        activation == "gelu",
        fast_gelu,
        residual is not None,
        even_k,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton_matmul.register_fake
def _triton_matmul_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    activation: str = "",
    bm: int = 32,
    bn: int = 64,
    bk: int = 32,
    warps: int = 4,
    stages: int = 2,
    group: int = 8,
) -> torch.Tensor:
    torch._check(a.ndim == 2 and b.ndim == 2, lambda: "matmul requires 2D tensors")
    torch._check(a.shape[1] == b.shape[0], lambda: "matmul inner dimensions must match")
    return torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=a.dtype)


def _triton_matmul_setup_context(ctx, inputs, output):
    a, b, bias, residual, activation, bm, bn, bk, warps, stages, group = inputs
    ctx.save_for_backward(a, b, bias)
    ctx.has_bias = bias is not None
    ctx.has_residual = residual is not None
    ctx.activation = activation
    ctx.cfg = {"bm": bm, "bn": bn, "bk": bk, "warps": warps, "stages": stages, "group": group}


def _triton_matmul_backward(ctx, grad_out):
    from .kernels.matmul_bwd import matmul_backward

    a, b, bias = ctx.saved_tensors
    grad_a, grad_b, grad_bias = matmul_backward(
        grad_out,
        a,
        b,
        has_bias=ctx.has_bias,
        activation=ctx.activation or None,
        bias=bias,
        needs_grad_a=ctx.needs_input_grad[0],
        needs_grad_b=ctx.needs_input_grad[1],
        needs_grad_bias=ctx.needs_input_grad[2],
        config=ctx.cfg,
    )
    grad_res = grad_out if (ctx.has_residual and ctx.needs_input_grad[3]) else None
    return (grad_a, grad_b, grad_bias, grad_res, None, None, None, None, None, None, None)


triton_matmul.register_autograd(_triton_matmul_backward, setup_context=_triton_matmul_setup_context)


@triton_op("triton_ops_lab::attention", mutates_args=())
def triton_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    out_bnhd: bool = False,
    bm: int = 32,
    bn: int = 32,
    warps: int = 4,
    stages: int = 2,
) -> torch.Tensor:
    import triton

    from .kernels.attention import _attention

    b, h, n, d = q.shape
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    if out_bnhd:
        out_buf = torch.empty((b, n, h, d), device=q.device, dtype=q.dtype)
        out_view = out_buf.transpose(1, 2)
    else:
        out_buf = torch.empty((b, h, n, d), device=q.device, dtype=q.dtype)
        out_view = out_buf
    grid = (triton.cdiv(n, bm), b * h)
    wrap_triton(_attention)[grid](
        q,
        k,
        v,
        out_view,
        h,
        n,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out_view.stride(0),
        out_view.stride(1),
        out_view.stride(2),
        out_view.stride(3),
        qk_scale,
        d,
        causal,
        bm,
        bn,
        False,
        0.0,
        False,
        False,
        0,
        num_warps=warps,
        num_stages=stages,
    )
    return out_buf


@triton_attention.register_fake
def _triton_attention_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    out_bnhd: bool = False,
    bm: int = 32,
    bn: int = 32,
    warps: int = 4,
    stages: int = 2,
) -> torch.Tensor:
    torch._check(q.ndim == 4, lambda: "attention requires 4D [B,H,N,D] tensors")
    b, h, n, d = q.shape
    shape = (b, n, h, d) if out_bnhd else (b, h, n, d)
    return torch.empty(shape, device=q.device, dtype=q.dtype)


def _triton_attention_setup_context(ctx, inputs, output):
    q, k, v, causal, out_bnhd, bm, bn, warps, stages = inputs
    ctx.save_for_backward(q, k, v, output)
    ctx.causal = causal
    ctx.out_bnhd = out_bnhd
    ctx.cfg = {"bm": bm, "bn": bn, "warps": warps, "stages": stages}


def _triton_attention_backward(ctx, grad_out):
    from .kernels.attention_bwd import attention_backward, attention_fwd_lse

    q, k, v, out = ctx.saved_tensors
    if ctx.out_bnhd:
        grad_out = grad_out.transpose(1, 2).contiguous()
        out = out.transpose(1, 2).contiguous()
    else:
        grad_out = grad_out.contiguous()
    _, lse = attention_fwd_lse(q, k, v, causal=ctx.causal, config=ctx.cfg)
    dq, dk, dv = attention_backward(
        grad_out, q, k, v, out, lse, causal=ctx.causal, config=ctx.cfg
    )
    return (dq, dk, dv, None, None, None, None, None, None)


triton_attention.register_autograd(
    _triton_attention_backward, setup_context=_triton_attention_setup_context
)


@triton_op("triton_ops_lab::attention_lse", mutates_args=())
def triton_attention_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    bm: int = 32,
    bn: int = 32,
    warps: int = 4,
    stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FlashAttention forward returning (Out, LSE_log2) for zero-recompute FlashAttention-2 backward."""
    import triton

    from .kernels.attention_bwd import _attention_fwd_lse

    b, h, n, d = q.shape
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    out = torch.empty((b, h, n, d), device=q.device, dtype=q.dtype)
    lse = torch.empty((b, h, n), device=q.device, dtype=torch.float32)
    grid = (triton.cdiv(n, bm), b * h)
    wrap_triton(_attention_fwd_lse)[grid](
        q,
        k,
        v,
        out,
        lse,
        h,
        n,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        qk_scale,
        d,
        causal,
        bm,
        bn,
        num_warps=warps,
        num_stages=stages,
    )
    return out, lse


@triton_attention_lse.register_fake
def _triton_attention_lse_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    bm: int = 32,
    bn: int = 32,
    warps: int = 4,
    stages: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch._check(q.ndim == 4, lambda: "attention_lse requires 4D [B,H,N,D] tensors")
    b, h, n, d = q.shape
    return (
        torch.empty((b, h, n, d), device=q.device, dtype=q.dtype),
        torch.empty((b, h, n), device=q.device, dtype=torch.float32),
    )


def _triton_attention_lse_setup_context(ctx, inputs, output):
    q, k, v, causal, bm, bn, warps, stages = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse)
    ctx.causal = causal
    ctx.cfg = {"bm": bm, "bn": bn, "warps": warps, "stages": stages}


def _triton_attention_lse_backward(ctx, grad_out, _grad_lse):
    from .kernels.attention_bwd import attention_backward

    q, k, v, out, lse = ctx.saved_tensors
    dq, dk, dv = attention_backward(
        grad_out.contiguous(), q, k, v, out, lse, causal=ctx.causal, config=ctx.cfg
    )
    return (dq, dk, dv, None, None, None, None, None)


triton_attention_lse.register_autograd(
    _triton_attention_lse_backward, setup_context=_triton_attention_lse_setup_context
)


@triton_op("triton_ops_lab::gqa_attention", mutates_args=())
def triton_gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    bm: int = 32,
    bn: int = 32,
    warps: int = 4,
    stages: int = 2,
) -> torch.Tensor:
    import triton

    from .kernels.gqa import _gqa_attention
    from .kernels.launch import has_approx_fdiv

    b, h_q, n_q, d = q.shape
    h_kv, n_kv = k.shape[1], k.shape[2]
    group_size = h_q // h_kv
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    out = torch.empty((b, h_q, n_q, d), device=q.device, dtype=q.dtype)
    grid = (triton.cdiv(n_q, bm), b * h_q)
    wrap_triton(_gqa_attention)[grid](
        q,
        k,
        v,
        out,
        h_q,
        n_q,
        n_kv,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        qk_scale,
        group_size,
        d,
        causal,
        bm,
        bn,
        has_approx_fdiv(),
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton_gqa_attention.register_fake
def _triton_gqa_attention_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    bm: int = 32,
    bn: int = 32,
    warps: int = 4,
    stages: int = 2,
) -> torch.Tensor:
    torch._check(q.ndim == 4 and k.ndim == 4, lambda: "gqa_attention requires 4D tensors")
    torch._check(q.shape[1] % k.shape[1] == 0, lambda: "H_q must be divisible by H_kv")
    return torch.empty(q.shape, device=q.device, dtype=q.dtype)


@triton_op("triton_ops_lab::mla_attention", mutates_args=())
def triton_mla_attention(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    causal: bool = False,
    scale: float = 0.0,
    bm: int = 32,
    bn: int = 32,
    warps: int = 4,
    stages: int = 2,
) -> torch.Tensor:
    import triton

    from .kernels.launch import has_approx_fdiv
    from .kernels.mla import _mla_attention

    b, h, n_q, d_c = q_nope.shape
    d_r = q_rope.shape[-1]
    n_kv = kv_latent.shape[1]
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale <= 0.0 else float(scale)
    qk_scale = sm_scale * LOG2E
    out = torch.empty((b, h, n_q, d_c), device=q_nope.device, dtype=q_nope.dtype)
    grid = (triton.cdiv(n_q, bm), b * h)
    wrap_triton(_mla_attention)[grid](
        q_nope,
        q_rope,
        kv_latent,
        k_rope,
        out,
        h,
        n_q,
        n_kv,
        q_nope.stride(0),
        q_nope.stride(1),
        q_nope.stride(2),
        q_nope.stride(3),
        q_rope.stride(0),
        q_rope.stride(1),
        q_rope.stride(2),
        q_rope.stride(3),
        kv_latent.stride(0),
        kv_latent.stride(1),
        kv_latent.stride(2),
        k_rope.stride(0),
        k_rope.stride(1),
        k_rope.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        qk_scale,
        d_c,
        d_r,
        causal,
        bm,
        bn,
        has_approx_fdiv(),
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton_mla_attention.register_fake
def _triton_mla_attention_fake(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_latent: torch.Tensor,
    k_rope: torch.Tensor,
    causal: bool = False,
    scale: float = 0.0,
    bm: int = 32,
    bn: int = 32,
    warps: int = 4,
    stages: int = 2,
) -> torch.Tensor:
    torch._check(
        q_nope.ndim == 4 and kv_latent.ndim == 3,
        lambda: "mla_attention requires 4D q_nope and 3D kv_latent",
    )
    return torch.empty(q_nope.shape, device=q_nope.device, dtype=q_nope.dtype)


@triton_op("triton_ops_lab::layernorm", mutates_args=())
def triton_layernorm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    import triton

    from .kernels.layernorm import _choose_warps, _layernorm

    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.reshape(-1, d)
    n = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d)
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    w_ptr = weight if weight is not None else x_2d
    b_ptr = bias if bias is not None else x_2d
    wrap_triton(_layernorm)[(n,)](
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
        num_warps=warps,
        num_stages=2,
    )
    return out_2d.view(orig_shape)


@triton_layernorm.register_fake
def _triton_layernorm_fake(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    torch._check(x.ndim >= 2, lambda: "layernorm requires >=2D tensor")
    return torch.empty_like(x)


@triton_op("triton_ops_lab::residual_layernorm", mutates_args=())
def triton_residual_layernorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    import triton

    from .kernels.layernorm import _choose_warps, _residual_layernorm

    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.reshape(-1, d)
    r_2d = residual.reshape(-1, d)
    n = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d)
    h_2d = torch.empty_like(x_2d)
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    w_ptr = weight if weight is not None else x_2d
    b_ptr = bias if bias is not None else x_2d
    wrap_triton(_residual_layernorm)[(n,)](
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
        weight is not None,
        bias is not None,
        block_d,
        num_warps=warps,
        num_stages=2,
    )
    return out_2d.view(orig_shape), h_2d.view(orig_shape)


@triton_residual_layernorm.register_fake
def _triton_residual_layernorm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch._check(x.shape == residual.shape, lambda: "residual must match x shape")
    return torch.empty_like(x), torch.empty_like(x)


@triton_op("triton_ops_lab::conv2d", mutates_args=())
def triton_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    stride: int = 1,
    padding: int = 0,
    activation: str = "",
    bm: int = 32,
    bn: int = 32,
    bk: int = 32,
    warps: int = 4,
    stages: int = 2,
) -> torch.Tensor:
    import triton

    from .kernels.conv2d import _conv, _conv1x1

    b, c, h, w = x.shape
    oc, _, kh, kw = weight.shape
    oh = (h + 2 * padding - kh) // stride + 1
    ow = (w + 2 * padding - kw) // stride + 1
    out = torch.empty((b, oc, oh, ow), device=x.device, dtype=x.dtype)
    relu = activation == "relu"
    grid = (triton.cdiv(oh * ow, bm), triton.cdiv(oc, bn), b)
    if kh == 1 and kw == 1:
        direct_gemm = stride == 1 and padding == 0
        wrap_triton(_conv1x1)[grid](
            x,
            weight,
            out,
            c,
            h,
            w,
            oc,
            oh,
            ow,
            stride,
            padding,
            relu,
            bm,
            bn,
            bk,
            direct_gemm,
            num_warps=warps,
            num_stages=stages,
        )
    else:
        wrap_triton(_conv)[grid](
            x,
            weight,
            out,
            c,
            h,
            w,
            oc,
            oh,
            ow,
            stride,
            padding,
            relu,
            bm,
            bn,
            bk,
            num_warps=warps,
            num_stages=stages,
        )
    return out


@triton_conv2d.register_fake
def _triton_conv2d_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    stride: int = 1,
    padding: int = 0,
    activation: str = "",
    bm: int = 32,
    bn: int = 32,
    bk: int = 32,
    warps: int = 4,
    stages: int = 2,
) -> torch.Tensor:
    torch._check(x.ndim == 4 and weight.ndim == 4, lambda: "conv2d requires 4D NCHW/OIHW tensors")
    b, _, h, w = x.shape
    oc, _, kh, kw = weight.shape
    oh = (h + 2 * padding - kh) // stride + 1
    ow = (w + 2 * padding - kw) // stride + 1
    return torch.empty((b, oc, oh, ow), device=x.device, dtype=x.dtype)


@triton_op("triton_ops_lab::rmsnorm", mutates_args=())
def triton_rmsnorm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    import triton

    from .kernels.rmsnorm import _choose_warps, _rmsnorm_fwd

    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.contiguous().view(-1, d)
    n = x_2d.shape[0]
    out_2d = torch.empty_like(x_2d)
    rstd = torch.empty((n,), device=x.device, dtype=torch.float32)
    block_d = max(16, triton.next_power_of_2(d))
    warps = _choose_warps(block_d)
    w_ptr = weight.contiguous() if weight is not None else x_2d
    wrap_triton(_rmsnorm_fwd)[(n,)](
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
    return out_2d.view(orig_shape), rstd


@triton_rmsnorm.register_fake
def _triton_rmsnorm_fake(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch._check(x.ndim >= 2, lambda: "rmsnorm requires >=2D tensor")
    n = x.numel() // x.shape[-1]
    return torch.empty_like(x), torch.empty((n,), device=x.device, dtype=torch.float32)


def _triton_rmsnorm_setup_context(ctx, inputs, output):
    x, weight, eps = inputs
    _, rstd = output
    ctx.save_for_backward(x, weight, rstd)
    ctx.eps = eps


def _triton_rmsnorm_backward(ctx, grad_out, _grad_rstd):
    from .kernels.rmsnorm import rmsnorm_backward

    x, weight, rstd = ctx.saved_tensors
    dx, dw = rmsnorm_backward(grad_out, x, weight, rstd)
    return (dx, dw if ctx.needs_input_grad[1] else None, None)


triton_rmsnorm.register_autograd(
    _triton_rmsnorm_backward, setup_context=_triton_rmsnorm_setup_context
)


@triton_op("triton_ops_lab::swiglu", mutates_args=())
def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    import triton

    from .kernels.swiglu import _swiglu_fwd

    g_c = gate.contiguous()
    u_c = up.contiguous()
    out = torch.empty_like(g_c)
    size = g_c.numel()
    block = 2048 if size >= 8192 else 1024
    warps = 8 if block >= 2048 else 4
    wrap_triton(_swiglu_fwd)[(triton.cdiv(size, block),)](
        g_c, u_c, out, size, block, num_warps=warps, num_stages=2
    )
    return out


@triton_swiglu.register_fake
def _triton_swiglu_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    torch._check(gate.shape == up.shape, lambda: "swiglu requires matching gate and up shapes")
    return torch.empty_like(gate)


def _triton_swiglu_setup_context(ctx, inputs, output):
    gate, up = inputs
    ctx.save_for_backward(gate, up)


def _triton_swiglu_backward(ctx, grad_out):
    from .kernels.swiglu import swiglu_backward

    gate, up = ctx.saved_tensors
    dg, du = swiglu_backward(grad_out, gate, up)
    return (dg if ctx.needs_input_grad[0] else None, du if ctx.needs_input_grad[1] else None)


triton_swiglu.register_autograd(
    _triton_swiglu_backward, setup_context=_triton_swiglu_setup_context
)


@triton_op("triton_ops_lab::rope", mutates_args=())
def triton_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    import triton

    from .kernels.rope import _choose_rope_block_n, _rope_kernel

    b, h, n, d = x.shape
    half_d = d // 2
    cos_2d = cos[:n, :half_d].contiguous()
    sin_2d = sin[:n, :half_d].contiguous()
    out = torch.empty((b, h, n, d), device=x.device, dtype=x.dtype)
    block_hd = max(16, triton.next_power_of_2(half_d))
    block_n = _choose_rope_block_n(n, block_hd)
    warps = 2 if (block_n * block_hd <= 512) else 4
    wrap_triton(_rope_kernel)[(triton.cdiv(n, block_n), b * h)](
        x,
        cos_2d,
        sin_2d,
        out,
        h,
        n,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        cos_2d.stride(0),
        cos_2d.stride(1),
        sin_2d.stride(0),
        sin_2d.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        half_d,
        block_n,
        block_hd,
        False,
        num_warps=warps,
        num_stages=2,
    )
    return out


@triton_rope.register_fake
def _triton_rope_fake(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    torch._check(x.ndim == 4 and x.shape[-1] % 2 == 0, lambda: "rope requires 4D [B,H,N,D] even D")
    return torch.empty_like(x)


def _triton_rope_setup_context(ctx, inputs, output):
    _, cos, sin = inputs
    ctx.save_for_backward(cos, sin)


def _triton_rope_backward(ctx, grad_out):
    from .kernels.rope import rope_backward

    cos, sin = ctx.saved_tensors
    dx = rope_backward(grad_out, cos, sin)
    return (dx, None, None)


triton_rope.register_autograd(_triton_rope_backward, setup_context=_triton_rope_setup_context)


@triton_op("triton_ops_lab::fused_linear_ce", mutates_args=())
def triton_fused_linear_ce(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    chunk_size: int = 256,
) -> torch.Tensor:
    from .kernels.fused_linear_ce import fused_linear_cross_entropy_fwd_bwd

    loss, _, _, _ = fused_linear_cross_entropy_fwd_bwd(
        x,
        weight,
        targets,
        bias=bias,
        ignore_index=ignore_index,
        chunk_size=chunk_size,
        compute_grad=False,
    )
    return loss


@triton_fused_linear_ce.register_fake
def _triton_fused_linear_ce_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    chunk_size: int = 256,
) -> torch.Tensor:
    torch._check(x.ndim == 2 and weight.ndim == 2, lambda: "fused_linear_ce requires 2D x/weight")
    torch._check(x.shape[1] == weight.shape[1], lambda: "hidden dim mismatch in fused_linear_ce")
    return torch.empty((), device=x.device, dtype=torch.float32)


def _triton_fused_linear_ce_setup_context(ctx, inputs, output):
    x, weight, targets, bias, ignore_index, chunk_size = inputs
    ctx.save_for_backward(x, weight, targets, bias)
    ctx.ignore_index = ignore_index
    ctx.chunk_size = chunk_size


def _triton_fused_linear_ce_backward(ctx, grad_loss):
    from .kernels.fused_linear_ce import fused_linear_cross_entropy_fwd_bwd

    x, weight, targets, bias = ctx.saved_tensors
    _, gx, gw, gb = fused_linear_cross_entropy_fwd_bwd(
        x,
        weight,
        targets,
        bias=bias,
        ignore_index=ctx.ignore_index,
        chunk_size=ctx.chunk_size,
        compute_grad=True,
    )
    scale = grad_loss.to(torch.float32)
    dx = (gx.float() * scale).to(x.dtype) if (gx is not None and ctx.needs_input_grad[0]) else None
    dw = (
        (gw.float() * scale).to(weight.dtype)
        if (gw is not None and ctx.needs_input_grad[1])
        else None
    )
    db = (
        (gb.float() * scale).to(bias.dtype)
        if (gb is not None and bias is not None and ctx.needs_input_grad[3])
        else None
    )
    return (dx, dw, None, db, None, None)


triton_fused_linear_ce.register_autograd(
    _triton_fused_linear_ce_backward, setup_context=_triton_fused_linear_ce_setup_context
)


REGISTERED_OPS = (
    "triton_ops_lab::matmul",
    "triton_ops_lab::attention",
    "triton_ops_lab::attention_lse",
    "triton_ops_lab::gqa_attention",
    "triton_ops_lab::mla_attention",
    "triton_ops_lab::layernorm",
    "triton_ops_lab::residual_layernorm",
    "triton_ops_lab::conv2d",
    "triton_ops_lab::rmsnorm",
    "triton_ops_lab::swiglu",
    "triton_ops_lab::rope",
    "triton_ops_lab::fused_linear_ce",
)
