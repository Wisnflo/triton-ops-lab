"""Triton GEMM (+Bias+GELU) backward kernels: fused dGELU+dBias (eliminates 1 full pass) + L4-tuned dA/dB."""

import torch
import triton
import triton.language as tl

from .capture import capture
from .matmul import _gemm, matmul as _matmul_fwd


@triton.jit
def _gelu_grad_expr(z, FAST_GELU: tl.constexpr):
    half = tl.cast(0.5, tl.float32)
    one = tl.cast(1.0, tl.float32)
    if FAST_GELU:
        # Exact derivative of tanh-approximate GELU via hardware MUFU.TANH:
        # u = z * (c0 + c1 * z^2), t = tanh(u)
        # d/dz [0.5 * z * (1 + t)] = 0.5 * (1 + t) + 0.5 * z * (1 - t^2) * (c0 + 3*c1*z^2)
        c0 = tl.cast(0.7978845608028654, tl.float32)
        c1 = tl.cast(0.035677408136300125, tl.float32)
        three_c1 = tl.cast(0.10703222440890038, tl.float32)
        z2 = z * z
        u = z * (c0 + c1 * z2)
        t = tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            [u],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        sech2 = one - t * t
        du_dz = c0 + three_c1 * z2
        return half * (one + t) + half * z * sech2 * du_dz
    inv_sqrt2 = tl.cast(0.7071067811865476, tl.float32)
    inv_sqrt2pi = tl.cast(0.3989422804014327, tl.float32)
    cdf = half * (one + tl.math.erf(z * inv_sqrt2))
    pdf = inv_sqrt2pi * tl.math.exp(-half * z * z)
    return cdf + z * pdf


@triton.jit
def _gelu_bwd_kernel(
    GradOut,
    PreAct,
    GradPreAct,
    SIZE,
    FAST_GELU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute dZ = dY * gelu'(Z) in FP32 with MUFU.TANH for FP16/BF16 and erf for FP32."""
    tl.static_assert(BLOCK >= 32)
    tl.assume(SIZE > 0)

    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < SIZE
    dy = tl.load(GradOut + offs, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(PreAct + offs, mask=mask, other=0.0).to(tl.float32)
    grad = _gelu_grad_expr(z, FAST_GELU)
    tl.store(GradPreAct + offs, dy * grad, mask=mask)


@triton.jit
def _fused_gelu_bias_bwd_kernel(
    GradOut,
    PreAct,
    GradPreAct,
    GradBias,
    M,
    N,
    stride_gom,
    stride_gon,
    stride_zm,
    stride_zn,
    stride_dzm,
    stride_dzn,
    FAST_GELU: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Fused dGELU + dBias kernel: computes dZ and reduces dBias in one pass (zero atomic_add).

    Eliminates 1 full [M, N] global memory read pass and 1 kernel launch compared to
    separate ``_gelu_bwd_kernel`` + ``_bias_grad_kernel``.
    """
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(stride_gon == 1)
    tl.assume(stride_zn == 1)
    tl.assume(stride_dzn == 1)

    pid_n = tl.program_id(0)
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    mask_n = offs_n < N
    acc_bias = tl.zeros((BN,), dtype=tl.float32)

    m_tiles = tl.cdiv(M, BM)
    for m_idx in range(0, m_tiles):
        offs_m = m_idx * BM + tl.arange(0, BM)
        mask = (offs_m[:, None] < M) & mask_n[None, :]
        go_ptrs = (
            GradOut
            + tl.cast(offs_m[:, None], tl.int64) * stride_gom
            + tl.cast(offs_n[None, :], tl.int64) * stride_gon
        )
        z_ptrs = (
            PreAct
            + tl.cast(offs_m[:, None], tl.int64) * stride_zm
            + tl.cast(offs_n[None, :], tl.int64) * stride_zn
        )
        dz_ptrs = (
            GradPreAct
            + tl.cast(offs_m[:, None], tl.int64) * stride_dzm
            + tl.cast(offs_n[None, :], tl.int64) * stride_dzn
        )
        dy = tl.load(go_ptrs, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptrs, mask=mask, other=0.0).to(tl.float32)
        dz = dy * _gelu_grad_expr(z, FAST_GELU)
        tl.store(dz_ptrs, dz, mask=mask)
        acc_bias += tl.sum(dz, axis=0)

    tl.store(GradBias + offs_n, acc_bias, mask=mask_n)


@triton.jit
def _bias_grad_kernel(
    GradPreAct,
    GradBias,
    M,
    N,
    stride_m,
    stride_n,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Race-free column reduction dBias[j] = sum_i dZ[i, j] in FP32 (zero atomic_add)."""
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(stride_m > 0)
    tl.assume(stride_n > 0)

    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    acc = tl.zeros((BN,), dtype=tl.float32)

    m_tiles = tl.cdiv(M, BM)
    for m_idx in range(0, m_tiles):
        offs_m = m_idx * BM + tl.arange(0, BM)
        mask = (offs_m[:, None] < M) & mask_n[None, :]
        ptrs = (
            GradPreAct
            + tl.cast(offs_m[:, None], tl.int64) * stride_m
            + tl.cast(offs_n[None, :], tl.int64) * stride_n
        )
        tile = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(tile, axis=0)

    tl.store(GradBias + offs_n, acc, mask=mask_n)


def _default_bwd_gemm_config(m, n, k):
    if m >= 128 and n >= 128 and k >= 128:
        return {"bm": 64, "bn": 64, "bk": 32, "warps": 4, "stages": 3, "group": 8}
    return {"bm": 32, "bn": 64, "bk": 32, "warps": 4, "stages": 2, "group": 8}


def matmul_backward(
    grad_out,
    a,
    b,
    *,
    has_bias=False,
    activation=None,
    bias=None,
    pre_act=None,
    needs_grad_a=True,
    needs_grad_b=True,
    needs_grad_bias=None,
    config=None,
    fuse_gelu_bias=True,
):
    """Compute (grad_a, grad_b, grad_bias) for Y = act(A @ B + bias) using Triton kernels.

    When ``activation == "gelu"`` and ``has_bias and needs_grad_bias`` and
    ``fuse_gelu_bias=True``, launches a single fused ``_fused_gelu_bias_bwd_kernel``
    that writes ``dZ`` and accumulates ``dBias`` in one pass (saving 1 kernel launch
    and 1 full global read of ``dZ``).
    """
    if needs_grad_bias is None:
        needs_grad_bias = has_bias
    m, k = a.shape
    n = b.shape[1]
    cfg = config or _default_bwd_gemm_config(m, n, k)
    grad_out_c = grad_out.contiguous()

    grad_bias = None
    fused_bias_done = False

    if activation == "gelu":
        if pre_act is None:
            pre_act = _matmul_fwd(a, b, bias=bias, activation=None, variant="fused", config=cfg)
        pre_act_c = pre_act.contiguous()
        grad_z = torch.empty_like(grad_out_c)
        fast_gelu = grad_out_c.dtype in (torch.float16, torch.bfloat16)
        if has_bias and needs_grad_bias and fuse_gelu_bias:
            grad_bias = torch.empty((n,), device=a.device, dtype=a.dtype)
            bm_f, bn_f = 64, 32 if n <= 256 else 64
            compiled_fused = _fused_gelu_bias_bwd_kernel[(triton.cdiv(n, bn_f),)](
                grad_out_c,
                pre_act_c,
                grad_z,
                grad_bias,
                m,
                n,
                grad_out_c.stride(0),
                grad_out_c.stride(1),
                pre_act_c.stride(0),
                pre_act_c.stride(1),
                grad_z.stride(0),
                grad_z.stride(1),
                fast_gelu,
                bm_f,
                bn_f,
                num_warps=4,
                num_stages=2,
            )
            capture(compiled_fused, "matmul-bwd-fused-gelu-bias")
            fused_bias_done = True
        else:
            compiled_gelu = _gelu_bwd_kernel[(triton.cdiv(m * n, 256),)](
                grad_out_c,
                pre_act_c,
                grad_z,
                m * n,
                fast_gelu,
                256,
                num_warps=4,
                num_stages=2,
            )
            capture(compiled_gelu, "matmul-bwd-gelu")
    else:
        grad_z = grad_out_c

    grad_a = None
    if needs_grad_a:
        bt = b.transpose(0, 1)
        grad_a = torch.empty((m, k), device=a.device, dtype=a.dtype)
        even_n = n % cfg["bk"] == 0
        compiled_da = _gemm[(triton.cdiv(m, cfg["bm"]) * triton.cdiv(k, cfg["bn"]),)](
            grad_z,
            bt,
            grad_z,
            grad_z,
            grad_a,
            m,
            k,
            n,
            *grad_z.stride(),
            *bt.stride(),
            k,
            1,
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
            cfg.get("group", 8),
            False,
            False,
            False,
            False,
            even_n,
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
        )
        capture(compiled_da, "matmul-bwd-da")

    grad_b = None
    if needs_grad_b:
        at = a.transpose(0, 1)
        grad_b = torch.empty((k, n), device=b.device, dtype=b.dtype)
        even_m = m % cfg["bk"] == 0
        compiled_db = _gemm[(triton.cdiv(k, cfg["bm"]) * triton.cdiv(n, cfg["bn"]),)](
            at,
            grad_z,
            grad_z,
            grad_z,
            grad_b,
            k,
            n,
            m,
            *at.stride(),
            *grad_z.stride(),
            n,
            1,
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
            cfg.get("group", 8),
            False,
            False,
            False,
            False,
            even_m,
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
        )
        capture(compiled_db, "matmul-bwd-db")

    if has_bias and needs_grad_bias and not fused_bias_done:
        grad_bias = torch.empty((n,), device=a.device, dtype=a.dtype)
        bm_red, bn_red = 64, 64
        compiled_dbias = _bias_grad_kernel[(triton.cdiv(n, bn_red),)](
            grad_z,
            grad_bias,
            m,
            n,
            grad_z.stride(0),
            grad_z.stride(1),
            bm_red,
            bn_red,
            num_warps=4,
            num_stages=2,
        )
        capture(compiled_dbias, "matmul-bwd-dbias")

    return grad_a, grad_b, grad_bias
