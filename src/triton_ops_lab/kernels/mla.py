"""Multi-Head Latent Attention (MLA, DeepSeek absorbed compressed-KV + decoupled RoPE) Triton kernel."""

import math

import torch
import triton
import triton.language as tl

from ..contracts import BoundTensorGuard
from .capture import capture
from .launch import bind_compiled_kernel, has_approx_fdiv

LOG2E = 1.4426950408889634


@triton.jit
def _mla_attention(
    Q_nope,
    Q_rope,
    KV_latent,
    K_rope,
    Out,
    H,
    N_Q,
    N_KV,
    stride_qnb,
    stride_qnh,
    stride_qnn,
    stride_qnd,
    stride_qrb,
    stride_qrh,
    stride_qrn,
    stride_qrd,
    stride_kvb,
    stride_kvn,
    stride_kvd,
    stride_krb,
    stride_krn,
    stride_krd,
    stride_ob,
    stride_oh,
    stride_on,
    stride_od,
    QK_SCALE,
    D_C: tl.constexpr,
    D_R: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    USE_APPROX_FDIV: tl.constexpr,
):
    """DeepSeek-style absorbed MLA forward kernel with strided view support.

    Computes ``S = (Q_nope @ KV_latent^T + Q_rope @ K_rope^T) * scale`` and
    ``Out = softmax(S) @ KV_latent`` directly in the compressed latent space
    without materializing full per-head K/V caches.
    """
    tl.static_assert((D_C == 32) or (D_C == 64) or (D_C == 128) or (D_C == 256))
    tl.static_assert((D_R == 32) or (D_R == 64))
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.assume(H > 0)
    tl.assume(N_Q > 0)
    tl.assume(N_KV > 0)
    tl.assume(stride_qnd == 1)
    tl.assume(stride_qrd == 1)
    tl.assume(stride_kvd == 1)
    tl.assume(stride_krd == 1)
    tl.assume(stride_od == 1)

    block_m = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    row_start = block_m * BM
    rows = tl.max_contiguous(tl.multiple_of(row_start + tl.arange(0, BM), BM), BM)
    cols = tl.arange(0, BN)
    dc = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_C), D_C), D_C)
    dr = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_R), D_R), D_R)
    row_mask = rows < N_Q

    qn_base = tl.cast(b_idx, tl.int64) * stride_qnb + tl.cast(h_idx, tl.int64) * stride_qnh
    qr_base = tl.cast(b_idx, tl.int64) * stride_qrb + tl.cast(h_idx, tl.int64) * stride_qrh
    kv_base = tl.cast(b_idx, tl.int64) * stride_kvb
    kr_base = tl.cast(b_idx, tl.int64) * stride_krb
    o_base = tl.cast(b_idx, tl.int64) * stride_ob + tl.cast(h_idx, tl.int64) * stride_oh
    qk_scale = tl.cast(QK_SCALE, tl.float32)

    q_nope = tl.load(
        Q_nope + qn_base + rows[:, None] * stride_qnn + dc[None, :] * stride_qnd,
        mask=row_mask[:, None],
        other=0.0,
    )
    q_rope = tl.load(
        Q_rope + qr_base + rows[:, None] * stride_qrn + dr[None, :] * stride_qrd,
        mask=row_mask[:, None],
        other=0.0,
    )

    m = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D_C), tl.float32)

    causal_offset = N_KV - N_Q
    if CAUSAL:
        stop = tl.minimum(N_KV, row_start + BM + causal_offset)
        full_blocks = tl.maximum(0, (row_start + causal_offset) // BN)
        total_blocks = tl.cdiv(tl.maximum(0, stop), BN)
    else:
        full_blocks = N_KV // BN
        total_blocks = tl.cdiv(N_KV, BN)

    for j in range(0, full_blocks):
        keys = j * BN + cols
        c_kv = tl.load(KV_latent + kv_base + keys[:, None] * stride_kvn + dc[None, :] * stride_kvd)
        k_r = tl.load(K_rope + kr_base + keys[:, None] * stride_krn + dr[None, :] * stride_krd)
        scores = tl.dot(q_nope, tl.trans(c_kv))
        scores = tl.dot(q_rope, tl.trans(k_r), scores)
        scores = scores * qk_scale
        new_m = tl.maximum(m, tl.max(scores, axis=1))
        p = tl.math.exp2(scores - new_m[:, None])
        alpha = tl.math.exp2(m - new_m)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q_nope.dtype), c_kv, acc)
        denom = denom * alpha + tl.sum(p, axis=1)
        m = new_m

    for j in range(full_blocks, total_blocks):
        keys = j * BN + cols
        key_valid = keys < N_KV
        c_kv = tl.load(
            KV_latent + kv_base + keys[:, None] * stride_kvn + dc[None, :] * stride_kvd,
            mask=key_valid[:, None],
            other=0.0,
        )
        k_r = tl.load(
            K_rope + kr_base + keys[:, None] * stride_krn + dr[None, :] * stride_krd,
            mask=key_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q_nope, tl.trans(c_kv))
        scores = tl.dot(q_rope, tl.trans(k_r), scores)
        scores = scores * qk_scale
        valid = key_valid[None, :]
        if CAUSAL:
            valid = valid & (keys[None, :] <= (rows[:, None] + causal_offset))
        scores = tl.where(valid, scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, axis=1))
        ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
        p = tl.math.exp2(scores - ref_m[:, None])
        alpha = tl.math.exp2(m - ref_m)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q_nope.dtype), c_kv, acc)
        denom = denom * alpha + tl.sum(p, axis=1)
        m = new_m

    one = tl.cast(1.0, tl.float32)
    safe_denom = tl.where(denom > 0.0, denom, one)
    if USE_APPROX_FDIV:
        inv_denom = tl.where(denom > 0.0, tl.fdiv(one, safe_denom, approx=True), 0.0)
    else:
        inv_denom = tl.where(denom > 0.0, one / safe_denom, 0.0)
    result = acc * inv_denom[:, None]
    tl.store(
        Out + o_base + rows[:, None] * stride_on + dc[None, :] * stride_od,
        result,
        mask=row_mask[:, None],
    )


def _alloc_mla_out(b, h, n_q, d_c, device, dtype, out_layout):
    if out_layout == "bnhd":
        return torch.empty((b, n_q, h, d_c), device=device, dtype=dtype).transpose(1, 2)
    return torch.empty((b, h, n_q, d_c), device=device, dtype=dtype)


def mla_attention(
    q_nope,
    q_rope,
    kv_latent,
    k_rope,
    causal=False,
    scale=None,
    config=None,
    *,
    out=None,
    use_approx_fdiv=None,
):
    cfg = config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2}
    b, h, n_q, d_c = q_nope.shape
    d_r = q_rope.shape[-1]
    n_kv = kv_latent.shape[1]
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    if out is None:
        out = torch.empty(q_nope.shape, device=q_nope.device, dtype=q_nope.dtype)
    compiled = _mla_attention[(triton.cdiv(n_q, cfg["bm"]), b * h)](
        q_nope,
        q_rope,
        kv_latent,
        k_rope,
        out,
        h,
        n_q,
        n_kv,
        *q_nope.stride(),
        *q_rope.stride(),
        *kv_latent.stride(),
        *k_rope.stride(),
        *out.stride(),
        qk_scale,
        d_c,
        d_r,
        causal,
        cfg["bm"],
        cfg["bn"],
        approx_fdiv,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
    )
    capture(compiled, "mla-attention")
    return out


def prepare_mla_attention(
    q_nope,
    q_rope,
    kv_latent,
    k_rope,
    causal=False,
    scale=None,
    config=None,
    *,
    out_layout="bhnd",
    use_approx_fdiv=None,
):
    """Pre-bind CUDA MLA inputs (contiguous or strided with stride(-1)==1) and kernel."""
    if out_layout not in {"bhnd", "bnhd"}:
        raise ValueError(f"Unsupported out_layout: {out_layout!r}")
    cfg = dict(config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2})
    b, h, n_q, d_c = q_nope.shape
    d_r = q_rope.shape[-1]
    n_kv = kv_latent.shape[1]
    guard = BoundTensorGuard((q_nope, q_rope, kv_latent, k_rope))
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    device, dtype = q_nope.device, q_nope.dtype
    dummy_out = _alloc_mla_out(b, h, n_q, d_c, device, dtype, out_layout)
    launch = bind_compiled_kernel(
        _mla_attention,
        (triton.cdiv(n_q, cfg["bm"]), b * h),
        (
            q_nope,
            q_rope,
            kv_latent,
            k_rope,
            dummy_out,
            h,
            n_q,
            n_kv,
            *q_nope.stride(),
            *q_rope.stride(),
            *kv_latent.stride(),
            *k_rope.stride(),
            *dummy_out.stride(),
            qk_scale,
            d_c,
            d_r,
            causal,
            cfg["bm"],
            cfg["bn"],
            approx_fdiv,
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="mla-attention-prepared",
        out_index=4,
        maxnreg=cfg.get("maxnreg"),
    )

    def invoke():
        guard.check()
        return launch(_alloc_mla_out(b, h, n_q, d_c, device, dtype, out_layout))

    invoke.compiled = launch.compiled
    return invoke
