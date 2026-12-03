"""Grouped-Query Attention (GQA, H_q % H_kv == 0) Triton forward kernel with Strided view & prepare_* support."""

import math

import torch
import triton
import triton.language as tl

from ..contracts import BoundTensorGuard
from .capture import capture
from .launch import bind_compiled_kernel, has_approx_fdiv

LOG2E = 1.4426950408889634


@triton.jit
def _gqa_attention(
    Q,
    K,
    V,
    Out,
    H_Q,
    N_Q,
    N_KV,
    stride_qb,
    stride_qh,
    stride_qn,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_on,
    stride_od,
    QK_SCALE,
    GROUP_SIZE: tl.constexpr,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    USE_APPROX_FDIV: tl.constexpr,
):
    """Strided GQA online softmax attention supporting prefill (N_Q==N_KV) and decode (N_Q<=N_KV)."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert(GROUP_SIZE >= 1)
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.assume(H_Q > 0)
    tl.assume(N_Q > 0)
    tl.assume(N_KV > 0)
    tl.assume(stride_qd == 1)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vd == 1)
    tl.assume(stride_od == 1)

    block_m = tl.program_id(0)
    bh_q = tl.program_id(1)
    b_idx = bh_q // H_Q
    hq_idx = bh_q % H_Q
    hkv_idx = hq_idx // GROUP_SIZE

    row_start = block_m * BM
    rows = tl.max_contiguous(tl.multiple_of(row_start + tl.arange(0, BM), BM), BM)
    cols = tl.arange(0, BN)
    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    row_mask = rows < N_Q

    q_base = tl.cast(b_idx, tl.int64) * stride_qb + tl.cast(hq_idx, tl.int64) * stride_qh
    k_base = tl.cast(b_idx, tl.int64) * stride_kb + tl.cast(hkv_idx, tl.int64) * stride_kh
    v_base = tl.cast(b_idx, tl.int64) * stride_vb + tl.cast(hkv_idx, tl.int64) * stride_vh
    o_base = tl.cast(b_idx, tl.int64) * stride_ob + tl.cast(hq_idx, tl.int64) * stride_oh
    qk_scale = tl.cast(QK_SCALE, tl.float32)

    q = tl.load(
        Q + q_base + rows[:, None] * stride_qn + ds[None, :] * stride_qd,
        mask=row_mask[:, None],
        other=0.0,
    )
    m = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)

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
        k_row = tl.load(K + k_base + keys[:, None] * stride_kn + ds[None, :] * stride_kd)
        v = tl.load(V + v_base + keys[:, None] * stride_vn + ds[None, :] * stride_vd)
        scores = tl.dot(q, tl.trans(k_row)) * qk_scale
        new_m = tl.maximum(m, tl.max(scores, axis=1))
        p = tl.math.exp2(scores - new_m[:, None])
        alpha = tl.math.exp2(m - new_m)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q.dtype), v, acc)
        denom = denom * alpha + tl.sum(p, axis=1)
        m = new_m

    for j in range(full_blocks, total_blocks):
        keys = j * BN + cols
        key_valid = keys < N_KV
        k_row = tl.load(
            K + k_base + keys[:, None] * stride_kn + ds[None, :] * stride_kd,
            mask=key_valid[:, None],
            other=0.0,
        )
        v = tl.load(
            V + v_base + keys[:, None] * stride_vn + ds[None, :] * stride_vd,
            mask=key_valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k_row)) * qk_scale
        valid = key_valid[None, :]
        if CAUSAL:
            valid = valid & (keys[None, :] <= (rows[:, None] + causal_offset))
        scores = tl.where(valid, scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, axis=1))
        ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
        p = tl.math.exp2(scores - ref_m[:, None])
        alpha = tl.math.exp2(m - ref_m)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q.dtype), v, acc)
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
        Out + o_base + rows[:, None] * stride_on + ds[None, :] * stride_od,
        result,
        mask=row_mask[:, None],
    )


def _alloc_gqa_out(b, h_q, n_q, d, device, dtype, out_layout):
    if out_layout == "bnhd":
        return torch.empty((b, n_q, h_q, d), device=device, dtype=dtype).transpose(1, 2)
    return torch.empty((b, h_q, n_q, d), device=device, dtype=dtype)


def gqa_attention(q, k, v, causal=False, config=None, *, out=None, use_approx_fdiv=None):
    cfg = config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2}
    b, h_q, n_q, d = q.shape
    h_kv, n_kv = k.shape[1], k.shape[2]
    group_size = h_q // h_kv
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    if out is None:
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    compiled = _gqa_attention[(triton.cdiv(n_q, cfg["bm"]), b * h_q)](
        q,
        k,
        v,
        out,
        h_q,
        n_q,
        n_kv,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *out.stride(),
        qk_scale,
        group_size,
        d,
        causal,
        cfg["bm"],
        cfg["bn"],
        approx_fdiv,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
    )
    capture(compiled, "gqa-attention")
    return out


def prepare_gqa_attention(
    q, k, v, causal=False, config=None, *, out_layout="bhnd", use_approx_fdiv=None
):
    """Pre-bind CUDA GQA inputs (contiguous or strided with stride(-1)==1) and kernel."""
    if out_layout not in {"bhnd", "bnhd"}:
        raise ValueError(f"Unsupported out_layout: {out_layout!r}")
    cfg = dict(config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2})
    b, h_q, n_q, d = q.shape
    h_kv, n_kv = k.shape[1], k.shape[2]
    group_size = h_q // h_kv
    guard = BoundTensorGuard((q, k, v))
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    device, dtype = q.device, q.dtype
    dummy_out = _alloc_gqa_out(b, h_q, n_q, d, device, dtype, out_layout)
    launch = bind_compiled_kernel(
        _gqa_attention,
        (triton.cdiv(n_q, cfg["bm"]), b * h_q),
        (
            q,
            k,
            v,
            dummy_out,
            h_q,
            n_q,
            n_kv,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *dummy_out.stride(),
            qk_scale,
            group_size,
            d,
            causal,
            cfg["bm"],
            cfg["bn"],
            approx_fdiv,
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gqa-attention-prepared",
        out_index=3,
        maxnreg=cfg.get("maxnreg"),
    )

    def invoke():
        guard.check()
        return launch(_alloc_gqa_out(b, h_q, n_q, d, device, dtype, out_layout))

    invoke.compiled = launch.compiled
    invoke.group_size = group_size
    return invoke
