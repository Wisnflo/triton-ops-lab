"""FlashAttention-2 Triton backward kernels: large-tile 64x32/64x64, causal split, eviction_policy, zero atomic_add."""

import math

import torch
import triton
import triton.language as tl

from .capture import capture
from .cpp_launcher import fast_launch_cubin
from .launch import triton_version_tuple

LOG2E = 1.4426950408889634


def default_bwd_config(n, d):
    """Select L4/A10-tuned large-tile backward config (0 spills on Triton 3.4 & 3.9, <=99 KB SMEM)."""
    if d <= 64 and n >= 128:
        return {"bm": 64, "bn": 64, "warps": 8, "stages": 2, "eviction_policy": "evict_first"}
    if d == 128 and n >= 128:
        return {"bm": 64, "bn": 32, "warps": 8, "stages": 2, "eviction_policy": "evict_first"}
    return {"bm": 32, "bn": 32, "warps": 4, "stages": 2, "eviction_policy": "none"}


def _bwd_evict_code(policy):
    if policy in (None, "none"):
        return 0
    if policy == "evict_first":
        return 1
    raise ValueError(f"Unsupported backward eviction_policy: {policy!r}")


@triton.jit
def _attention_fwd_lse(
    Q,
    K,
    V,
    Out,
    Lse,
    H,
    N,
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
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Forward FlashAttention saving per-row log2 LSE in FP32 for exact backward recomputation."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.assume(H > 0)
    tl.assume(N > 0)
    tl.assume(stride_qd == 1)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vd == 1)
    tl.assume(stride_od == 1)

    block_m = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    row_start = block_m * BM
    rows = row_start + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    ds = tl.arange(0, D)
    row_mask = rows < N

    q_base = tl.cast(b_idx, tl.int64) * stride_qb + tl.cast(h_idx, tl.int64) * stride_qh
    k_base = tl.cast(b_idx, tl.int64) * stride_kb + tl.cast(h_idx, tl.int64) * stride_kh
    v_base = tl.cast(b_idx, tl.int64) * stride_vb + tl.cast(h_idx, tl.int64) * stride_vh
    o_base = tl.cast(b_idx, tl.int64) * stride_ob + tl.cast(h_idx, tl.int64) * stride_oh
    qk_scale = tl.cast(QK_SCALE, tl.float32)

    q = tl.load(
        Q + q_base + rows[:, None] * stride_qn + ds[None, :] * stride_qd,
        mask=row_mask[:, None],
        other=0.0,
    )
    m = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)

    if CAUSAL:
        stop = tl.minimum(N, row_start + BM)
        full_blocks = row_start // BN
        total_blocks = tl.cdiv(stop, BN)
    else:
        full_blocks = N // BN
        total_blocks = tl.cdiv(N, BN)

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
        key_valid = keys < N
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
            valid = valid & (keys[None, :] <= rows[:, None])
        scores = tl.where(valid, scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, axis=1))
        ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
        p = tl.math.exp2(scores - ref_m[:, None])
        alpha = tl.math.exp2(m - ref_m)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q.dtype), v, acc)
        denom = denom * alpha + tl.sum(p, axis=1)
        m = new_m

    has_valid = denom > 0.0
    one = tl.cast(1.0, tl.float32)
    inv_denom = tl.where(has_valid, one / tl.where(has_valid, denom, one), 0.0)
    result = acc * inv_denom[:, None]
    lse = tl.where(
        has_valid, m + tl.math.log2(tl.where(has_valid, denom, one)), tl.cast(-float("inf"), tl.float32)
    )

    tl.store(
        Out + o_base + rows[:, None] * stride_on + ds[None, :] * stride_od,
        result,
        mask=row_mask[:, None],
    )
    lse_base = tl.cast(bh, tl.int64) * N
    tl.store(Lse + lse_base + rows, lse, mask=row_mask)


@triton.jit
def _attention_bwd_preprocess(
    Out,
    DO,
    Delta,
    H,
    N,
    stride_ob,
    stride_oh,
    stride_on,
    stride_od,
    stride_dob,
    stride_doh,
    stride_don,
    stride_dod,
    D: tl.constexpr,
    BM: tl.constexpr,
):
    """Compute Delta[b, h, i] = sum_d (Out[b, h, i, d] * dO[b, h, i, d]) in FP32."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert(BM >= 16)
    tl.assume(H > 0)
    tl.assume(N > 0)
    tl.assume(stride_od == 1)
    tl.assume(stride_dod == 1)

    block_m = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    rows = block_m * BM + tl.arange(0, BM)
    ds = tl.arange(0, D)
    row_mask = rows < N

    o_base = tl.cast(b_idx, tl.int64) * stride_ob + tl.cast(h_idx, tl.int64) * stride_oh
    do_base = tl.cast(b_idx, tl.int64) * stride_dob + tl.cast(h_idx, tl.int64) * stride_doh

    o = tl.load(
        Out + o_base + rows[:, None] * stride_on + ds[None, :] * stride_od,
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO + do_base + rows[:, None] * stride_don + ds[None, :] * stride_dod,
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + tl.cast(bh, tl.int64) * N + rows, delta, mask=row_mask)


@triton.jit
def _attention_bwd_dkdv(
    Q,
    K,
    V,
    DO,
    Lse,
    Delta,
    DK,
    DV,
    H,
    N,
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
    stride_dob,
    stride_doh,
    stride_don,
    stride_dod,
    stride_dkb,
    stride_dkh,
    stride_dkn,
    stride_dkd,
    stride_dvb,
    stride_dvh,
    stride_dvn,
    stride_dvd,
    SM_SCALE,
    QK_SCALE_LOG2,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    """Race-free large-tile FlashAttention-2 dK/dV kernel (split causal/full loops, epilogue scale)."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.assume(H > 0)
    tl.assume(N > 0)
    tl.assume(stride_qd == 1)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vd == 1)
    tl.assume(stride_dod == 1)
    tl.assume(stride_dkd == 1)
    tl.assume(stride_dvd == 1)

    block_n = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    col_start = block_n * BN
    cols = col_start + tl.arange(0, BN)
    col_mask = cols < N
    ds = tl.arange(0, D)

    q_base = tl.cast(b_idx, tl.int64) * stride_qb + tl.cast(h_idx, tl.int64) * stride_qh
    k_base = tl.cast(b_idx, tl.int64) * stride_kb + tl.cast(h_idx, tl.int64) * stride_kh
    v_base = tl.cast(b_idx, tl.int64) * stride_vb + tl.cast(h_idx, tl.int64) * stride_vh
    do_base = tl.cast(b_idx, tl.int64) * stride_dob + tl.cast(h_idx, tl.int64) * stride_doh
    dk_base = tl.cast(b_idx, tl.int64) * stride_dkb + tl.cast(h_idx, tl.int64) * stride_dkh
    dv_base = tl.cast(b_idx, tl.int64) * stride_dvb + tl.cast(h_idx, tl.int64) * stride_dvh
    bh_n_base = tl.cast(bh, tl.int64) * N

    sm_scale = tl.cast(SM_SCALE, tl.float32)
    qk_scale_log2 = tl.cast(QK_SCALE_LOG2, tl.float32)

    k = tl.load(
        K + k_base + cols[:, None] * stride_kn + ds[None, :] * stride_kd,
        mask=col_mask[:, None],
        other=0.0,
    )
    v = tl.load(
        V + v_base + cols[:, None] * stride_vn + ds[None, :] * stride_vd,
        mask=col_mask[:, None],
        other=0.0,
    )
    k_t = tl.trans(k)
    v_t = tl.trans(v)

    dk = tl.zeros((BN, D), dtype=tl.float32)
    dv = tl.zeros((BN, D), dtype=tl.float32)

    total_m = tl.cdiv(N, BM)
    full_m_end = N // BM
    col_full = (col_start + BN) <= N

    if CAUSAL:
        diag_start = col_start // BM
        diag_end = tl.minimum(total_m, tl.cdiv(col_start + BN, BM))
    else:
        diag_start = 0
        diag_end = 0

    # 1. Diagonal blocks (causal only, requires cols <= rows mask).
    for m_idx in range(diag_start, diag_end):
        rows = m_idx * BM + tl.arange(0, BM)
        row_mask = rows < N
        if EVICT_FIRST:
            q = tl.load(
                Q + q_base + rows[:, None] * stride_qn + ds[None, :] * stride_qd,
                mask=row_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            do = tl.load(
                DO + do_base + rows[:, None] * stride_don + ds[None, :] * stride_dod,
                mask=row_mask[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
        else:
            q = tl.load(
                Q + q_base + rows[:, None] * stride_qn + ds[None, :] * stride_qd,
                mask=row_mask[:, None],
                other=0.0,
            )
            do = tl.load(
                DO + do_base + rows[:, None] * stride_don + ds[None, :] * stride_dod,
                mask=row_mask[:, None],
                other=0.0,
            )
        lse = tl.load(Lse + bh_n_base + rows, mask=row_mask, other=-float("inf"))
        delta = tl.load(Delta + bh_n_base + rows, mask=row_mask, other=0.0)

        scores = tl.dot(q, k_t) * qk_scale_log2
        valid = row_mask[:, None] & col_mask[None, :] & (cols[None, :] <= rows[:, None])
        has_lse = lse != -float("inf")
        safe_lse = tl.where(has_lse, lse, 0.0)
        p = tl.where(valid & has_lse[:, None], tl.math.exp2(scores - safe_lse[:, None]), 0.0)

        dv = tl.dot(tl.trans(p.to(q.dtype)), do, dv)
        dp = tl.dot(do, v_t)
        ds_mat = p * (dp - delta[:, None])
        dk = tl.dot(tl.trans(ds_mat.to(q.dtype)), q, dk)

    # 2. Unmasked interior blocks (no causal check, no boundary masks when col_full).
    if CAUSAL:
        interior_start = diag_end
        interior_end = tl.maximum(interior_start, full_m_end) if col_full else interior_start
    else:
        interior_start = 0
        interior_end = full_m_end if col_full else 0
    for m_idx in range(interior_start, interior_end):
        rows = m_idx * BM + tl.arange(0, BM)
        if EVICT_FIRST:
            q = tl.load(
                Q + q_base + rows[:, None] * stride_qn + ds[None, :] * stride_qd,
                eviction_policy="evict_first",
            )
            do = tl.load(
                DO + do_base + rows[:, None] * stride_don + ds[None, :] * stride_dod,
                eviction_policy="evict_first",
            )
        else:
            q = tl.load(Q + q_base + rows[:, None] * stride_qn + ds[None, :] * stride_qd)
            do = tl.load(DO + do_base + rows[:, None] * stride_don + ds[None, :] * stride_dod)
        lse = tl.load(Lse + bh_n_base + rows)
        delta = tl.load(Delta + bh_n_base + rows)

        scores = tl.dot(q, k_t) * qk_scale_log2
        p = tl.math.exp2(scores - lse[:, None])
        dv = tl.dot(tl.trans(p.to(q.dtype)), do, dv)
        dp = tl.dot(do, v_t)
        ds_mat = p * (dp - delta[:, None])
        dk = tl.dot(tl.trans(ds_mat.to(q.dtype)), q, dk)

    # 3. Tail blocks (partial row/col boundary when N is not a multiple of BM/BN).
    for m_idx in range(interior_end, total_m):
        rows = m_idx * BM + tl.arange(0, BM)
        row_mask = rows < N
        q = tl.load(
            Q + q_base + rows[:, None] * stride_qn + ds[None, :] * stride_qd,
            mask=row_mask[:, None],
            other=0.0,
        )
        do = tl.load(
            DO + do_base + rows[:, None] * stride_don + ds[None, :] * stride_dod,
            mask=row_mask[:, None],
            other=0.0,
        )
        lse = tl.load(Lse + bh_n_base + rows, mask=row_mask, other=-float("inf"))
        delta = tl.load(Delta + bh_n_base + rows, mask=row_mask, other=0.0)

        scores = tl.dot(q, k_t) * qk_scale_log2
        valid = row_mask[:, None] & col_mask[None, :]
        has_lse = lse != -float("inf")
        safe_lse = tl.where(has_lse, lse, 0.0)
        p = tl.where(valid & has_lse[:, None], tl.math.exp2(scores - safe_lse[:, None]), 0.0)
        dv = tl.dot(tl.trans(p.to(q.dtype)), do, dv)
        dp = tl.dot(do, v_t)
        ds_mat = p * (dp - delta[:, None])
        dk = tl.dot(tl.trans(ds_mat.to(q.dtype)), q, dk)

    # Apply sm_scale once in epilogue instead of inside every inner-loop tile.
    dk = dk * sm_scale
    tl.store(
        DK + dk_base + cols[:, None] * stride_dkn + ds[None, :] * stride_dkd,
        dk,
        mask=col_mask[:, None],
    )
    tl.store(
        DV + dv_base + cols[:, None] * stride_dvn + ds[None, :] * stride_dvd,
        dv,
        mask=col_mask[:, None],
    )


@triton.jit
def _attention_bwd_dq(
    Q,
    K,
    V,
    DO,
    Lse,
    Delta,
    DQ,
    H,
    N,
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
    stride_dob,
    stride_doh,
    stride_don,
    stride_dod,
    stride_dqb,
    stride_dqh,
    stride_dqn,
    stride_dqd,
    SM_SCALE,
    QK_SCALE_LOG2,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
):
    """Race-free large-tile FlashAttention-2 dQ kernel (split full/masked loops, epilogue scale)."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.assume(H > 0)
    tl.assume(N > 0)
    tl.assume(stride_qd == 1)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vd == 1)
    tl.assume(stride_dod == 1)
    tl.assume(stride_dqd == 1)

    block_m = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    row_start = block_m * BM
    rows = row_start + tl.arange(0, BM)
    row_mask = rows < N
    ds = tl.arange(0, D)

    q_base = tl.cast(b_idx, tl.int64) * stride_qb + tl.cast(h_idx, tl.int64) * stride_qh
    k_base = tl.cast(b_idx, tl.int64) * stride_kb + tl.cast(h_idx, tl.int64) * stride_kh
    v_base = tl.cast(b_idx, tl.int64) * stride_vb + tl.cast(h_idx, tl.int64) * stride_vh
    do_base = tl.cast(b_idx, tl.int64) * stride_dob + tl.cast(h_idx, tl.int64) * stride_doh
    dq_base = tl.cast(b_idx, tl.int64) * stride_dqb + tl.cast(h_idx, tl.int64) * stride_dqh
    bh_n_base = tl.cast(bh, tl.int64) * N

    sm_scale = tl.cast(SM_SCALE, tl.float32)
    qk_scale_log2 = tl.cast(QK_SCALE_LOG2, tl.float32)

    q = tl.load(
        Q + q_base + rows[:, None] * stride_qn + ds[None, :] * stride_qd,
        mask=row_mask[:, None],
        other=0.0,
    )
    do = tl.load(
        DO + do_base + rows[:, None] * stride_don + ds[None, :] * stride_dod,
        mask=row_mask[:, None],
        other=0.0,
    )
    lse = tl.load(Lse + bh_n_base + rows, mask=row_mask, other=-float("inf"))
    delta = tl.load(Delta + bh_n_base + rows, mask=row_mask, other=0.0)
    has_lse = lse != -float("inf")
    safe_lse = tl.where(has_lse, lse, 0.0)

    dq = tl.zeros((BM, D), dtype=tl.float32)
    row_full = (row_start + BM) <= N
    if CAUSAL:
        stop = tl.minimum(N, row_start + BM)
        raw_full_n = row_start // BN
        total_n = tl.cdiv(stop, BN)
    else:
        raw_full_n = N // BN
        total_n = tl.cdiv(N, BN)
    full_n = tl.where(row_full, raw_full_n, 0)

    # 1. Unmasked interior blocks (all keys strictly valid & causal).
    for n_idx in range(0, full_n):
        cols = n_idx * BN + tl.arange(0, BN)
        if EVICT_FIRST:
            k = tl.load(
                K + k_base + cols[:, None] * stride_kn + ds[None, :] * stride_kd,
                eviction_policy="evict_first",
            )
            v = tl.load(
                V + v_base + cols[:, None] * stride_vn + ds[None, :] * stride_vd,
                eviction_policy="evict_first",
            )
        else:
            k = tl.load(K + k_base + cols[:, None] * stride_kn + ds[None, :] * stride_kd)
            v = tl.load(V + v_base + cols[:, None] * stride_vn + ds[None, :] * stride_vd)
        scores = tl.dot(q, tl.trans(k)) * qk_scale_log2
        p = tl.math.exp2(scores - safe_lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds_mat = p * (dp - delta[:, None])
        dq = tl.dot(ds_mat.to(q.dtype), k, dq)

    # 2. Diagonal / boundary blocks.
    for n_idx in range(full_n, total_n):
        cols = n_idx * BN + tl.arange(0, BN)
        col_mask = cols < N
        k = tl.load(
            K + k_base + cols[:, None] * stride_kn + ds[None, :] * stride_kd,
            mask=col_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            V + v_base + cols[:, None] * stride_vn + ds[None, :] * stride_vd,
            mask=col_mask[:, None],
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(k)) * qk_scale_log2
        valid = row_mask[:, None] & col_mask[None, :]
        if CAUSAL:
            valid = valid & (cols[None, :] <= rows[:, None])
        p = tl.where(valid & has_lse[:, None], tl.math.exp2(scores - safe_lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds_mat = p * (dp - delta[:, None])
        dq = tl.dot(ds_mat.to(q.dtype), k, dq)

    dq = dq * sm_scale
    tl.store(
        DQ + dq_base + rows[:, None] * stride_dqn + ds[None, :] * stride_dqd,
        dq,
        mask=row_mask[:, None],
    )


def attention_fwd_lse(q, k, v, causal=False, config=None):
    """Run FlashAttention forward and return ``(out, lse_log2)``."""
    b, h, n, d = q.shape
    cfg = config or default_bwd_config(n, d)
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    lse = torch.empty((b, h, n), device=q.device, dtype=torch.float32)
    grid = (triton.cdiv(n, cfg["bm"]), b * h)
    args = (
        q,
        k,
        v,
        out,
        lse,
        h,
        n,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *out.stride(),
        qk_scale,
        d,
        causal,
        cfg["bm"],
        cfg["bn"],
    )
    key = ("attn_fwd_lse", q.dtype, k.dtype, v.dtype, d, causal, cfg["bm"], cfg["bn"])
    if not fast_launch_cubin(
        key,
        _attention_fwd_lse,
        grid,
        args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="attention-fwd-lse",
    ):
        compiled = _attention_fwd_lse[grid](*args, num_warps=cfg["warps"], num_stages=cfg["stages"])
        capture(compiled, "attention-fwd-lse")
    return out, lse


def attention_backward(grad_out, q, k, v, out, lse, causal=False, config=None):
    """Compute race-free ``(dQ, dK, dV)`` using 0-spill large-tile FlashAttention-2 + C++ CUBIN v3."""
    b, h, n, d = q.shape
    lse = lse if lse.is_contiguous() else lse.contiguous()
    cfg = config or default_bwd_config(n, d)
    sm_scale = 1.0 / math.sqrt(d)
    qk_scale_log2 = sm_scale * LOG2E
    bm, bn = cfg["bm"], cfg["bn"]
    evict_first = _bwd_evict_code(cfg.get("eviction_policy", "none")) == 1

    delta = torch.empty((b, h, n), device=q.device, dtype=torch.float32)
    grid_pre = (triton.cdiv(n, bm), b * h)
    args_pre = (
        out,
        grad_out,
        delta,
        h,
        n,
        *out.stride(),
        *grad_out.stride(),
        d,
        bm,
    )
    key_pre = ("attn_bwd_pre", out.dtype, grad_out.dtype, d, bm)
    if not fast_launch_cubin(
        key_pre,
        _attention_bwd_preprocess,
        grid_pre,
        args_pre,
        num_warps=4,
        num_stages=2,
        label="attention-bwd-preprocess",
    ):
        compiled_pre = _attention_bwd_preprocess[grid_pre](*args_pre, num_warps=4, num_stages=2)
        capture(compiled_pre, "attention-bwd-preprocess")

    dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
    dv = torch.empty(v.shape, device=v.device, dtype=v.dtype)

    # _attention_bwd_dkdv holds k, v, dk, dv, q, do, p, dp, ds simultaneously; using bm=32
    # with bn=64, warps=8 keeps full 64x64 dk/dv accumulators while guaranteeing 0 register spills
    # on both Triton 3.4.0 (stages=1) and Triton 3.9.0 (stages=2).
    bm_dkdv = 32 if (config is None and bm >= 64 and bn >= 64) else bm
    stages_dkdv = (
        1
        if (
            config is None
            and ((bm >= 64 and bn >= 64) or (d == 128 and bm >= 64))
            and triton_version_tuple() < (3, 7, 0)
        )
        else cfg["stages"]
    )
    grid_dkdv = (triton.cdiv(n, bn), b * h)
    args_dkdv = (
        q,
        k,
        v,
        grad_out,
        lse,
        delta,
        dk,
        dv,
        h,
        n,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *grad_out.stride(),
        *dk.stride(),
        *dv.stride(),
        sm_scale,
        qk_scale_log2,
        d,
        causal,
        bm_dkdv,
        bn,
        evict_first,
    )
    key_dkdv = (
        "attn_bwd_dkdv",
        q.dtype,
        k.dtype,
        v.dtype,
        grad_out.dtype,
        lse.dtype,
        d,
        causal,
        bm_dkdv,
        bn,
        evict_first,
    )
    if not fast_launch_cubin(
        key_dkdv,
        _attention_bwd_dkdv,
        grid_dkdv,
        args_dkdv,
        num_warps=cfg["warps"],
        num_stages=stages_dkdv,
        label="attention-bwd-dkdv",
    ):
        compiled_dkdv = _attention_bwd_dkdv[grid_dkdv](
            *args_dkdv, num_warps=cfg["warps"], num_stages=stages_dkdv
        )
        capture(compiled_dkdv, "attention-bwd-dkdv")

    grid_dq = (triton.cdiv(n, bm), b * h)
    args_dq = (
        q,
        k,
        v,
        grad_out,
        lse,
        delta,
        dq,
        h,
        n,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *grad_out.stride(),
        *dq.stride(),
        sm_scale,
        qk_scale_log2,
        d,
        causal,
        bm,
        bn,
        evict_first,
    )
    key_dq = (
        "attn_bwd_dq",
        q.dtype,
        k.dtype,
        v.dtype,
        grad_out.dtype,
        lse.dtype,
        d,
        causal,
        bm,
        bn,
        evict_first,
    )
    if not fast_launch_cubin(
        key_dq,
        _attention_bwd_dq,
        grid_dq,
        args_dq,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="attention-bwd-dq",
    ):
        compiled_dq = _attention_bwd_dq[grid_dq](
            *args_dq, num_warps=cfg["warps"], num_stages=cfg["stages"]
        )
        capture(compiled_dq, "attention-bwd-dq")

    return dq, dk, dv
