"""Online softmax attention with strided zero-copy I/O, LOG2E exp2, Split-KV FlashDecoding, and long-seq tuning."""

import math

import torch
import triton
import triton.language as tl

from ..contracts import BoundTensorGuard
from .capture import capture
from .launch import bind_compiled_kernel

LOG2E = 1.4426950408889634
MAX_KV_SPLITS = 16
EVICTION_MODES = {"none": 0, "q_first_kv_last": 1, "kv_first": 2}


def _device_sm_count(device):
    if isinstance(device, torch.device) and device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    return 72


def _eviction_code(policy):
    if policy is None:
        return 0
    if policy not in EVICTION_MODES:
        raise ValueError(f"Unsupported eviction_policy: {policy!r}")
    return EVICTION_MODES[policy]


def choose_kv_splits(b, h, n, bm, bn, num_sms, split_kv="auto"):
    """Select Split-KV factor when 2D grid under-utilizes SMs.

    Returns 1 to stay on single-stage ``_attention``, or an integer ``>= 2`` for
    2-stage FlashDecoding (Stage 1 partial softmax + Stage 2 cross-split reduction).
    In ``"auto"`` mode, requires ``total_kv_blocks >= 8`` (e.g. ``n >= 256`` for
    ``BN=32``) so ultra-short sequences avoid 2-stage launch/reduction overhead.
    """
    total_kv_blocks = (n + bn - 1) // bn
    if split_kv is False or split_kv == 1 or total_kv_blocks < 2:
        return 1
    if isinstance(split_kv, int) and not isinstance(split_kv, bool):
        if split_kv < 1:
            raise ValueError("split_kv must be 'auto', False, or a positive integer")
        return max(1, min(split_kv, total_kv_blocks, MAX_KV_SPLITS))
    if split_kv != "auto":
        raise ValueError(f"Unsupported split_kv policy: {split_kv!r}")
    if total_kv_blocks < 8:
        return 1
    base_ctas = b * h * ((n + bm - 1) // bm)
    if base_ctas >= num_sms:
        return 1
    target = (num_sms + base_ctas - 1) // base_ctas
    return max(1, min(target, total_kv_blocks, MAX_KV_SPLITS))


@triton.jit
def _exp2(x, USE_PTX_EXP2: tl.constexpr):
    if USE_PTX_EXP2:
        return tl.inline_asm_elementwise(
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    return tl.math.exp2(x)


@triton.jit
def _load_kv_unmasked(ptr, EVICT_MODE: tl.constexpr):
    if EVICT_MODE == 1:
        return tl.load(ptr, eviction_policy="evict_last")
    if EVICT_MODE == 2:
        return tl.load(ptr, eviction_policy="evict_first")
    return tl.load(ptr)


@triton.jit
def _load_kv_masked(ptr, mask, EVICT_MODE: tl.constexpr):
    if EVICT_MODE == 1:
        return tl.load(ptr, mask=mask, other=0.0, eviction_policy="evict_last")
    if EVICT_MODE == 2:
        return tl.load(ptr, mask=mask, other=0.0, eviction_policy="evict_first")
    return tl.load(ptr, mask=mask, other=0.0)


@triton.jit
def _attention(
    Q,
    K,
    V,
    Out,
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
    USE_PTX_EXP2: tl.constexpr,
    COND_RESCALE_TAU: tl.constexpr,
    PRESCALE_Q: tl.constexpr,
    TRANSPOSE_K_LOAD: tl.constexpr,
    EVICT_MODE: tl.constexpr,
):
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.assume(H > 0)
    tl.assume(N > 0)
    tl.assume(stride_qb > 0)
    tl.assume(stride_qh > 0)
    tl.assume(stride_qn > 0)
    tl.assume(stride_qd == 1)
    tl.assume(stride_kb > 0)
    tl.assume(stride_kh > 0)
    tl.assume(stride_kn > 0)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vb > 0)
    tl.assume(stride_vh > 0)
    tl.assume(stride_vn > 0)
    tl.assume(stride_vd == 1)
    tl.assume(stride_ob > 0)
    tl.assume(stride_oh > 0)
    tl.assume(stride_on > 0)
    tl.assume(stride_od == 1)

    block_m = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    row_start = block_m * BM
    rows = tl.max_contiguous(tl.multiple_of(row_start + tl.arange(0, BM), BM), BM)
    cols = tl.arange(0, BN)
    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)

    q_base = tl.cast(b_idx, tl.int64) * stride_qb + tl.cast(h_idx, tl.int64) * stride_qh
    k_base = tl.cast(b_idx, tl.int64) * stride_kb + tl.cast(h_idx, tl.int64) * stride_kh
    v_base = tl.cast(b_idx, tl.int64) * stride_vb + tl.cast(h_idx, tl.int64) * stride_vh
    o_base = tl.cast(b_idx, tl.int64) * stride_ob + tl.cast(h_idx, tl.int64) * stride_oh
    qk_scale = tl.cast(QK_SCALE, tl.float32)

    q_ptrs = Q + q_base + rows[:, None] * stride_qn + ds[None, :] * stride_qd
    if EVICT_MODE == 1:
        q = tl.load(q_ptrs, mask=rows[:, None] < N, other=0.0, eviction_policy="evict_first")
    else:
        q = tl.load(q_ptrs, mask=rows[:, None] < N, other=0.0)
    if PRESCALE_Q:
        q = (q.to(tl.float32) * qk_scale).to(q.dtype)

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

    # Unmasked full blocks: every key is valid (< N and <= all rows if causal),
    # so new_m is guaranteed finite and no ref_m guard is needed.
    for j in range(0, full_blocks):
        keys = j * BN + cols
        if TRANSPOSE_K_LOAD:
            k_row = _load_kv_unmasked(
                K + k_base + keys[:, None] * stride_kn + ds[None, :] * stride_kd,
                EVICT_MODE,
            )
            scores = tl.dot(q, tl.trans(k_row))
        else:
            k = _load_kv_unmasked(
                K + k_base + keys[None, :] * stride_kn + ds[:, None] * stride_kd,
                EVICT_MODE,
            )
            scores = tl.dot(q, k)
        if not PRESCALE_Q:
            scores = scores * qk_scale
        v = _load_kv_unmasked(
            V + v_base + keys[:, None] * stride_vn + ds[None, :] * stride_vd,
            EVICT_MODE,
        )
        new_m = tl.maximum(m, tl.max(scores, axis=1))
        if COND_RESCALE_TAU > 0.0:
            if tl.max(new_m - m, axis=0) > COND_RESCALE_TAU:
                p = _exp2(scores - new_m[:, None], USE_PTX_EXP2)
                alpha = _exp2(m - new_m, USE_PTX_EXP2)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(q.dtype), v, acc)
                denom = denom * alpha + tl.sum(p, axis=1)
                m = new_m
            else:
                p = _exp2(scores - m[:, None], USE_PTX_EXP2)
                acc = tl.dot(p.to(q.dtype), v, acc)
                denom = denom + tl.sum(p, axis=1)
        else:
            p = _exp2(scores - new_m[:, None], USE_PTX_EXP2)
            alpha = _exp2(m - new_m, USE_PTX_EXP2)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q.dtype), v, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

    # Diagonal (causal) and/or sequence-tail blocks requiring key/causal masking.
    for j in range(full_blocks, total_blocks):
        keys = j * BN + cols
        key_valid = keys < N
        if TRANSPOSE_K_LOAD:
            k_row = _load_kv_masked(
                K + k_base + keys[:, None] * stride_kn + ds[None, :] * stride_kd,
                key_valid[:, None],
                EVICT_MODE,
            )
            scores = tl.dot(q, tl.trans(k_row))
        else:
            k = _load_kv_masked(
                K + k_base + keys[None, :] * stride_kn + ds[:, None] * stride_kd,
                key_valid[None, :],
                EVICT_MODE,
            )
            scores = tl.dot(q, k)
        if not PRESCALE_Q:
            scores = scores * qk_scale
        v = _load_kv_masked(
            V + v_base + keys[:, None] * stride_vn + ds[None, :] * stride_vd,
            key_valid[:, None],
            EVICT_MODE,
        )
        valid = key_valid[None, :]
        if CAUSAL:
            valid = valid & (keys[None, :] <= rows[:, None])
        scores = tl.where(valid, scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, axis=1))
        ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
        p = _exp2(scores - ref_m[:, None], USE_PTX_EXP2)
        alpha = _exp2(m - ref_m, USE_PTX_EXP2)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(q.dtype), v, acc)
        denom = denom * alpha + tl.sum(p, axis=1)
        m = new_m

    inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    result = acc * inv_denom[:, None]
    tl.store(
        Out + o_base + rows[:, None] * stride_on + ds[None, :] * stride_od,
        result,
        mask=rows[:, None] < N,
    )


@triton.jit
def _attention_splitkv_stage1(
    Q,
    K,
    V,
    O_part,
    Lse_part,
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
    QK_SCALE,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    USE_PTX_EXP2: tl.constexpr,
):
    """Stage 1 of Split-KV FlashDecoding with strided Q/K/V support."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.static_assert(NUM_SPLITS >= 2)
    tl.assume(H > 0)
    tl.assume(N > 0)
    tl.assume(stride_qb > 0)
    tl.assume(stride_qh > 0)
    tl.assume(stride_qn > 0)
    tl.assume(stride_qd == 1)
    tl.assume(stride_kb > 0)
    tl.assume(stride_kh > 0)
    tl.assume(stride_kn > 0)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vb > 0)
    tl.assume(stride_vh > 0)
    tl.assume(stride_vn > 0)
    tl.assume(stride_vd == 1)

    block_m = tl.program_id(0)
    bh = tl.program_id(1)
    split_id = tl.program_id(2)
    b_idx = bh // H
    h_idx = bh % H

    row_start = block_m * BM
    rows = tl.max_contiguous(tl.multiple_of(row_start + tl.arange(0, BM), BM), BM)
    cols = tl.arange(0, BN)
    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    row_mask = rows < N

    total_kv_blocks = tl.cdiv(N, BN)
    blocks_per_split = tl.cdiv(total_kv_blocks, NUM_SPLITS)
    split_start = split_id * blocks_per_split
    split_end = tl.minimum(total_kv_blocks, split_start + blocks_per_split)

    if CAUSAL:
        stop = tl.minimum(N, row_start + BM)
        causal_blocks = tl.cdiv(stop, BN)
        full_limit = row_start // BN
        eff_end = tl.minimum(split_end, causal_blocks)
    else:
        full_limit = N // BN
        eff_end = split_end

    o_part_offset = (tl.cast(bh, tl.int64) * NUM_SPLITS + split_id) * N * D
    lse_offset = (tl.cast(bh, tl.int64) * NUM_SPLITS + split_id) * N

    if split_start >= eff_end:
        tl.store(
            Lse_part + lse_offset + rows,
            tl.full((BM,), -float("inf"), tl.float32),
            mask=row_mask,
        )
        tl.store(
            O_part + o_part_offset + rows[:, None] * D + ds[None, :],
            tl.zeros((BM, D), tl.float32),
            mask=row_mask[:, None],
        )
    else:
        q_base = tl.cast(b_idx, tl.int64) * stride_qb + tl.cast(h_idx, tl.int64) * stride_qh
        k_base = tl.cast(b_idx, tl.int64) * stride_kb + tl.cast(h_idx, tl.int64) * stride_kh
        v_base = tl.cast(b_idx, tl.int64) * stride_vb + tl.cast(h_idx, tl.int64) * stride_vh
        qk_scale = tl.cast(QK_SCALE, tl.float32)

        q = tl.load(
            Q + q_base + rows[:, None] * stride_qn + ds[None, :] * stride_qd,
            mask=row_mask[:, None],
            other=0.0,
        )
        m = tl.full((BM,), -float("inf"), tl.float32)
        denom = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, D), tl.float32)

        full_end = tl.minimum(eff_end, full_limit)
        for j in range(split_start, full_end):
            keys = j * BN + cols
            k = tl.load(K + k_base + keys[None, :] * stride_kn + ds[:, None] * stride_kd)
            v = tl.load(V + v_base + keys[:, None] * stride_vn + ds[None, :] * stride_vd)
            scores = tl.dot(q, k) * qk_scale
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            p = _exp2(scores - new_m[:, None], USE_PTX_EXP2)
            alpha = _exp2(m - new_m, USE_PTX_EXP2)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q.dtype), v, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

        masked_start = tl.maximum(split_start, full_limit)
        for j in range(masked_start, eff_end):
            keys = j * BN + cols
            key_valid = keys < N
            k = tl.load(
                K + k_base + keys[None, :] * stride_kn + ds[:, None] * stride_kd,
                mask=key_valid[None, :],
                other=0.0,
            )
            v = tl.load(
                V + v_base + keys[:, None] * stride_vn + ds[None, :] * stride_vd,
                mask=key_valid[:, None],
                other=0.0,
            )
            scores = tl.dot(q, k) * qk_scale
            valid = key_valid[None, :]
            if CAUSAL:
                valid = valid & (keys[None, :] <= rows[:, None])
            scores = tl.where(valid, scores, -float("inf"))
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = _exp2(scores - ref_m[:, None], USE_PTX_EXP2)
            alpha = _exp2(m - ref_m, USE_PTX_EXP2)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q.dtype), v, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

        has_valid = denom > 0.0
        inv_denom = tl.where(has_valid, 1.0 / denom, 0.0)
        o_norm = acc * inv_denom[:, None]
        lse = tl.where(has_valid, m + tl.math.log2(tl.where(has_valid, denom, 1.0)), -float("inf"))

        tl.store(Lse_part + lse_offset + rows, lse, mask=row_mask)
        tl.store(
            O_part + o_part_offset + rows[:, None] * D + ds[None, :],
            o_norm,
            mask=row_mask[:, None],
        )


@triton.jit
def _attention_splitkv_reduce(
    O_part,
    Lse_part,
    Out,
    H,
    N,
    stride_ob,
    stride_oh,
    stride_on,
    stride_od,
    D: tl.constexpr,
    BM_R: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Stage 2 of Split-KV FlashDecoding: numerically stable log2 online merge into strided Out."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert(BM_R >= 16)
    tl.static_assert(NUM_SPLITS >= 2)
    tl.assume(H > 0)
    tl.assume(N > 0)
    tl.assume(stride_ob > 0)
    tl.assume(stride_oh > 0)
    tl.assume(stride_on > 0)
    tl.assume(stride_od == 1)

    block_m = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    rows = tl.max_contiguous(tl.multiple_of(block_m * BM_R + tl.arange(0, BM_R), BM_R), BM_R)
    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    row_mask = rows < N

    m_g = tl.full((BM_R,), -float("inf"), tl.float32)
    denom_g = tl.zeros((BM_R,), tl.float32)
    acc_g = tl.zeros((BM_R, D), tl.float32)

    bh_base = tl.cast(bh, tl.int64) * NUM_SPLITS
    for s in tl.static_range(NUM_SPLITS):
        lse_off = (bh_base + s) * N
        o_off = lse_off * D
        lse_s = tl.load(Lse_part + lse_off + rows, mask=row_mask, other=-float("inf"))
        o_s = tl.load(
            O_part + o_off + rows[:, None] * D + ds[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        new_m = tl.maximum(m_g, lse_s)
        ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
        alpha = tl.math.exp2(m_g - ref_m)
        w = tl.math.exp2(lse_s - ref_m)
        acc_g = acc_g * alpha[:, None] + o_s * w[:, None]
        denom_g = denom_g * alpha + w
        m_g = new_m

    inv_d = tl.where(denom_g > 0.0, 1.0 / denom_g, 0.0)
    result = acc_g * inv_d[:, None]
    o_base = tl.cast(b_idx, tl.int64) * stride_ob + tl.cast(h_idx, tl.int64) * stride_oh
    tl.store(
        Out + o_base + rows[:, None] * stride_on + ds[None, :] * stride_od,
        result,
        mask=row_mask[:, None],
    )


def attention(
    q,
    k,
    v,
    causal=False,
    config=None,
    *,
    use_ptx_exp2=False,
    split_kv="auto",
    rescale_tau=0.0,
    out=None,
    prescale_q=False,
    transpose_k_load=False,
    eviction_policy=None,
):
    cfg = config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2}
    b, h, n, d = q.shape
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    tau = float(rescale_tau or 0.0)
    evict_mode = _eviction_code(
        eviction_policy if eviction_policy is not None else cfg.get("eviction_policy", "none")
    )
    maxnreg = cfg.get("maxnreg")
    force_single = tau > 0.0 or prescale_q or transpose_k_load or evict_mode != 0
    num_splits = (
        1
        if force_single
        else choose_kv_splits(b, h, n, cfg["bm"], cfg["bn"], _device_sm_count(q.device), split_kv)
    )
    if out is None:
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    if num_splits > 1:
        o_part = torch.empty((b * h, num_splits, n, d), device=q.device, dtype=torch.float32)
        lse_part = torch.empty((b * h, num_splits, n), device=q.device, dtype=torch.float32)
        compiled_s1 = _attention_splitkv_stage1[
            (triton.cdiv(n, cfg["bm"]), b * h, num_splits)
        ](
            q,
            k,
            v,
            o_part,
            lse_part,
            h,
            n,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            qk_scale,
            d,
            causal,
            cfg["bm"],
            cfg["bn"],
            num_splits,
            use_ptx_exp2,
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
        )
        capture(compiled_s1, "attention-splitkv-s1")
        bm_r = 16
        compiled_s2 = _attention_splitkv_reduce[(triton.cdiv(n, bm_r), b * h)](
            o_part,
            lse_part,
            out,
            h,
            n,
            *out.stride(),
            d,
            bm_r,
            num_splits,
            num_warps=4,
            num_stages=2,
        )
        capture(compiled_s2, "attention-splitkv-s2")
        return out

    launch_kwargs = dict(num_warps=cfg["warps"], num_stages=cfg["stages"])
    if maxnreg is not None:
        launch_kwargs["maxnreg"] = int(maxnreg)
    compiled = _attention[(triton.cdiv(n, cfg["bm"]), b * h)](
        q,
        k,
        v,
        out,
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
        use_ptx_exp2,
        tau,
        prescale_q,
        transpose_k_load,
        evict_mode,
        **launch_kwargs,
    )
    capture(compiled, "attention")
    return out


def _alloc_out(b, h, n, d, device, dtype, out_layout):
    if out_layout == "bnhd":
        return torch.empty((b, n, h, d), device=device, dtype=dtype).transpose(1, 2)
    return torch.empty((b, h, n, d), device=device, dtype=dtype)


def bind_attention_fixed_out(
    q,
    k,
    v,
    out,
    causal=False,
    config=None,
    *,
    use_ptx_exp2=False,
    split_kv="auto",
    rescale_tau=0.0,
    prescale_q=False,
    transpose_k_load=False,
    eviction_policy=None,
):
    """Pre-bind strided attention writing directly into a fixed pre-allocated output tensor."""
    cfg = dict(config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2})
    b, h, n, d = q.shape
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    tau = float(rescale_tau or 0.0)
    evict_mode = _eviction_code(
        eviction_policy if eviction_policy is not None else cfg.get("eviction_policy", "none")
    )
    maxnreg = cfg.get("maxnreg")
    force_single = tau > 0.0 or prescale_q or transpose_k_load or evict_mode != 0
    num_splits = (
        1
        if force_single
        else choose_kv_splits(b, h, n, cfg["bm"], cfg["bn"], _device_sm_count(q.device), split_kv)
    )
    if num_splits > 1:
        o_part = torch.empty((b * h, num_splits, n, d), device=q.device, dtype=torch.float32)
        lse_part = torch.empty((b * h, num_splits, n), device=q.device, dtype=torch.float32)
        launch_s1 = bind_compiled_kernel(
            _attention_splitkv_stage1,
            (triton.cdiv(n, cfg["bm"]), b * h, num_splits),
            (
                q,
                k,
                v,
                o_part,
                lse_part,
                h,
                n,
                *q.stride(),
                *k.stride(),
                *v.stride(),
                qk_scale,
                d,
                causal,
                cfg["bm"],
                cfg["bn"],
                num_splits,
                use_ptx_exp2,
            ),
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
            label="attention-splitkv-s1-fixed",
            out_index=None,
        )
        bm_r = 16
        launch_s2 = bind_compiled_kernel(
            _attention_splitkv_reduce,
            (triton.cdiv(n, bm_r), b * h),
            (o_part, lse_part, out, h, n, *out.stride(), d, bm_r, num_splits),
            num_warps=4,
            num_stages=2,
            label="attention-splitkv-s2-fixed",
            out_index=None,
        )

        def run_splitkv():
            launch_s1()
            launch_s2()

        run_splitkv.compiled = launch_s1.compiled
        run_splitkv.compiled_reduce = launch_s2.compiled
        run_splitkv.num_splits = num_splits
        run_splitkv.kernel_count = 2
        return run_splitkv

    launch = bind_compiled_kernel(
        _attention,
        (triton.cdiv(n, cfg["bm"]), b * h),
        (
            q,
            k,
            v,
            out,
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
            use_ptx_exp2,
            tau,
            prescale_q,
            transpose_k_load,
            evict_mode,
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="attention-fixed",
        out_index=None,
        maxnreg=maxnreg,
    )
    launch.num_splits = 1
    launch.kernel_count = 1
    return launch


def prepare_attention(
    q,
    k,
    v,
    causal=False,
    config=None,
    *,
    use_ptx_exp2=False,
    split_kv="auto",
    rescale_tau=0.0,
    out_layout="bhnd",
    prescale_q=False,
    transpose_k_load=False,
    eviction_policy=None,
):
    """Pre-bind CUDA attention inputs (contiguous or strided with stride(-1)==1) and kernel(s)."""
    if out_layout not in {"bhnd", "bnhd"}:
        raise ValueError(f"Unsupported out_layout: {out_layout!r}")
    cfg = dict(config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2})
    b, h, n, d = q.shape
    guard = BoundTensorGuard((q, k, v))
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    tau = float(rescale_tau or 0.0)
    evict_mode = _eviction_code(
        eviction_policy if eviction_policy is not None else cfg.get("eviction_policy", "none")
    )
    maxnreg = cfg.get("maxnreg")
    force_single = tau > 0.0 or prescale_q or transpose_k_load or evict_mode != 0
    num_splits = (
        1
        if force_single
        else choose_kv_splits(b, h, n, cfg["bm"], cfg["bn"], _device_sm_count(q.device), split_kv)
    )
    device = q.device
    dtype = q.dtype
    dummy_out = _alloc_out(b, h, n, d, device, dtype, out_layout)

    if num_splits > 1:
        o_part = torch.empty((b * h, num_splits, n, d), device=device, dtype=torch.float32)
        lse_part = torch.empty((b * h, num_splits, n), device=device, dtype=torch.float32)
        launch_s1 = bind_compiled_kernel(
            _attention_splitkv_stage1,
            (triton.cdiv(n, cfg["bm"]), b * h, num_splits),
            (
                q,
                k,
                v,
                o_part,
                lse_part,
                h,
                n,
                *q.stride(),
                *k.stride(),
                *v.stride(),
                qk_scale,
                d,
                causal,
                cfg["bm"],
                cfg["bn"],
                num_splits,
                use_ptx_exp2,
            ),
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
            label="attention-splitkv-s1-prepared",
            out_index=None,
        )
        bm_r = 16
        launch_s2 = bind_compiled_kernel(
            _attention_splitkv_reduce,
            (triton.cdiv(n, bm_r), b * h),
            (o_part, lse_part, dummy_out, h, n, *dummy_out.stride(), d, bm_r, num_splits),
            num_warps=4,
            num_stages=2,
            label="attention-splitkv-s2-prepared",
            out_index=2,
        )

        def invoke_splitkv():
            guard.check()
            launch_s1()
            return launch_s2(_alloc_out(b, h, n, d, device, dtype, out_layout))

        invoke_splitkv.compiled = launch_s1.compiled
        invoke_splitkv.compiled_reduce = launch_s2.compiled
        invoke_splitkv.num_splits = num_splits
        return invoke_splitkv

    grid = (triton.cdiv(n, cfg["bm"]), b * h)
    launch = bind_compiled_kernel(
        _attention,
        grid,
        (
            q,
            k,
            v,
            dummy_out,
            h,
            n,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *dummy_out.stride(),
            qk_scale,
            d,
            causal,
            cfg["bm"],
            cfg["bn"],
            use_ptx_exp2,
            tau,
            prescale_q,
            transpose_k_load,
            evict_mode,
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="attention-prepared",
        out_index=3,
        maxnreg=maxnreg,
    )

    def invoke():
        guard.check()
        return launch(_alloc_out(b, h, n, d, device, dtype, out_layout))

    invoke.compiled = launch.compiled
    invoke.num_splits = 1
    return invoke
