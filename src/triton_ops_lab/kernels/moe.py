"""Fused Mixture-of-Experts (MoE) Triton Kernels (DeepSeek-V3 / Mixtral / Qwen3-MoE).

Provides:
  1. ``moe_topk_gating``: Single-kernel fused Softmax / Sigmoid + Top-K + Renormalization
     (zero atomics, MUFU.EX2, zero f64).
  2. ``moe_align_block_size``: GPU-resident CUDA-Graph-safe expert-bucket token alignment
     with zero CPU-GPU sync.
  3. ``fused_moe_gemm``: Single-launch Grouped Token-Routed MoE GEMM supporting both
     FP16/BF16 and W8A16 FP8 expert weights with optional fused routing-weight epilogue.
  4. ``fused_moe_ffn``: Complete end-to-end Fused MoE SwiGLU FFN layer.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .capture import capture
from .cpp_launcher import fast_launch_cubin, get_scratch_tensor
from .fp8_emul import fp8_e4m3fn_u8_to_dtype
from .launch import needs_fp8_u8_emul
from .swiglu import swiglu_packed


@triton.jit
def _moe_topk_gating_kernel(
    Logits,
    TopkWeights,
    TopkIds,
    M,
    E,
    stride_lm,
    stride_le,
    TOP_K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    USE_SIGMOID: tl.constexpr,
    RENORM: tl.constexpr,
):
    """Fused Softmax/Sigmoid + exact iterative Top-K + renormalization in one kernel."""
    tl.static_assert(BLOCK_E >= 16)
    tl.static_assert(TOP_K >= 1)
    tl.static_assert(TOP_K <= 16)
    tl.assume(M > 0)
    tl.assume(E > 0)

    row = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    mask_e = offs_e < E

    row_ptr = Logits + tl.cast(row, tl.int64) * stride_lm + offs_e * stride_le
    raw_x = tl.load(row_ptr, mask=mask_e, other=-float("inf")).to(tl.float32)
    x = tl.where(mask_e & (raw_x == raw_x), raw_x, -float("inf"))

    one = tl.cast(1.0, tl.float32)
    log2e = tl.cast(1.4426950408889634, tl.float32)
    neg_log2e = tl.cast(-1.4426950408889634, tl.float32)

    if USE_SIGMOID:
        probs = tl.where(mask_e, one / (one + tl.math.exp2(x * neg_log2e)), tl.cast(-1.0, tl.float32))
    else:
        m_val = tl.max(x, axis=0)
        safe_m = tl.where(m_val == -float("inf"), tl.cast(0.0, tl.float32), m_val)
        exps = tl.where(mask_e, tl.math.exp2((x - safe_m) * log2e), tl.cast(0.0, tl.float32))
        inv_s = one / tl.maximum(tl.sum(exps, axis=0), tl.cast(1e-12, tl.float32))
        probs = tl.where(mask_e, exps * inv_s, tl.cast(-1.0, tl.float32))

    # Iterative exact argmax selection in registers (zero atomics, zero global readback).
    work = probs
    w_base = tl.cast(row, tl.int64) * TOP_K
    k_offs = tl.arange(0, 16)
    k_mask = k_offs < TOP_K
    sel_w = tl.zeros((16,), dtype=tl.float32)
    sel_id = tl.zeros((16,), dtype=tl.int32)
    w_sum = tl.cast(0.0, tl.float32)
    for k_i in tl.static_range(TOP_K):
        best_val = tl.max(work, axis=0)
        is_best = (work == best_val) & mask_e
        raw_idx = tl.min(tl.where(is_best, offs_e, BLOCK_E), axis=0)
        best_idx = tl.where(raw_idx < E, raw_idx, tl.minimum(k_i, E - 1))
        safe_val = tl.where(raw_idx < E, best_val, tl.cast(0.0, tl.float32))
        sel_w = tl.where(k_offs == k_i, safe_val, sel_w)
        sel_id = tl.where(k_offs == k_i, best_idx.to(tl.int32), sel_id)
        w_sum += safe_val
        work = tl.where(offs_e == best_idx, tl.cast(-2.0, tl.float32), work)

    if RENORM:
        inv_w = one / tl.maximum(w_sum, tl.cast(1e-12, tl.float32))
        sel_w = sel_w * inv_w

    tl.store(TopkIds + w_base + k_offs, sel_id, mask=k_mask)
    tl.store(TopkWeights + w_base + k_offs, sel_w, mask=k_mask)


@triton.jit
def _moe_sorted_counts_kernel(
    SortedExperts,
    Counts,
    RawOffsets,
    NUM_SLOTS,
    NUM_EXPERTS: tl.constexpr,
    LOG2_STEPS: tl.constexpr,
):
    """Parallel per-expert lower/upper bound binary search on sorted expert IDs.

    Eliminates ``torch.bincount`` (which forces a CPU-GPU sync and breaks CUDA Graphs)
    with zero atomic ops, zero f64, and O(log NUM_SLOTS) per expert.
    """
    e = tl.program_id(0)
    lo = tl.cast(0, tl.int32)
    hi = tl.cast(NUM_SLOTS, tl.int32)
    for _ in tl.static_range(LOG2_STEPS):
        active = lo < hi
        mid = (lo + hi) >> 1
        safe_mid = tl.where(active, mid, 0)
        val = tl.load(SortedExperts + safe_mid, mask=active, other=NUM_EXPERTS)
        go_right = val < e
        lo = tl.where(active & go_right, mid + 1, lo)
        hi = tl.where(active & (~go_right), mid, hi)
    start = lo

    target_end = e + 1
    lo2 = start
    hi2 = tl.cast(NUM_SLOTS, tl.int32)
    for _ in tl.static_range(LOG2_STEPS):
        active = lo2 < hi2
        mid = (lo2 + hi2) >> 1
        safe_mid = tl.where(active, mid, 0)
        val = tl.load(SortedExperts + safe_mid, mask=active, other=NUM_EXPERTS)
        go_right = val < target_end
        lo2 = tl.where(active & go_right, mid + 1, lo2)
        hi2 = tl.where(active & (~go_right), mid, hi2)
    end = lo2

    tl.store(RawOffsets + e, start)
    tl.store(Counts + e, end - start)


@triton.jit
def _moe_align_scatter_kernel(
    Counts,
    RawOffsets,
    PaddedOffsets,
    ExpertIds,
    NumActiveBlocks,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Single-CTA race-free expert-bucket metadata + prefix-sum (zero CPU-GPU sync)."""
    tl.static_assert(BLOCK_M >= 16)
    r_cur = tl.cast(0, tl.int32)
    p_cur = tl.cast(0, tl.int32)
    b_cur = tl.cast(0, tl.int32)
    for e in range(0, NUM_EXPERTS):
        c_e = tl.load(Counts + e)
        tl.store(RawOffsets + e, r_cur)
        tl.store(PaddedOffsets + e, p_cur)
        n_blks = tl.cdiv(c_e, BLOCK_M)
        for bi in range(0, n_blks):
            tl.store(ExpertIds + b_cur + bi, e)
        r_cur += c_e
        p_cur += n_blks * BLOCK_M
        b_cur += n_blks
    tl.store(NumActiveBlocks, b_cur)


@triton.jit
def _moe_align_fill_tokens_kernel(
    Order,
    Counts,
    RawOffsets,
    PaddedOffsets,
    SortedTokenIds,
    NUM_SLOTS,
    BLOCK_M: tl.constexpr,
):
    """Parallel per-expert token scatter into padded block-aligned SortedTokenIds."""
    e = tl.program_id(0)
    c_e = tl.load(Counts + e)
    if c_e > 0:
        r_start = tl.load(RawOffsets + e)
        p_start = tl.load(PaddedOffsets + e)
        n_blks = tl.cdiv(c_e, BLOCK_M)
        offs = tl.arange(0, BLOCK_M)
        for bi in range(0, n_blks):
            local_i = bi * BLOCK_M + offs
            valid = local_i < c_e
            tok_slot = tl.load(Order + r_start + local_i, mask=valid, other=NUM_SLOTS)
            tl.store(SortedTokenIds + p_start + local_i, tok_slot.to(tl.int32))


@triton.jit
def _fused_moe_gemm_kernel(
    A,
    W,
    ScaleW,
    TopkWeights,
    SortedTokenIds,
    ExpertIds,
    NumActiveBlocks,
    Out,
    NUM_SLOTS,
    N,
    K,
    stride_am,
    stride_ak,
    stride_we,
    stride_wk,
    stride_wn,
    stride_om,
    stride_on,
    stride_se,
    stride_sn,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_SCALE_W: tl.constexpr,
    PER_COL_W: tl.constexpr,
    APPLY_WEIGHTS: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    FP8_U8_EMUL: tl.constexpr = False,
):
    """Single-Launch Grouped Token-Routed MoE GEMM (FP16/BF16 & W8A16 FP8 weights).

    Grid: ``(max_m_blocks * cdiv(N, BN),)`` with L2 swizzle.
    Each CTA checks ``pm < *NumActiveBlocks`` so the launch grid is 100% static and
    CUDA-Graph safe with zero CPU-GPU sync.
    """
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.static_assert(BK >= 16)
    tl.static_assert(GROUP >= 1)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(stride_ak == 1)
    tl.assume(stride_wn == 1)
    tl.assume(stride_on == 1)

    num_active = tl.load(NumActiveBlocks)
    nn = tl.cdiv(N, BN)
    pid = tl.program_id(0)
    if pid < num_active * nn:
        group_id = pid // (GROUP * nn)
        first_m = group_id * GROUP
        size_m = tl.maximum(1, tl.minimum(num_active - first_m, GROUP))
        local_pid = pid % (GROUP * nn)
        pm = first_m + local_pid % size_m
        pn = local_pid // size_m
        if (pm < num_active) & (pn < nn):
            expert_id = tl.load(ExpertIds + pm)
            offs_m = tl.arange(0, BM)
            slot_ids = tl.load(SortedTokenIds + pm * BM + offs_m)
            valid_m = slot_ids < NUM_SLOTS
            tok_ids = tl.where(valid_m, slot_ids // TOP_K, 0)

            offs_n = tl.max_contiguous(tl.multiple_of(pn * BN + tl.arange(0, BN), BN), BN)
            mask_n = offs_n < N
            offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

            a_ptrs = A + tl.cast(tok_ids[:, None], tl.int64) * stride_am + offs_k[None, :]
            w_base = tl.cast(expert_id, tl.int64) * stride_we
            w_ptrs = W + w_base + tl.cast(offs_k[:, None], tl.int64) * stride_wk + offs_n[None, :]

            acc = tl.zeros((BM, BN), dtype=tl.float32)
            k_tiles = tl.cdiv(K, BK)
            for k_idx in range(0, k_tiles):
                if EVEN_K:
                    a = tl.load(a_ptrs, mask=valid_m[:, None], other=0.0)
                    w_raw = tl.load(w_ptrs) if EVEN_N else tl.load(w_ptrs, mask=mask_n[None, :], other=0)
                else:
                    k_rem = K - k_idx * BK
                    mask_k = offs_k < k_rem
                    a = tl.load(a_ptrs, mask=valid_m[:, None] & mask_k[None, :], other=0.0)
                    w_mask = mask_k[:, None] if EVEN_N else (mask_k[:, None] & mask_n[None, :])
                    w_raw = tl.load(w_ptrs, mask=w_mask, other=0)
                w = fp8_e4m3fn_u8_to_dtype(w_raw, a.dtype) if FP8_U8_EMUL else w_raw.to(a.dtype)
                acc = tl.dot(a, w, acc)
                a_ptrs += BK
                w_ptrs += tl.cast(BK, tl.int64) * stride_wk

            if HAS_SCALE_W:
                if PER_COL_W:
                    sw = tl.load(
                        ScaleW + tl.cast(expert_id, tl.int64) * stride_se + offs_n * stride_sn,
                        mask=mask_n,
                        other=1.0,
                    ).to(tl.float32)
                    acc = acc * sw[None, :]
                else:
                    sw = tl.load(ScaleW + tl.cast(expert_id, tl.int64) * stride_se).to(tl.float32)
                    acc = acc * sw

            if APPLY_WEIGHTS:
                safe_slots = tl.where(valid_m, slot_ids, 0)
                tw = tl.load(TopkWeights + safe_slots, mask=valid_m, other=0.0).to(tl.float32)
                acc = acc * tw[:, None]

            safe_out_slots = tl.where(valid_m, slot_ids, 0)
            out_ptrs = Out + tl.cast(safe_out_slots[:, None], tl.int64) * stride_om + offs_n[None, :]
            out_mask = valid_m[:, None] if EVEN_N else (valid_m[:, None] & mask_n[None, :])
            tl.store(out_ptrs, acc, mask=out_mask)


@triton.jit
def _fused_moe_m1_gemm_kernel(
    A,
    W,
    ScaleW,
    TopkIds,
    TopkWeights,
    Out,
    N,
    K,
    stride_am,
    stride_we,
    stride_wk,
    stride_wn,
    stride_om,
    stride_se,
    stride_sn,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SHARED_A: tl.constexpr,
    HAS_SCALE_W: tl.constexpr,
    PER_COL_W: tl.constexpr,
    APPLY_WEIGHTS: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    FP8_U8_EMUL: tl.constexpr = False,
):
    """Zero-sort, zero-sync, CUDA-Graph-safe direct-routed M=1 MoE GEMM (FP16/BF16 & W8A16 FP8).

    Grid: ``(TOP_K, cdiv(N, BN))``. Eliminates all 4 token-sorting/alignment kernels on M=1 decode.
    """
    tl.static_assert(BN >= 16)
    tl.static_assert(BK >= 16)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(stride_wn == 1)

    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)

    expert_id = tl.load(TopkIds + pid_k)
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < 1
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    mask_n = offs_n < N
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

    a_row = tl.cast(0 if SHARED_A else pid_k, tl.int64) * stride_am
    a_ptrs = A + a_row + tl.cast(offs_m[:, None], tl.int64) * stride_am + offs_k[None, :]
    w_base = tl.cast(expert_id, tl.int64) * stride_we
    w_ptrs = W + w_base + tl.cast(offs_k[:, None], tl.int64) * stride_wk + offs_n[None, :]

    acc = tl.zeros((16, BN), dtype=tl.float32)
    k_tiles = tl.cdiv(K, BK)
    for k_idx in range(0, k_tiles):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            w_raw = (
                tl.load(w_ptrs, eviction_policy="evict_first")
                if EVEN_N
                else tl.load(w_ptrs, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
            )
        else:
            k_rem = K - k_idx * BK
            mask_k = offs_k < k_rem
            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w_mask = mask_k[:, None] if EVEN_N else (mask_k[:, None] & mask_n[None, :])
            w_raw = tl.load(w_ptrs, mask=w_mask, other=0, eviction_policy="evict_first")
        w = fp8_e4m3fn_u8_to_dtype(w_raw, a.dtype) if FP8_U8_EMUL else w_raw.to(a.dtype)
        acc = tl.dot(a, w, acc)
        a_ptrs += BK
        w_ptrs += tl.cast(BK, tl.int64) * stride_wk

    if HAS_SCALE_W:
        if PER_COL_W:
            sw = tl.load(
                ScaleW + tl.cast(expert_id, tl.int64) * stride_se + offs_n * stride_sn,
                mask=mask_n,
                other=1.0,
            ).to(tl.float32)
            acc = acc * sw[None, :]
        else:
            sw = tl.load(ScaleW + tl.cast(expert_id, tl.int64) * stride_se).to(tl.float32)
            acc = acc * sw

    if APPLY_WEIGHTS:
        tw = tl.load(TopkWeights + pid_k).to(tl.float32)
        acc = acc * tw

    out_ptrs = (
        Out
        + tl.cast(pid_k, tl.int64) * stride_om
        + tl.cast(offs_m[:, None], tl.int64) * stride_om
        + offs_n[None, :]
    )
    out_mask = mask_m[:, None] if EVEN_N else (mask_m[:, None] & mask_n[None, :])
    tl.store(out_ptrs, acc, mask=out_mask)


def _fused_moe_m1_gemm(
    x_2d,
    w_experts,
    topk_ids_1d,
    topk_weights_1d=None,
    *,
    shared_a=True,
    scale_w=None,
    apply_weights=False,
):
    top_k = topk_ids_1d.numel()
    _, k, n = w_experts.shape
    bn = 64 if n >= 64 else 32
    bk = 64 if k >= 64 else 32
    warps = 4
    stages = 3
    even_n = (n % bn) == 0
    even_k = (k % bk) == 0

    has_scale_w = scale_w is not None
    if has_scale_w:
        sw = scale_w if (scale_w.dtype == torch.float32 and scale_w.is_contiguous()) else scale_w.float().contiguous()
        per_col_w = sw.ndim == 2 and sw.shape[1] == n
        stride_se = sw.stride(0)
        stride_sn = sw.stride(1) if per_col_w else 0
    else:
        sw = x_2d
        per_col_w = False
        stride_se = 0
        stride_sn = 0

    tw_ptr = (
        (topk_weights_1d if (topk_weights_1d.dtype == torch.float32 and topk_weights_1d.is_contiguous()) else topk_weights_1d.float().contiguous())
        if (apply_weights and topk_weights_1d is not None)
        else x_2d
    )
    fp8_emul = needs_fp8_u8_emul(w_experts)
    w_arg = w_experts.view(torch.uint8) if fp8_emul else w_experts
    out = torch.empty((top_k, n), device=x_2d.device, dtype=x_2d.dtype)
    grid = (top_k, triton.cdiv(n, bn))
    args = (
        x_2d,
        w_arg,
        sw,
        topk_ids_1d,
        tw_ptr,
        out,
        n,
        k,
        x_2d.stride(0),
        w_arg.stride(0),
        w_arg.stride(1),
        w_arg.stride(2),
        out.stride(0),
        stride_se,
        stride_sn,
        bn,
        bk,
        bool(shared_a),
        has_scale_w,
        per_col_w,
        bool(apply_weights and topk_weights_1d is not None),
        even_n,
        even_k,
        fp8_emul,
    )
    key = (
        "fused_moe_m1_gemm",
        x_2d.dtype,
        w_arg.dtype,
        bn,
        bk,
        bool(shared_a),
        has_scale_w,
        per_col_w,
        bool(apply_weights and topk_weights_1d is not None),
        even_n,
        even_k,
        fp8_emul,
    )
    if not fast_launch_cubin(
        key, _fused_moe_m1_gemm_kernel, grid, args, num_warps=warps, num_stages=stages, label="fused-moe-m1-gemm"
    ):
        c = _fused_moe_m1_gemm_kernel[grid](*args, num_warps=warps, num_stages=stages)
        capture(c, "fused-moe-m1-gemm")
    return out


@triton.jit
def _moe_reduce_topk_kernel(
    RoutedOut,
    FinalOut,
    M,
    D,
    TOP_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused reduction across TOP_K routed expert outputs [M, TOP_K, D] -> [M, D]."""
    tl.static_assert(BLOCK_D >= 32)
    tl.static_assert(TOP_K >= 1)
    tl.assume(M > 0)
    tl.assume(D > 0)

    row = tl.program_id(0)
    pid_d = tl.program_id(1)
    cols = tl.max_contiguous(tl.multiple_of(pid_d * BLOCK_D + tl.arange(0, BLOCK_D), BLOCK_D), BLOCK_D)
    mask = cols < D
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    base = tl.cast(row, tl.int64) * TOP_K * D + cols
    for k_i in tl.static_range(TOP_K):
        acc += tl.load(RoutedOut + base + k_i * D, mask=mask, other=0.0).to(tl.float32)
    tl.store(FinalOut + tl.cast(row, tl.int64) * D + cols, acc, mask=mask)


def moe_topk_gating(router_logits, top_k, *, use_sigmoid=False, renormalize=True):
    """Fused Softmax/Sigmoid + Top-K + Renormalization returning ``(topk_weights, topk_ids)``."""
    x = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
    orig_shape = x.shape
    e = orig_shape[-1]
    x_2d = x.view(-1, e)
    m = x_2d.shape[0]
    if top_k < 1 or top_k > e or top_k > 16:
        raise ValueError(f"top_k must satisfy 1 <= top_k <= min(E, 16), got top_k={top_k}, E={e}")
    block_e = max(16, triton.next_power_of_2(e))
    if block_e > 256:
        raise ValueError(f"moe_topk_gating supports up to 256 experts, got E={e}")
    warps = 4 if block_e >= 64 else 2

    topk_weights = torch.empty((m, top_k), device=x.device, dtype=torch.float32)
    topk_ids = torch.empty((m, top_k), device=x.device, dtype=torch.int32)
    grid = (m,)
    args = (
        x_2d,
        topk_weights,
        topk_ids,
        m,
        e,
        x_2d.stride(0),
        x_2d.stride(1),
        int(top_k),
        block_e,
        bool(use_sigmoid),
        bool(renormalize),
    )
    key = ("moe_topk_gating", x_2d.dtype, int(top_k), block_e, bool(use_sigmoid), bool(renormalize))
    if not fast_launch_cubin(
        key, _moe_topk_gating_kernel, grid, args, num_warps=warps, num_stages=2, label="moe-topk-gating"
    ):
        compiled = _moe_topk_gating_kernel[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, "moe-topk-gating")
    return topk_weights.view(*orig_shape[:-1], top_k), topk_ids.view(*orig_shape[:-1], top_k)


def moe_align_block_size(topk_ids, num_experts, block_size):
    """Align token routing IDs into padded ``block_size`` expert buckets (100% GPU, CUDA-Graph-safe)."""
    flat = topk_ids.reshape(-1)
    num_slots = flat.numel()
    device = flat.device
    max_num_blocks = max(1, min(num_slots, triton.cdiv(num_slots, block_size) + num_experts))
    max_num_padded = max_num_blocks * block_size

    # Single async GPU radix sort returns both sorted expert IDs and original token slot order.
    sorted_experts, order = torch.sort(flat, stable=True)

    counts = get_scratch_tensor("moe_counts", (num_experts,), device, torch.int32)
    raw_offsets = get_scratch_tensor("moe_raw_off", (num_experts,), device, torch.int32)
    padded_offsets = get_scratch_tensor("moe_pad_off", (num_experts,), device, torch.int32)
    sorted_token_ids = get_scratch_tensor("moe_sorted_ids", (max_num_padded,), device, torch.int32)
    expert_ids = get_scratch_tensor("moe_exp_ids", (max_num_blocks,), device, torch.int32)
    num_active_blocks = get_scratch_tensor("moe_num_blks", (1,), device, torch.int32)

    need_bits = max(1, int(num_slots).bit_length())
    log2_steps = next((b for b in (8, 12, 16, 20, 24, 30) if b >= need_bits), 30)
    args_c = (sorted_experts, counts, raw_offsets, num_slots, num_experts, log2_steps)
    key_c = ("moe_sorted_counts", sorted_experts.dtype, num_experts, log2_steps)
    if not fast_launch_cubin(
        key_c,
        _moe_sorted_counts_kernel,
        (num_experts,),
        args_c,
        num_warps=1,
        num_stages=1,
        label="moe-sorted-counts",
    ):
        cc = _moe_sorted_counts_kernel[(num_experts,)](*args_c, num_warps=1, num_stages=1)
        capture(cc, "moe-sorted-counts")

    args_s = (
        counts,
        raw_offsets,
        padded_offsets,
        expert_ids,
        num_active_blocks,
        num_experts,
        block_size,
    )
    key_s = ("moe_align_meta", num_experts, block_size)
    if not fast_launch_cubin(
        key_s, _moe_align_scatter_kernel, (1,), args_s, num_warps=1, num_stages=1, label="moe-align-meta"
    ):
        cs = _moe_align_scatter_kernel[(1,)](*args_s, num_warps=1, num_stages=1)
        capture(cs, "moe-align-meta")

    args_f = (order, counts, raw_offsets, padded_offsets, sorted_token_ids, num_slots, block_size)
    key_f = ("moe_align_fill", order.dtype, block_size)
    if not fast_launch_cubin(
        key_f,
        _moe_align_fill_tokens_kernel,
        (num_experts,),
        args_f,
        num_warps=4,
        num_stages=2,
        label="moe-align-fill",
    ):
        cf = _moe_align_fill_tokens_kernel[(num_experts,)](*args_f, num_warps=4, num_stages=2)
        capture(cf, "moe-align-fill")
    return sorted_token_ids, expert_ids, num_active_blocks, max_num_blocks


def _choose_moe_tile(num_slots, num_experts, n, k):
    avg_tok = max(1, num_slots // max(1, num_experts))
    if avg_tok <= 16:
        return 16, 64, 64, 4, 3
    if avg_tok <= 32:
        return 32, 64, 64, 4, 3
    if n >= 2048 and k >= 512:
        return 64, 128, 64, 8, 3
    return 64, 64, 64, 4, 3


def fused_moe_gemm(
    x,
    w_experts,
    topk_ids,
    topk_weights=None,
    *,
    scale_w=None,
    apply_weights=False,
    prealigned=None,
    out=None,
):
    """Single-Launch Grouped Token-Routed MoE GEMM: ``[M, K] x [E, K, N] -> [M, top_k, N]``."""
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = w_experts if w_experts.is_contiguous() else w_experts.contiguous()
    m, k = x_c.shape
    num_experts, wk, n = w_c.shape
    if wk != k:
        raise ValueError(f"fused_moe_gemm K mismatch: x has {k}, w_experts has {wk}")
    top_k = topk_ids.shape[-1]
    num_slots = m * top_k
    bm, bn, bk, warps, stages = _choose_moe_tile(num_slots, num_experts, n, k)

    if prealigned is not None and prealigned[4] == bm:
        sorted_token_ids, expert_ids, num_active_blocks, max_m_blocks, _ = prealigned
    else:
        sorted_token_ids, expert_ids, num_active_blocks, max_m_blocks = moe_align_block_size(
            topk_ids, num_experts, bm
        )

    out_2d = (
        torch.empty((num_slots, n), device=x_c.device, dtype=x_c.dtype)
        if out is None
        else out.view(num_slots, n)
    )
    has_scale_w = scale_w is not None
    if has_scale_w:
        sw = scale_w if (scale_w.dtype == torch.float32 and scale_w.is_contiguous()) else scale_w.float().contiguous()
        per_col_w = sw.ndim == 2 and sw.shape[1] == n
        stride_se = sw.stride(0)
        stride_sn = sw.stride(1) if per_col_w else 0
    else:
        sw = x_c
        per_col_w = False
        stride_se = 0
        stride_sn = 0

    tw_ptr = (
        (topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.float().contiguous()).view(-1)
        if (apply_weights and topk_weights is not None)
        else x_c
    )
    fp8_emul = needs_fp8_u8_emul(w_c)
    w_arg = w_c.view(torch.uint8) if fp8_emul else w_c
    even_n = (n % bn) == 0
    even_k = (k % bk) == 0
    group = 8
    grid = (max_m_blocks * triton.cdiv(n, bn),)
    args = (
        x_c,
        w_arg,
        sw,
        tw_ptr,
        sorted_token_ids,
        expert_ids,
        num_active_blocks,
        out_2d,
        num_slots,
        n,
        k,
        x_c.stride(0),
        x_c.stride(1),
        w_arg.stride(0),
        w_arg.stride(1),
        w_arg.stride(2),
        out_2d.stride(0),
        out_2d.stride(1),
        stride_se,
        stride_sn,
        int(top_k),
        bm,
        bn,
        bk,
        group,
        has_scale_w,
        per_col_w,
        bool(apply_weights and topk_weights is not None),
        even_n,
        even_k,
        fp8_emul,
    )
    key = (
        "fused_moe_gemm",
        x_c.dtype,
        w_arg.dtype,
        int(top_k),
        bm,
        bn,
        bk,
        group,
        has_scale_w,
        per_col_w,
        bool(apply_weights and topk_weights is not None),
        even_n,
        even_k,
        fp8_emul,
    )
    if not fast_launch_cubin(
        key, _fused_moe_gemm_kernel, grid, args, num_warps=warps, num_stages=stages, label="fused-moe-gemm"
    ):
        compiled = _fused_moe_gemm_kernel[grid](*args, num_warps=warps, num_stages=stages)
        capture(compiled, "fused-moe-gemm")
    return out_2d.view(m, top_k, n)


def fused_moe_ffn(
    x,
    w_gate_up,
    w_down,
    router_logits,
    top_k,
    *,
    use_sigmoid=False,
    renormalize=True,
    scale_gu=None,
    scale_down=None,
):
    """Complete end-to-end Fused MoE SwiGLU FFN layer (FP16/BF16 & W8A16 FP8)."""
    x_2d = (x if x.is_contiguous() else x.contiguous()).view(-1, x.shape[-1])
    m, d = x_2d.shape
    num_experts = w_gate_up.shape[0]
    inter = w_down.shape[1]

    topk_weights, topk_ids = moe_topk_gating(
        router_logits.view(m, num_experts), top_k, use_sigmoid=use_sigmoid, renormalize=renormalize
    )
    if m == 1 and x_2d.dtype in (torch.float16, torch.bfloat16) and w_gate_up.is_contiguous() and w_down.is_contiguous():
        ids_1d = topk_ids.reshape(-1)
        w_1d = topk_weights.reshape(-1)
        gu = _fused_moe_m1_gemm(
            x_2d, w_gate_up, ids_1d, shared_a=True, scale_w=scale_gu, apply_weights=False
        )
        act = swiglu_packed(gu)
        routed_out = _fused_moe_m1_gemm(
            act, w_down, ids_1d, w_1d, shared_a=False, scale_w=scale_down, apply_weights=True
        ).view(1, top_k, d)
    else:
        num_slots = m * top_k
        bm1, _, _, _, _ = _choose_moe_tile(num_slots, num_experts, 2 * inter, d)
        aligned = (*moe_align_block_size(topk_ids, num_experts, bm1), bm1)

        gu = fused_moe_gemm(
            x_2d, w_gate_up, topk_ids, scale_w=scale_gu, apply_weights=False, prealigned=aligned
        )
        act = swiglu_packed(gu.view(num_slots, 2 * inter))

        # Down projection takes per-slot [M * top_k, inter] inputs (each slot routed to 1 expert -> TOP_K=1)
        flat_ids = topk_ids.reshape(num_slots, 1)
        flat_w = topk_weights.reshape(num_slots, 1)
        bm2, _, _, _, _ = _choose_moe_tile(num_slots, num_experts, d, inter)
        aligned2 = aligned if bm2 == bm1 else (*moe_align_block_size(flat_ids, num_experts, bm2), bm2)
        routed_out = fused_moe_gemm(
            act,
            w_down,
            flat_ids,
            flat_w,
            scale_w=scale_down,
            apply_weights=True,
            prealigned=aligned2,
        ).view(m, top_k, d)

    out = torch.empty((m, d), device=x_2d.device, dtype=x_2d.dtype)
    block_d = 1024 if d >= 1024 else max(64, triton.next_power_of_2(d))
    warps = 4 if block_d <= 1024 else 8
    grid_r = (m, triton.cdiv(d, block_d))
    args_r = (routed_out, out, m, d, int(top_k), block_d)
    key_r = ("moe_reduce_topk", routed_out.dtype, out.dtype, int(top_k), block_d)
    if not fast_launch_cubin(
        key_r, _moe_reduce_topk_kernel, grid_r, args_r, num_warps=warps, num_stages=2, label="moe-reduce-topk"
    ):
        compiled = _moe_reduce_topk_kernel[grid_r](*args_r, num_warps=warps, num_stages=2)
        capture(compiled, "moe-reduce-topk")
    return out.view(*x.shape[:-1], d)
