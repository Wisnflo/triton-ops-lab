"""Frontier LLM Vocabulary Sampling Triton Kernels (V = 32K .. 512K+, Zero Atomics, Zero f64).

Provides:
  1. ``fused_argmax_logits``: 2-stage Split-V vectorized argmax saturating all SMs even at
     ``B=1`` with exact lowest-index deterministic tie-breaking matching ``torch.argmax``
     and NaN-safe clamping.
  2. ``fused_top_k_top_p_sample``: 2-stage parallel block Top-K tournament (order-preserving
     signed-int32 packed keys + exact FP32 value reload) fused with temperature scaling,
     ``MUFU.EX2`` softmax, Top-P nucleus cumulative masking, and Philox uniform sampling.
     Supports ``V`` up to 524K+ (Llama-3 128K, Qwen2.5/3 152K, Gemma-2/3 256K), greedy
     ``temperature == 0.0``, pure Top-P (``top_k is None`` or ``top_k <= 0``), and strided
     ``logits[:, -1, :]`` views without contiguous copy.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .capture import capture
from .cpp_launcher import fast_launch_cubin, get_scratch_tensor


@triton.jit
def _argmax_stage1_kernel(
    Logits,
    PartVals,
    PartIds,
    V,
    stride_b,
    NUM_CHUNKS,
    BLOCK_V: tl.constexpr,
    EVICT_STREAM: tl.constexpr,
):
    """Stage 1 Split-V argmax: Grid (B, NUM_CHUNKS), vectorized LDG.128, deterministic ties."""
    tl.static_assert(BLOCK_V >= 256)
    tl.assume(V > 0)
    tl.assume(NUM_CHUNKS > 0)

    b_idx = tl.program_id(0)
    c_idx = tl.program_id(1)

    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_V), BLOCK_V), BLOCK_V)
    cols = c_idx * BLOCK_V + offs
    mask = cols < V

    ptrs = Logits + tl.cast(b_idx, tl.int64) * stride_b + tl.cast(cols, tl.int64)
    if EVICT_STREAM:
        raw = tl.load(ptrs, mask=mask, other=-float("inf"), eviction_policy="evict_first").to(tl.float32)
    else:
        raw = tl.load(ptrs, mask=mask, other=-float("inf")).to(tl.float32)
    # Sanitize NaN to -inf so corrupted logits never poison reduction or emit OOB index V.
    vals = tl.where((raw == raw) & mask, raw, -float("inf"))

    best_val = tl.max(vals, axis=0)
    is_best = (vals == best_val) & mask
    best_idx = tl.min(tl.where(is_best, cols, V), axis=0)
    best_idx = tl.where(best_idx < V, best_idx, 0)

    out_off = tl.cast(b_idx, tl.int64) * NUM_CHUNKS + c_idx
    tl.store(PartVals + out_off, best_val)
    tl.store(PartIds + out_off, best_idx.to(tl.int32))


@triton.jit
def _argmax_stage2_kernel(
    PartVals,
    PartIds,
    Out,
    V,
    NUM_CHUNKS,
    CHUNK_PAD: tl.constexpr,
):
    """Stage 2 Split-V argmax reduce: Grid (B,), exact lowest-index tie-break, NaN-safe."""
    tl.static_assert(CHUNK_PAD >= 16)
    b_idx = tl.program_id(0)
    offs = tl.arange(0, CHUNK_PAD)
    mask = offs < NUM_CHUNKS
    base = tl.cast(b_idx, tl.int64) * NUM_CHUNKS

    raw_vals = tl.load(PartVals + base + offs, mask=mask, other=-float("inf"))
    vals = tl.where((raw_vals == raw_vals) & mask, raw_vals, -float("inf"))
    ids = tl.load(PartIds + base + offs, mask=mask, other=V)
    best_val = tl.max(vals, axis=0)
    is_best = (vals == best_val) & mask
    best_idx = tl.min(tl.where(is_best, ids, V), axis=0)
    best_idx = tl.where(best_idx < V, best_idx, 0)
    tl.store(Out + b_idx, best_idx.to(tl.int64))


@triton.jit
def _topk_stage1_kernel(
    Logits,
    CandVals,
    CandIds,
    V,
    stride_b,
    NUM_CHUNKS,
    TOP_K,
    K_PAD: tl.constexpr,
    SUB_V: tl.constexpr,
    SUBS_PER_CHUNK: tl.constexpr,
):
    """Stage 1 parallel chunk Top-K using order-preserving int32 keys + exact FP32 reload.

    Each CTA scans ``CHUNK_V = SUB_V * SUBS_PER_CHUNK`` (2048 / 4096 / 8192) elements in
    ``SUB_V=512`` register-resident sub-tiles (0 spills), maintains the exact top ``K_PAD``
    keys via tiny bitonic merges, then reloads exact FP32 logit values from L1 cache for
    the winning ``TOP_K`` elements. Even at ``SUBS_PER_CHUNK=16`` (13-bit local offset),
    19 float bits remain (1 sign + 8 exp + 10 mantissa) -> 100% bit-exact for FP16 & BF16.
    """
    tl.static_assert(SUB_V == 512)
    tl.static_assert((K_PAD == 32) or (K_PAD == 64) or (K_PAD == 128))
    tl.static_assert((SUBS_PER_CHUNK == 4) or (SUBS_PER_CHUNK == 8) or (SUBS_PER_CHUNK == 16))
    tl.assume(V > 0)
    tl.assume(NUM_CHUNKS > 0)

    b_idx = tl.program_id(0)
    c_idx = tl.program_id(1)
    chunk_v: tl.constexpr = SUB_V * SUBS_PER_CHUNK
    chunk_base = c_idx * chunk_v
    row_ptr = Logits + tl.cast(b_idx, tl.int64) * stride_b

    offs_sub = tl.max_contiguous(tl.multiple_of(tl.arange(0, SUB_V), SUB_V), SUB_V)
    sentinel = tl.cast(-2147483648, tl.int32)
    flip_mask = tl.cast(0x7FFFFFFF, tl.int32)
    hi_mask = tl.cast(-chunk_v, tl.int32)
    lo_max = tl.cast(chunk_v - 1, tl.int32)
    best_keys = tl.full((K_PAD,), sentinel, dtype=tl.int32)

    for s in tl.static_range(SUBS_PER_CHUNK):
        local_idx = s * SUB_V + offs_sub
        cols = chunk_base + local_idx
        mask = cols < V
        raw = tl.load(row_ptr + tl.cast(cols, tl.int64), mask=mask, other=-float("inf")).to(tl.float32)
        # Sanitize NaN -> -inf before bitcast so +NaN (0x7FC00000) never outranks finite logits.
        vals = tl.where((raw == raw) & mask, raw, -float("inf"))

        bits = vals.to(tl.int32, bitcast=True)
        ord_i = tl.where(bits < 0, bits ^ flip_mask, bits)
        # Keep top 19..21 float bits (exact for FP16 & BF16) and invert local offset for ties.
        packed = (ord_i & hi_mask) | (lo_max - local_idx.to(tl.int32))
        keys = tl.where(mask, packed, sentinel)

        sorted_sub = tl.sort(keys, descending=True)
        # Halve sorted_sub from 512 down to K_PAD in registers (pure layout op)
        cur, _ = tl.split(tl.trans(tl.reshape(sorted_sub, (2, 256))))
        cur, _ = tl.split(tl.trans(tl.reshape(cur, (2, 128))))
        if K_PAD <= 64:
            cur, _ = tl.split(tl.trans(tl.reshape(cur, (2, 64))))
        if K_PAD <= 32:
            cur, _ = tl.split(tl.trans(tl.reshape(cur, (2, 32))))

        if s == 0:
            best_keys = cur
        else:
            merged = tl.reshape(tl.join(best_keys, cur), (2 * K_PAD,))
            merged_sorted = tl.sort(merged, descending=True)
            best_keys, _ = tl.split(tl.trans(tl.reshape(merged_sorted, (2, K_PAD))))

    k_offs = tl.arange(0, K_PAD)
    valid_key = (k_offs < TOP_K) & (best_keys != sentinel)
    local_win = lo_max - (best_keys & lo_max)
    global_win = chunk_base + local_win
    valid_win = valid_key & (global_win < V)

    # Reload exact FP32 logit values from L1 cache (only K_PAD elements!) and re-sanitize NaN.
    exact_raw = tl.load(
        row_ptr + tl.cast(tl.where(valid_win, global_win, 0), tl.int64),
        mask=valid_win,
        other=-float("inf"),
    ).to(tl.float32)
    exact_vals = tl.where((exact_raw == exact_raw) & valid_win, exact_raw, -float("inf"))

    out_base = (tl.cast(b_idx, tl.int64) * NUM_CHUNKS + c_idx) * K_PAD
    tl.store(CandVals + out_base + k_offs, exact_vals)
    tl.store(CandIds + out_base + k_offs, tl.where(valid_win, global_win, V).to(tl.int32))


@triton.jit
def _topk_topp_stage2_kernel(
    CandVals,
    CandIds,
    Out,
    V,
    NUM_CHUNKS,
    INV_TEMP,
    TOP_P,
    SEED,
    TOP_K,
    K_PAD: tl.constexpr,
):
    """Stage 2: Global Top-K merge + Temperature + Softmax + Top-P nucleus + Philox sample."""
    tl.static_assert((K_PAD == 32) or (K_PAD == 64) or (K_PAD == 128))
    tl.assume(V > 0)
    tl.assume(NUM_CHUNKS > 0)

    b_idx = tl.program_id(0)
    k_offs = tl.arange(0, K_PAD)
    row_base = tl.cast(b_idx, tl.int64) * NUM_CHUNKS * K_PAD

    sentinel = tl.cast(-2147483648, tl.int32)
    flip_mask = tl.cast(0x7FFFFFFF, tl.int32)
    hi_mask = tl.cast(-8192, tl.int32)
    lo_max = tl.cast(8191, tl.int32)
    best_keys = tl.full((K_PAD,), sentinel, dtype=tl.int32)

    # Supports up to 8192 candidates per row (13-bit cand_id -> 19 float bits = exact FP16 & BF16!)
    for c in range(0, NUM_CHUNKS):
        cand_id = c * K_PAD + k_offs
        raw_vals = tl.load(CandVals + row_base + cand_id)
        vals = tl.where(raw_vals == raw_vals, raw_vals, -float("inf"))
        ids = tl.load(CandIds + row_base + cand_id)
        valid = ids < V

        bits = vals.to(tl.int32, bitcast=True)
        ord_i = tl.where(bits < 0, bits ^ flip_mask, bits)
        packed = (ord_i & hi_mask) | (lo_max - cand_id.to(tl.int32))
        cur = tl.where(valid, packed, sentinel)

        if c == 0:
            best_keys = cur
        else:
            merged = tl.reshape(tl.join(best_keys, cur), (2 * K_PAD,))
            merged_sorted = tl.sort(merged, descending=True)
            best_keys, _ = tl.split(tl.trans(tl.reshape(merged_sorted, (2, K_PAD))))

    valid_k = (k_offs < TOP_K) & (best_keys != sentinel)
    win_cand = lo_max - (best_keys & lo_max)
    safe_cand = tl.where(valid_k, win_cand, 0)

    top_raw = tl.load(CandVals + row_base + safe_cand, mask=valid_k, other=-float("inf"))
    top_vals = tl.where((top_raw == top_raw) & valid_k, top_raw, -float("inf"))
    top_ids = tl.load(CandIds + row_base + safe_cand, mask=valid_k, other=0)

    # Temperature scaling + numerically stable MUFU.EX2 softmax over Top-K.
    # Guard against m_val == +inf (inf - inf = NaN) and m_val == -inf (-inf - (-inf) = NaN).
    scaled = tl.where(valid_k, top_vals * tl.cast(INV_TEMP, tl.float32), -float("inf"))
    m_val = tl.max(scaled, axis=0)
    is_pos_inf = m_val == float("inf")
    is_finite_max = (m_val == m_val) & (m_val > -float("inf")) & (~is_pos_inf)
    log2e = tl.cast(1.4426950408889634, tl.float32)
    zero_f = tl.cast(0.0, tl.float32)
    one_f = tl.cast(1.0, tl.float32)
    safe_m = tl.where(is_finite_max, m_val, zero_f)
    exps_finite = tl.where(valid_k, tl.math.exp2((scaled - safe_m) * log2e), zero_f)
    exps_pos_inf = tl.where(valid_k & (scaled == float("inf")), one_f, zero_f)
    exps_all_neg = tl.where(valid_k, one_f, zero_f)
    exps = tl.where(is_finite_max, exps_finite, tl.where(is_pos_inf, exps_pos_inf, exps_all_neg))
    inv_sum = one_f / tl.maximum(tl.sum(exps, axis=0), tl.cast(1e-12, tl.float32))
    probs = exps * inv_sum

    # Top-P nucleus filter: keep token i iff cumulative prob BEFORE token i < top_p
    # (guarantees rank-0 token is ALWAYS kept even when probs[0] >= top_p).
    cdf_raw = tl.cumsum(probs, axis=0)
    cdf_prev = cdf_raw - probs
    in_nucleus = valid_k & ((k_offs == 0) | (cdf_prev < tl.cast(TOP_P, tl.float32)))
    nuc_probs = tl.where(in_nucleus, probs, zero_f)
    nuc_sum = tl.maximum(tl.sum(nuc_probs, axis=0), tl.cast(1e-12, tl.float32))
    cdf = tl.cumsum(nuc_probs / nuc_sum, axis=0)

    # Philox uniform random sample in [0, 1) (vectorized offset for universal Triton 3.4-3.9 compat)
    u_vec = tl.rand(SEED, b_idx * K_PAD + k_offs)
    u = tl.sum(tl.where(k_offs == 0, u_vec, zero_f), axis=0)
    hit = in_nucleus & (cdf >= u)
    # Fallback to highest-probability rank 0 if floating-point rounding left cdf[-1] < u
    chosen_rank = tl.min(tl.where(hit, k_offs, K_PAD), axis=0)
    chosen_rank = tl.where(chosen_rank < K_PAD, chosen_rank, 0)

    chosen_id = tl.sum(tl.where(k_offs == chosen_rank, top_ids, 0), axis=0)
    chosen_id = tl.where(chosen_id < V, chosen_id, 0)
    tl.store(Out + b_idx, chosen_id.to(tl.int64))


def _sample_large_topk_or_pure_topp(x, *, top_k, top_p, temperature, seed, out=None):
    """Exact GPU FP32 fallback for pure Top-P (``top_k is None``/``<=0``) or ``top_k > 128``."""
    v = x.shape[1]
    xf = x.float()
    xf = torch.where(torch.isnan(xf), torch.full_like(xf, float("-inf")), xf)
    if top_k is not None and int(top_k) > 0 and int(top_k) < v:
        top_vals, top_ids = torch.topk(xf, k=int(top_k), dim=-1, largest=True, sorted=True)
    else:
        top_vals, top_ids = torch.sort(xf, dim=-1, descending=True, stable=True)

    scaled = top_vals / float(temperature)
    m_val = scaled.max(dim=-1, keepdim=True).values
    is_pos_inf = torch.isposinf(m_val)
    is_finite = torch.isfinite(m_val)
    safe_m = torch.where(is_finite, m_val, torch.zeros_like(m_val))
    exps_finite = torch.exp(scaled - safe_m)
    exps_pos_inf = torch.isposinf(scaled).to(torch.float32)
    exps_all_neg = torch.ones_like(scaled)
    exps = torch.where(is_finite, exps_finite, torch.where(is_pos_inf, exps_pos_inf, exps_all_neg))
    probs = exps / exps.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    cdf_prev = torch.cumsum(probs, dim=-1) - probs
    in_nucleus = cdf_prev < float(top_p)
    in_nucleus[..., 0] = True
    nuc_probs = torch.where(in_nucleus, probs, torch.zeros_like(probs))
    nuc_probs = nuc_probs / nuc_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    gen = torch.Generator(device=x.device)
    gen.manual_seed(int(seed))
    choice = torch.multinomial(nuc_probs, num_samples=1, generator=gen)
    res = top_ids.gather(-1, choice).squeeze(-1).to(torch.int64)
    if out is not None:
        out.copy_(res)
        return out
    return res


def fused_argmax_logits(logits, *, out=None):
    """2-stage Split-V vectorized argmax over ``[B, V]`` logits (zero atomics, exact ties)."""
    if logits.ndim != 2:
        raise ValueError("fused_argmax_logits expects a 2D [B, V] tensor")
    x = logits if logits.stride(-1) == 1 else logits.contiguous()
    b, v = x.shape
    if b == 0 or v == 0:
        raise ValueError("fused_argmax_logits expects non-empty [B, V] logits")
    block_v = 2048 if v >= 4096 else (1024 if v >= 1024 else 256)
    num_chunks = triton.cdiv(v, block_v)
    evict_stream = (x.numel() * x.element_size()) > (24 * 1024 * 1024)

    part_vals = get_scratch_tensor("argmax_pvals", (b, num_chunks), x.device, torch.float32)
    part_ids = get_scratch_tensor("argmax_pids", (b, num_chunks), x.device, torch.int32)
    out_buf = torch.empty((b,), device=x.device, dtype=torch.int64) if out is None else out

    grid1 = (b, num_chunks)
    args1 = (x, part_vals, part_ids, v, x.stride(0), num_chunks, block_v, evict_stream)
    key1 = ("argmax_s1", x.dtype, block_v, evict_stream)
    warps1 = 8 if block_v >= 2048 else 4
    if not fast_launch_cubin(
        key1, _argmax_stage1_kernel, grid1, args1, num_warps=warps1, num_stages=2, label="argmax-s1"
    ):
        c1 = _argmax_stage1_kernel[grid1](*args1, num_warps=warps1, num_stages=2)
        capture(c1, "argmax-s1")

    chunk_pad = max(16, triton.next_power_of_2(num_chunks))
    grid2 = (b,)
    args2 = (part_vals, part_ids, out_buf, v, num_chunks, chunk_pad)
    key2 = ("argmax_s2", out_buf.dtype, chunk_pad)
    warps2 = 4 if chunk_pad >= 128 else 2
    if not fast_launch_cubin(
        key2, _argmax_stage2_kernel, grid2, args2, num_warps=warps2, num_stages=2, label="argmax-s2"
    ):
        c2 = _argmax_stage2_kernel[grid2](*args2, num_warps=warps2, num_stages=2)
        capture(c2, "argmax-s2")
    return out_buf


def fused_top_k_top_p_sample(
    logits,
    *,
    top_k=50,
    top_p=0.95,
    temperature=1.0,
    seed=42,
    out=None,
):
    """Fused 2-stage Top-K + Temperature + Top-P Nucleus Sampling over ``[B, V]`` logits."""
    if logits.ndim != 2:
        raise ValueError("fused_top_k_top_p_sample expects a 2D [B, V] tensor")
    if temperature < 0.0:
        raise ValueError("temperature must be non-negative")
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1]")
    x = logits if logits.stride(-1) == 1 else logits.contiguous()
    b, v = x.shape
    if b == 0 or v == 0:
        raise ValueError("fused_top_k_top_p_sample expects non-empty [B, V] logits")

    # Greedy decoding shortcut (temperature == 0.0 or top_k == 1 or singleton vocab)
    if temperature == 0.0 or v == 1 or (top_k is not None and int(top_k) == 1):
        return fused_argmax_logits(x, out=out)

    # Pure Top-P (top_k is None or <= 0) or large top_k > 128
    if top_k is None or int(top_k) <= 0:
        return _sample_large_topk_or_pure_topp(
            x, top_k=None, top_p=top_p, temperature=temperature, seed=seed, out=out
        )
    k_eff = min(int(top_k), v)
    if k_eff > 128:
        return _sample_large_topk_or_pure_topp(
            x, top_k=k_eff, top_p=top_p, temperature=temperature, seed=seed, out=out
        )

    k_pad = max(32, triton.next_power_of_2(k_eff))
    sub_v = 512
    subs_per_chunk = None
    num_chunks = 0
    for candidate_subs in (4, 8, 16):
        nc = triton.cdiv(v, sub_v * candidate_subs)
        if nc * k_pad <= 8192:
            subs_per_chunk = candidate_subs
            num_chunks = nc
            break
    if subs_per_chunk is None:
        return _sample_large_topk_or_pure_topp(
            x, top_k=k_eff, top_p=top_p, temperature=temperature, seed=seed, out=out
        )

    cand_vals = get_scratch_tensor("sample_cvals", (b, num_chunks, k_pad), x.device, torch.float32)
    cand_ids = get_scratch_tensor("sample_cids", (b, num_chunks, k_pad), x.device, torch.int32)
    out_buf = torch.empty((b,), device=x.device, dtype=torch.int64) if out is None else out

    grid1 = (b, num_chunks)
    args1 = (
        x,
        cand_vals,
        cand_ids,
        v,
        x.stride(0),
        num_chunks,
        k_eff,
        k_pad,
        sub_v,
        subs_per_chunk,
    )
    key1 = ("topk_s1", x.dtype, k_pad, sub_v, subs_per_chunk)
    if not fast_launch_cubin(
        key1, _topk_stage1_kernel, grid1, args1, num_warps=4, num_stages=2, label="topk-sample-s1"
    ):
        c1 = _topk_stage1_kernel[grid1](*args1, num_warps=4, num_stages=2)
        capture(c1, "topk-sample-s1")

    grid2 = (b,)
    args2 = (
        cand_vals,
        cand_ids,
        out_buf,
        v,
        num_chunks,
        float(1.0 / temperature),
        float(top_p),
        int(seed),
        k_eff,
        k_pad,
    )
    key2 = ("topk_topp_s2", out_buf.dtype, k_pad)
    if not fast_launch_cubin(
        key2, _topk_topp_stage2_kernel, grid2, args2, num_warps=4, num_stages=2, label="topk-sample-s2"
    ):
        c2 = _topk_topp_stage2_kernel[grid2](*args2, num_warps=4, num_stages=2)
        capture(c2, "topk-sample-s2")
    return out_buf
