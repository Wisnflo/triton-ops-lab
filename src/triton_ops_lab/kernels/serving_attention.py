"""Production Serving Attention kernels (FlashInfer / FlashMLA SOTA parity):
- Head-Grouped Tensor Core Paged KV Cache (block_table, block_size in {16, 32, 64})
  for GQA (7x-16x KV bandwidth reuse) and DeepSeek-MLA (16x KV bandwidth reuse)
- 2-stage Split-KV Decode with single-shot 2D vectorized LDG.128 reduce (zero atomic_add)
- Direct single-stage epilogue when NUM_SPLITS == 1 (zero workspace overhead for large batches)
- Variable-length Ragged (cu_seqlens) Prefill with large tiles, Q-prescale, & Sliding Window
- Ada sm_89 FP8 (float8_e4m3fn) KV Cache lossless-cast Tensor Core online-dequant decode
- Fused Paged KV Cache writer (reshape_and_cache_paged, supporting FP16/BF16 & FP8 quantization)
- Transparent C++ CUBIN v3 fast-dispatch cache (eliminates ~300us Python Event overhead)
"""

import functools
import math

import torch
import triton
import triton.language as tl

from ..references import quantize_kv_fp8 as quantize_kv_fp8
from .capture import capture
from .cpp_launcher import fast_launch_cubin, get_scratch_tensor
from .fp8_emul import (
    fp32_to_fp8_e4m3fn_u8,
    fp8_e4m3fn_u8_to_dtype_prescaled,
    fp8_e4m3fn_u8_to_fp16,
    fp8_e4m3fn_u8_to_fp16_prescaled,
)
from .launch import bind_compiled_kernel, device_profile, device_sm_count, has_approx_fdiv, needs_fp8_u8_emul

LOG2E = 1.4426950408889634
FP8_E4M3_MAX = 448.0
SUPPORTED_BLOCK_SIZES = (16, 32, 64)
MAX_DECODE_SPLITS = 64

_ONES_SCALE_CACHE: dict[int, torch.Tensor] = {}


def _device_sm_count(device):
    return device_sm_count(device)


@functools.lru_cache(maxsize=512)
def choose_decode_splits(
    batch_size, num_heads, max_seq_kv, block_size, num_sms, split_kv="auto", *, ctas_per_sm=2
):
    """Select Split-KV factor for decode to saturate GPU SMs with multi-CTA occupancy."""
    max_blocks = max(1, (max_seq_kv + block_size - 1) // block_size)
    if split_kv is False or split_kv == 1 or max_blocks < 2:
        return 1
    if isinstance(split_kv, int) and not isinstance(split_kv, bool):
        if split_kv < 1:
            raise ValueError("split_kv must be 'auto', False, or a positive integer")
        return max(1, min(split_kv, max_blocks, MAX_DECODE_SPLITS))
    if split_kv != "auto":
        raise ValueError(f"Unsupported split_kv policy: {split_kv!r}")
    base_ctas = max(1, batch_size * num_heads)
    # Ensure at least 2 KV blocks per split so Stage-2 overhead is amortized.
    max_useful = min(max_blocks // 2, MAX_DECODE_SPLITS)
    if max_useful <= 1:
        return 1
    # Multi-CTA wave-quantization-aware cost model: target `ctas_per_sm` concurrent CTAs
    # per SM so L2/HBM latency is fully hidden (e.g. 2 CTAs/SM = 116 slots on L4's 58 SMs,
    # avoiding 1-CTA/SM 8% warp-occupancy stalls on Llama-3-8B Hkv=8).
    eff_slots = max(1, int(num_sms) * max(1, int(ctas_per_sm)))
    best_s = 1
    best_cost = float(((base_ctas + eff_slots - 1) // eff_slots) * max_blocks)
    for s in range(2, max_useful + 1):
        waves = (base_ctas * s + eff_slots - 1) // eff_slots
        blks_per_split = (max_blocks + s - 1) // s
        reduce_penalty = 2.0 + (0.15 + 0.02 * base_ctas) * s
        cost = float(waves * blks_per_split) + reduce_penalty
        if cost < best_cost:
            best_cost = cost
            best_s = s
    return best_s


def quantize_mla_kv_fp8(kv_latent, k_rope=None):
    """Quantize MLA compressed KV latent cache (and optional k_rope) to float8_e4m3fn."""
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PyTorch float8_e4m3fn dtype is unavailable in this installation")

    def _quant_tensor(t):
        tf = t.float()
        amax = tf.abs().amax().clamp_min(1e-6)
        scale = (amax / FP8_E4M3_MAX).reshape(1).to(torch.float32)
        q_t = (tf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return q_t, scale

    kv_fp8, kv_scale = _quant_tensor(kv_latent)
    if k_rope is None:
        return kv_fp8, kv_scale
    kr_fp8, kr_scale = _quant_tensor(k_rope)
    return kv_fp8, kr_fp8, kv_scale, kr_scale


def _cached_ones_scale(device):
    if isinstance(device, torch.device) and device.type == "cuda":
        idx = 0 if device.index is None else int(device.index)
        t = _ONES_SCALE_CACHE.get(idx)
        if t is None:
            t = torch.ones((1,), device=device, dtype=torch.float32)
            _ONES_SCALE_CACHE[idx] = t
        return t
    return torch.ones((1,), device=device, dtype=torch.float32)


def _normalize_scale_tensor(scale, device, num_heads=1):
    """Convert None / float / 1D tensor scale into a contiguous FP32 tensor + per_head flag."""
    if scale is None:
        return _cached_ones_scale(device), False
    if isinstance(scale, (int, float)):
        return torch.tensor([float(scale)], device=device, dtype=torch.float32), False
    if scale.dtype == torch.float32 and scale.device == device and scale.is_contiguous() and scale.ndim == 1:
        s = scale
    else:
        s = scale.to(device=device, dtype=torch.float32).contiguous().reshape(-1)
    if s.numel() == 1:
        return s, False
    if s.numel() == num_heads:
        return s, True
    raise ValueError(f"Scale tensor must have 1 or {num_heads} elements, got {s.numel()}")


def _ensure_int32_contig(t):
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(dtype=torch.int32).contiguous()


# =============================================================================
# 1. Head-Grouped Tensor Core & Single-Head GQA Paged + Split-KV + FP8 Decode
# =============================================================================


@triton.jit
def _gqa_paged_decode_grouped_stage1(
    Q,
    K_cache,
    V_cache,
    Block_table,
    Seq_lens,
    K_scale,
    V_scale,
    O_part,
    Lse_part,
    Out_direct,
    H_Q,
    H_KV,
    MAX_BLOCKS_PER_SEQ,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_btb,
    stride_bts,
    stride_ob,
    stride_oh,
    stride_od,
    QK_SCALE,
    WINDOW_SIZE,
    GROUP_SIZE: tl.constexpr,
    H_TILE: tl.constexpr,
    NUM_H_TILES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    K_PER_HEAD_SCALE: tl.constexpr,
    V_PER_HEAD_SCALE: tl.constexpr,
    WRITE_DIRECT: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    EVICT_KV: tl.constexpr = False,
    FP8_U8_EMUL: tl.constexpr = False,
):
    """FlashInfer-style Head-Grouped Tensor Core GQA Paged Split-KV Decode (FP16/BF16/FP8 KV).

    Grid: ``(B * H_KV * NUM_H_TILES, NUM_SPLITS)``.
    Each CTA processes up to ``H_TILE=16`` query heads sharing the same KV head, loading each
    K/V block ONCE (GROUP_SIZE-fold bandwidth reduction) and executing QK^T and PV on Tensor
    Cores. FP8 e4m3fn K/V blocks are bit-exactly cast to Q's FP16/BF16 dtype before HMMA.
    """
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert((BLOCK_SIZE == 16) or (BLOCK_SIZE == 32) or (BLOCK_SIZE == 64))
    tl.static_assert(H_TILE == 16)
    tl.static_assert(GROUP_SIZE >= 1)
    tl.static_assert(NUM_SPLITS >= 1)
    tl.assume(H_Q > 0)
    tl.assume(H_KV > 0)
    tl.assume(MAX_BLOCKS_PER_SEQ > 0)
    tl.assume(stride_qd == 1)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vd == 1)
    tl.assume(stride_od == 1)

    pid0 = tl.program_id(0)
    split_id = tl.program_id(1)

    ht_idx = pid0 % NUM_H_TILES
    bhkv = pid0 // NUM_H_TILES
    b_idx = bhkv // H_KV
    hkv_idx = bhkv % H_KV

    g_offs = ht_idx * H_TILE + tl.arange(0, H_TILE)
    h_valid = g_offs < GROUP_SIZE
    hq_offs = hkv_idx * GROUP_SIZE + g_offs

    raw_seq_len = tl.load(Seq_lens + b_idx)
    seq_len = tl.maximum(0, tl.minimum(raw_seq_len, MAX_BLOCKS_PER_SEQ * BLOCK_SIZE))
    num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)

    if HAS_WINDOW:
        win_start = tl.maximum(0, seq_len - WINDOW_SIZE)
        min_blk = win_start // BLOCK_SIZE
    else:
        win_start = 0
        min_blk = 0

    active_blocks = tl.maximum(0, num_blocks - min_blk)
    blocks_per_split = tl.cdiv(active_blocks, NUM_SPLITS)
    blk_start = min_blk + split_id * blocks_per_split
    blk_end = tl.minimum(num_blocks, blk_start + blocks_per_split)

    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    offs_s = tl.arange(0, BLOCK_SIZE)
    bh_offs = tl.cast(b_idx, tl.int64) * H_Q + tl.cast(hq_offs, tl.int64)
    part_idx = bh_offs * NUM_SPLITS + split_id

    if blk_start >= blk_end:
        if WRITE_DIRECT:
            o_ptrs = (
                Out_direct
                + tl.cast(b_idx, tl.int64) * stride_ob
                + tl.cast(hq_offs[:, None], tl.int64) * stride_oh
                + ds[None, :] * stride_od
            )
            tl.store(o_ptrs, tl.zeros((H_TILE, D), dtype=tl.float32), mask=h_valid[:, None])
        else:
            tl.store(
                O_part + part_idx[:, None] * D + ds[None, :],
                tl.zeros((H_TILE, D), dtype=tl.float32),
                mask=h_valid[:, None],
            )
            tl.store(
                Lse_part + part_idx,
                tl.full((H_TILE,), -float("inf"), dtype=tl.float32),
                mask=h_valid,
            )
    else:
        q_ptrs = (
            Q
            + tl.cast(b_idx, tl.int64) * stride_qb
            + tl.cast(hq_offs[:, None], tl.int64) * stride_qh
            + ds[None, :] * stride_qd
        )
        q_tile = tl.load(q_ptrs, mask=h_valid[:, None], other=0.0)

        k_s = tl.load(K_scale + (hkv_idx if K_PER_HEAD_SCALE else 0)).to(tl.float32)
        v_s = tl.load(V_scale + (hkv_idx if V_PER_HEAD_SCALE else 0)).to(tl.float32)
        if FP8_U8_EMUL:
            k_s = k_s * tl.cast(256.0, tl.float32)
            v_s = v_s * tl.cast(256.0, tl.float32)
        qk_scale = tl.cast(QK_SCALE, tl.float32) * k_s

        bt_base = tl.cast(b_idx, tl.int64) * stride_btb
        k_h_off = tl.cast(hkv_idx, tl.int64) * stride_kh
        v_h_off = tl.cast(hkv_idx, tl.int64) * stride_vh

        m = tl.full((H_TILE,), -float("inf"), dtype=tl.float32)
        denom = tl.zeros((H_TILE,), dtype=tl.float32)
        acc = tl.zeros((H_TILE, D), dtype=tl.float32)

        # Split interior unmasked blocks from boundary blocks (left window edge & right seq tail).
        full_start = tl.maximum(blk_start, tl.cdiv(win_start, BLOCK_SIZE)) if HAS_WINDOW else blk_start
        full_end = tl.minimum(blk_end, seq_len // BLOCK_SIZE)

        # 1. Left window-edge partial block (only when HAS_WINDOW and win_start not aligned)
        if HAS_WINDOW:
            left_end = tl.minimum(blk_end, full_start)
            for blk_i in range(blk_start, left_end):
                phys_blk = tl.load(Block_table + bt_base + blk_i * stride_bts)
                tok_offs = blk_i * BLOCK_SIZE + offs_s
                tok_valid = (tok_offs >= win_start) & (tok_offs < seq_len)
                k_ptrs = (
                    K_cache
                    + tl.cast(phys_blk, tl.int64) * stride_kb
                    + offs_s[:, None] * stride_ks
                    + k_h_off
                    + ds[None, :] * stride_kd
                )
                v_ptrs = (
                    V_cache
                    + tl.cast(phys_blk, tl.int64) * stride_vb
                    + offs_s[:, None] * stride_vs
                    + v_h_off
                    + ds[None, :] * stride_vd
                )
                if EVICT_KV:
                    k_raw = tl.load(k_ptrs, mask=tok_valid[:, None], other=0, eviction_policy="evict_first")
                    v_raw = tl.load(v_ptrs, mask=tok_valid[:, None], other=0, eviction_policy="evict_first")
                else:
                    k_raw = tl.load(k_ptrs, mask=tok_valid[:, None], other=0)
                    v_raw = tl.load(v_ptrs, mask=tok_valid[:, None], other=0)
                k_mat = fp8_e4m3fn_u8_to_dtype_prescaled(k_raw, q_tile.dtype) if FP8_U8_EMUL else k_raw.to(q_tile.dtype)
                v_mat = fp8_e4m3fn_u8_to_dtype_prescaled(v_raw, q_tile.dtype) if FP8_U8_EMUL else v_raw.to(q_tile.dtype)
                scores = tl.dot(q_tile, tl.trans(k_mat)) * qk_scale
                scores = tl.where(tok_valid[None, :], scores, -float("inf"))
                block_max = tl.max(scores, axis=1)
                new_m = tl.maximum(m, block_max)
                ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
                p = tl.math.exp2(scores - ref_m[:, None])
                alpha = tl.math.exp2(m - ref_m)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(q_tile.dtype), v_mat, acc)
                denom = denom * alpha + tl.sum(p, axis=1)
                m = new_m

        # 2. Unmasked interior blocks (pure coalesced LDG.128, zero predicates)
        for blk_i in range(full_start, full_end):
            phys_blk = tl.load(Block_table + bt_base + blk_i * stride_bts)
            k_ptrs = (
                K_cache
                + tl.cast(phys_blk, tl.int64) * stride_kb
                + offs_s[:, None] * stride_ks
                + k_h_off
                + ds[None, :] * stride_kd
            )
            v_ptrs = (
                V_cache
                + tl.cast(phys_blk, tl.int64) * stride_vb
                + offs_s[:, None] * stride_vs
                + v_h_off
                + ds[None, :] * stride_vd
            )
            if EVICT_KV:
                k_raw = tl.load(k_ptrs, eviction_policy="evict_first")
                v_raw = tl.load(v_ptrs, eviction_policy="evict_first")
            else:
                k_raw = tl.load(k_ptrs)
                v_raw = tl.load(v_ptrs)
            k_mat = fp8_e4m3fn_u8_to_dtype_prescaled(k_raw, q_tile.dtype) if FP8_U8_EMUL else k_raw.to(q_tile.dtype)
            v_mat = fp8_e4m3fn_u8_to_dtype_prescaled(v_raw, q_tile.dtype) if FP8_U8_EMUL else v_raw.to(q_tile.dtype)

            scores = tl.dot(q_tile, tl.trans(k_mat)) * qk_scale
            block_max = tl.max(scores, axis=1)
            new_m = tl.maximum(m, block_max)
            p = tl.math.exp2(scores - new_m[:, None])
            alpha = tl.math.exp2(m - new_m)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q_tile.dtype), v_mat, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

        # 3. Right tail block (at most 1 block when seq_len % BLOCK_SIZE != 0)
        tail_start = tl.maximum(full_start, full_end)
        for blk_i in range(tail_start, blk_end):
            phys_blk = tl.load(Block_table + bt_base + blk_i * stride_bts)
            tok_offs = blk_i * BLOCK_SIZE + offs_s
            tok_valid = (tok_offs >= win_start) & (tok_offs < seq_len) if HAS_WINDOW else (tok_offs < seq_len)
            k_ptrs = (
                K_cache
                + tl.cast(phys_blk, tl.int64) * stride_kb
                + offs_s[:, None] * stride_ks
                + k_h_off
                + ds[None, :] * stride_kd
            )
            v_ptrs = (
                V_cache
                + tl.cast(phys_blk, tl.int64) * stride_vb
                + offs_s[:, None] * stride_vs
                + v_h_off
                + ds[None, :] * stride_vd
            )
            if EVICT_KV:
                k_raw = tl.load(k_ptrs, mask=tok_valid[:, None], other=0, eviction_policy="evict_first")
                v_raw = tl.load(v_ptrs, mask=tok_valid[:, None], other=0, eviction_policy="evict_first")
            else:
                k_raw = tl.load(k_ptrs, mask=tok_valid[:, None], other=0)
                v_raw = tl.load(v_ptrs, mask=tok_valid[:, None], other=0)
            k_mat = fp8_e4m3fn_u8_to_dtype_prescaled(k_raw, q_tile.dtype) if FP8_U8_EMUL else k_raw.to(q_tile.dtype)
            v_mat = fp8_e4m3fn_u8_to_dtype_prescaled(v_raw, q_tile.dtype) if FP8_U8_EMUL else v_raw.to(q_tile.dtype)

            scores = tl.dot(q_tile, tl.trans(k_mat)) * qk_scale
            scores = tl.where(tok_valid[None, :], scores, -float("inf"))
            block_max = tl.max(scores, axis=1)
            new_m = tl.maximum(m, block_max)
            ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.math.exp2(scores - ref_m[:, None])
            alpha = tl.math.exp2(m - ref_m)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q_tile.dtype), v_mat, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

        has_valid = denom > 0.0
        one = tl.cast(1.0, tl.float32)
        inv_denom = tl.where(has_valid, one / tl.where(has_valid, denom, one), 0.0)
        o_norm = acc * (inv_denom * v_s)[:, None]
        if WRITE_DIRECT:
            o_ptrs = (
                Out_direct
                + tl.cast(b_idx, tl.int64) * stride_ob
                + tl.cast(hq_offs[:, None], tl.int64) * stride_oh
                + ds[None, :] * stride_od
            )
            tl.store(o_ptrs, o_norm, mask=h_valid[:, None])
        else:
            lse = tl.where(
                has_valid,
                m + tl.math.log2(tl.where(has_valid, denom, one)),
                tl.cast(-float("inf"), tl.float32),
            )
            tl.store(O_part + part_idx[:, None] * D + ds[None, :], o_norm, mask=h_valid[:, None])
            tl.store(Lse_part + part_idx, lse, mask=h_valid)


@triton.jit
def _gqa_paged_decode_stage1(
    Q,
    K_cache,
    V_cache,
    Block_table,
    Seq_lens,
    K_scale,
    V_scale,
    O_part,
    Lse_part,
    Out_direct,
    H_Q,
    MAX_BLOCKS_PER_SEQ,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_btb,
    stride_bts,
    stride_ob,
    stride_oh,
    stride_od,
    QK_SCALE,
    WINDOW_SIZE,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    K_PER_HEAD_SCALE: tl.constexpr,
    V_PER_HEAD_SCALE: tl.constexpr,
    WRITE_DIRECT: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    EVICT_KV: tl.constexpr = False,
    FP8_U8_EMUL: tl.constexpr = False,
):
    """Single-head GQA/MHA Paged Split-KV Decode (used when GROUP_SIZE == 1)."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert((BLOCK_SIZE == 16) or (BLOCK_SIZE == 32) or (BLOCK_SIZE == 64))
    tl.static_assert(GROUP_SIZE >= 1)
    tl.static_assert(NUM_SPLITS >= 1)
    tl.assume(H_Q > 0)
    tl.assume(MAX_BLOCKS_PER_SEQ > 0)
    tl.assume(stride_qd == 1)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vd == 1)
    tl.assume(stride_od == 1)

    bh = tl.program_id(0)
    split_id = tl.program_id(1)
    b_idx = bh // H_Q
    hq_idx = bh % H_Q
    hkv_idx = hq_idx // GROUP_SIZE

    raw_seq_len = tl.load(Seq_lens + b_idx)
    seq_len = tl.maximum(0, tl.minimum(raw_seq_len, MAX_BLOCKS_PER_SEQ * BLOCK_SIZE))
    num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
    if HAS_WINDOW:
        win_start = tl.maximum(0, seq_len - WINDOW_SIZE)
        min_blk = win_start // BLOCK_SIZE
    else:
        win_start = 0
        min_blk = 0

    active_blocks = tl.maximum(0, num_blocks - min_blk)
    blocks_per_split = tl.cdiv(active_blocks, NUM_SPLITS)
    blk_start = min_blk + split_id * blocks_per_split
    blk_end = tl.minimum(num_blocks, blk_start + blocks_per_split)

    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    offs_s = tl.arange(0, BLOCK_SIZE)
    part_idx = tl.cast(bh, tl.int64) * NUM_SPLITS + split_id

    if blk_start >= blk_end:
        if WRITE_DIRECT:
            o_base = tl.cast(b_idx, tl.int64) * stride_ob + tl.cast(hq_idx, tl.int64) * stride_oh
            tl.store(Out_direct + o_base + ds * stride_od, tl.zeros((D,), dtype=tl.float32))
        else:
            tl.store(O_part + part_idx * D + ds, tl.zeros((D,), dtype=tl.float32))
            tl.store(Lse_part + part_idx, tl.cast(-float("inf"), tl.float32))
    else:
        q_base = tl.cast(b_idx, tl.int64) * stride_qb + tl.cast(hq_idx, tl.int64) * stride_qh
        q = tl.load(Q + q_base + ds * stride_qd).to(tl.float32)

        k_s = tl.load(K_scale + (hkv_idx if K_PER_HEAD_SCALE else 0)).to(tl.float32)
        v_s = tl.load(V_scale + (hkv_idx if V_PER_HEAD_SCALE else 0)).to(tl.float32)
        if FP8_U8_EMUL:
            k_s = k_s * tl.cast(256.0, tl.float32)
            v_s = v_s * tl.cast(256.0, tl.float32)
        qk_scale = tl.cast(QK_SCALE, tl.float32) * k_s

        bt_base = tl.cast(b_idx, tl.int64) * stride_btb
        k_h_off = tl.cast(hkv_idx, tl.int64) * stride_kh
        v_h_off = tl.cast(hkv_idx, tl.int64) * stride_vh

        m = tl.cast(-float("inf"), tl.float32)
        denom = tl.cast(0.0, tl.float32)
        acc = tl.zeros((D,), dtype=tl.float32)

        for blk_i in range(blk_start, blk_end):
            phys_blk = tl.load(Block_table + bt_base + blk_i * stride_bts)
            tok_offs = blk_i * BLOCK_SIZE + offs_s
            tok_valid = (tok_offs >= win_start) & (tok_offs < seq_len) if HAS_WINDOW else (tok_offs < seq_len)

            k_ptrs = (
                K_cache
                + tl.cast(phys_blk, tl.int64) * stride_kb
                + offs_s[:, None] * stride_ks
                + k_h_off
                + ds[None, :] * stride_kd
            )
            v_ptrs = (
                V_cache
                + tl.cast(phys_blk, tl.int64) * stride_vb
                + offs_s[:, None] * stride_vs
                + v_h_off
                + ds[None, :] * stride_vd
            )
            if EVICT_KV:
                k_raw = tl.load(k_ptrs, mask=tok_valid[:, None], other=0, eviction_policy="evict_first")
                v_raw = tl.load(v_ptrs, mask=tok_valid[:, None], other=0, eviction_policy="evict_first")
            else:
                k_raw = tl.load(k_ptrs, mask=tok_valid[:, None], other=0)
                v_raw = tl.load(v_ptrs, mask=tok_valid[:, None], other=0)
            k_tile = (fp8_e4m3fn_u8_to_fp16_prescaled(k_raw) if FP8_U8_EMUL else k_raw).to(tl.float32)
            v_tile = (fp8_e4m3fn_u8_to_fp16_prescaled(v_raw) if FP8_U8_EMUL else v_raw).to(tl.float32)

            scores = tl.sum(k_tile * q[None, :], axis=1) * qk_scale
            scores = tl.where(tok_valid, scores, -float("inf"))

            block_max = tl.max(scores, axis=0)
            new_m = tl.maximum(m, block_max)
            ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.math.exp2(scores - ref_m)
            alpha = tl.math.exp2(m - ref_m)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            denom = denom * alpha + tl.sum(p, axis=0)
            m = new_m

        has_valid = denom > 0.0
        one = tl.cast(1.0, tl.float32)
        inv_denom = tl.where(has_valid, one / tl.where(has_valid, denom, one), 0.0)
        o_norm = acc * (inv_denom * v_s)
        if WRITE_DIRECT:
            o_base = tl.cast(b_idx, tl.int64) * stride_ob + tl.cast(hq_idx, tl.int64) * stride_oh
            tl.store(Out_direct + o_base + ds * stride_od, o_norm)
        else:
            lse = tl.where(
                has_valid,
                m + tl.math.log2(tl.where(has_valid, denom, one)),
                tl.cast(-float("inf"), tl.float32),
            )
            tl.store(O_part + part_idx * D + ds, o_norm)
            tl.store(Lse_part + part_idx, lse)


@triton.jit
def _decode_splitkv_reduce(
    O_part,
    Lse_part,
    Out,
    H,
    stride_ob,
    stride_oh,
    stride_od,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLIT_PAD: tl.constexpr,
    USE_APPROX_FDIV: tl.constexpr,
):
    """Single-shot 2D vectorized Stage-2 Split-KV reduce (coalesced LDG.128, zero atomic_add)."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128) or (D == 256))
    tl.static_assert(NUM_SPLITS >= 1)
    tl.static_assert(SPLIT_PAD >= NUM_SPLITS)
    tl.assume(H > 0)
    tl.assume(stride_od == 1)

    bh = tl.program_id(0)
    b_idx = bh // H
    h_idx = bh % H

    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    offs_s = tl.arange(0, SPLIT_PAD)
    mask_s = offs_s < NUM_SPLITS
    part_base = tl.cast(bh, tl.int64) * NUM_SPLITS

    lse_all = tl.load(Lse_part + part_base + offs_s, mask=mask_s, other=-float("inf"))
    o_all = tl.load(
        O_part + (part_base + offs_s[:, None]) * D + ds[None, :],
        mask=mask_s[:, None],
        other=0.0,
    )

    m = tl.max(lse_all, axis=0)
    ref_m = tl.where(m == -float("inf"), 0.0, m)
    valid_lse = mask_s & (lse_all != -float("inf"))
    w = tl.where(valid_lse, tl.math.exp2(lse_all - ref_m), 0.0)
    denom = tl.sum(w, axis=0)
    acc = tl.sum(o_all * w[:, None], axis=0)

    one = tl.cast(1.0, tl.float32)
    safe_denom = tl.where(denom > 0.0, denom, one)
    if USE_APPROX_FDIV:
        inv_denom = tl.where(denom > 0.0, tl.fdiv(one, safe_denom, approx=True), 0.0)
    else:
        inv_denom = tl.where(denom > 0.0, one / safe_denom, 0.0)
    result = acc * inv_denom
    o_base = tl.cast(b_idx, tl.int64) * stride_ob + tl.cast(h_idx, tl.int64) * stride_oh
    tl.store(Out + o_base + ds * stride_od, result)


def gqa_paged_decode(
    q,
    k_cache,
    v_cache,
    block_table,
    seq_lens,
    *,
    k_scale=None,
    v_scale=None,
    scale=None,
    split_kv="auto",
    window_size=None,
    use_approx_fdiv=None,
    out=None,
):
    """Run Head-Grouped Tensor Core GQA Paged + Split-KV Decode (FP16/BF16 & FP8 KV cache).

    Args:
        q: ``[B, H_q, 1, D]`` or ``[B, H_q, D]`` FP16/BF16 query tensor.
        k_cache: ``[num_blocks, block_size, H_kv, D]`` FP16/BF16 or ``float8_e4m3fn``.
        v_cache: ``[num_blocks, block_size, H_kv, D]`` matching ``k_cache``.
        block_table: ``[B, max_blocks_per_seq]`` int32 physical block indices.
        seq_lens: ``[B]`` int32 active KV lengths per batch item.
        k_scale: Optional FP32 scalar/``[1]``/``[H_kv]`` dequant scale for ``k_cache``.
        v_scale: Optional FP32 scalar/``[1]``/``[H_kv]`` dequant scale for ``v_cache``.
        window_size: Optional positive integer sliding window size.
    """
    squeeze_q = q.ndim == 4
    if squeeze_q:
        b, h_q, n_q, d = q.shape
        if n_q != 1:
            raise ValueError(f"gqa_paged_decode expects N_q == 1 for 4D query, got {n_q}")
        q_sb, q_sh, q_sd = q.stride(0), q.stride(1), q.stride(3)
    else:
        b, h_q, d = q.shape
        q_sb, q_sh, q_sd = q.stride(0), q.stride(1), q.stride(2)
    _, block_size, h_kv, _ = k_cache.shape
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(f"block_size must be in {SUPPORTED_BLOCK_SIZES}, got {block_size}")
    if h_q % h_kv != 0:
        raise ValueError(f"num_heads ({h_q}) must be divisible by num_kv_heads ({h_kv})")
    group_size = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E

    bt = block_table if (block_table.dtype == torch.int32 and block_table.is_contiguous()) else _ensure_int32_contig(block_table)
    sl = seq_lens if (seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()) else _ensure_int32_contig(seq_lens)
    if k_scale is None:
        ks_t, k_per_head = _cached_ones_scale(q.device), False
    else:
        ks_t, k_per_head = _normalize_scale_tensor(k_scale, q.device, h_kv)
    if v_scale is None:
        vs_t, v_per_head = _cached_ones_scale(q.device), False
    else:
        vs_t, v_per_head = _normalize_scale_tensor(v_scale, q.device, h_kv)

    k_fp8_emul = needs_fp8_u8_emul(k_cache)
    v_fp8_emul = needs_fp8_u8_emul(v_cache)
    if k_fp8_emul != v_fp8_emul:
        raise ValueError(
            f"gqa_paged_decode requires matching FP8 cache dtypes, got k={k_cache.dtype}, v={v_cache.dtype}"
        )
    fp8_emul = k_fp8_emul
    kc_arg = k_cache.view(torch.uint8) if fp8_emul else k_cache
    vc_arg = v_cache.view(torch.uint8) if fp8_emul else v_cache

    has_window = window_size is not None and int(window_size) > 0
    win_int = int(window_size) if has_window else 0
    max_seq_kv = bt.shape[1] * block_size
    eff_seq_kv = min(max_seq_kv, win_int) if has_window else max_seq_kv

    use_grouped = group_size >= 2 and q.dtype in (torch.float16, torch.bfloat16)
    h_tile = 16
    num_h_tiles = (group_size + h_tile - 1) // h_tile
    base_heads = h_kv * num_h_tiles if use_grouped else h_q
    prof = device_profile(q.device)
    num_sms = prof.sm_count

    kv_bytes = 2 * b * h_kv * eff_seq_kv * d * k_cache.element_size()
    evict_kv = kv_bytes > max(32 * 1024 * 1024, int(prof.l2_cache_bytes * 0.85))
    high_batch_d64 = use_grouped and d <= 64 and block_size <= 32 and (b * base_heads) >= 32
    gqa_warps = 2 if high_batch_d64 else 4
    if prof.has_large_smem:
        gqa_stages = 3 if (d <= 128 and block_size <= 32) else 2
    else:
        gqa_stages = 2 if high_batch_d64 else (3 if (d <= 128 and block_size <= 32) else 2)
    ctas_per_sm = 3 if (d <= 64 and eff_seq_kv >= 2048) else 2

    num_splits = choose_decode_splits(
        b,
        base_heads,
        eff_seq_kv,
        block_size,
        num_sms,
        split_kv,
        ctas_per_sm=ctas_per_sm,
    )
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)

    if out is not None:
        out_ret = out
        if out.ndim == 4:
            o_sb, o_sh, o_sd = out.stride(0), out.stride(1), out.stride(3)
        else:
            o_sb, o_sh, o_sd = out.stride(0), out.stride(1), out.stride(2)
    elif squeeze_q:
        out_ret = torch.empty((b, h_q, 1, d), device=q.device, dtype=q.dtype)
        o_sb, o_sh, o_sd = h_q * d, d, 1
    else:
        out_ret = torch.empty((b, h_q, d), device=q.device, dtype=q.dtype)
        o_sb, o_sh, o_sd = h_q * d, d, 1

    write_direct = num_splits == 1
    if write_direct:
        o_part = out_ret
        lse_part = ks_t
    else:
        o_part = get_scratch_tensor("gqa_paged_o", (b * h_q, num_splits, d), q.device, torch.float32)
        lse_part = get_scratch_tensor("gqa_paged_lse", (b * h_q, num_splits), q.device, torch.float32)

    if use_grouped:
        grid1 = (b * h_kv * num_h_tiles, num_splits)
        args1 = (
            q,
            kc_arg,
            vc_arg,
            bt,
            sl,
            ks_t,
            vs_t,
            o_part,
            lse_part,
            out_ret,
            h_q,
            h_kv,
            bt.shape[1],
            q_sb,
            q_sh,
            q_sd,
            *kc_arg.stride(),
            *vc_arg.stride(),
            bt.stride(0),
            bt.stride(1),
            o_sb,
            o_sh,
            o_sd,
            qk_scale,
            win_int,
            group_size,
            h_tile,
            num_h_tiles,
            block_size,
            d,
            num_splits,
            k_per_head,
            v_per_head,
            write_direct,
            has_window,
            evict_kv,
            fp8_emul,
        )
        key1 = (
            "gqa_paged_grp_s1",
            q.dtype,
            kc_arg.dtype,
            vc_arg.dtype,
            out_ret.dtype,
            group_size,
            h_tile,
            num_h_tiles,
            block_size,
            d,
            num_splits,
            k_per_head,
            v_per_head,
            write_direct,
            has_window,
            evict_kv,
            fp8_emul,
            gqa_warps,
            gqa_stages,
        )
        if not fast_launch_cubin(
            key1,
            _gqa_paged_decode_grouped_stage1,
            grid1,
            args1,
            num_warps=gqa_warps,
            num_stages=gqa_stages,
            label="gqa-paged-decode-s1",
        ):
            c1 = _gqa_paged_decode_grouped_stage1[grid1](
                *args1, num_warps=gqa_warps, num_stages=gqa_stages
            )
            capture(c1, "gqa-paged-decode-s1")
    else:
        grid1 = (b * h_q, num_splits)
        args1 = (
            q,
            kc_arg,
            vc_arg,
            bt,
            sl,
            ks_t,
            vs_t,
            o_part,
            lse_part,
            out_ret,
            h_q,
            bt.shape[1],
            q_sb,
            q_sh,
            q_sd,
            *kc_arg.stride(),
            *vc_arg.stride(),
            bt.stride(0),
            bt.stride(1),
            o_sb,
            o_sh,
            o_sd,
            qk_scale,
            win_int,
            group_size,
            block_size,
            d,
            num_splits,
            k_per_head,
            v_per_head,
            write_direct,
            has_window,
            evict_kv,
            fp8_emul,
        )
        key1 = (
            "gqa_paged_s1",
            q.dtype,
            kc_arg.dtype,
            group_size,
            block_size,
            d,
            num_splits,
            k_per_head,
            v_per_head,
            write_direct,
            has_window,
            evict_kv,
            fp8_emul,
        )
        if not fast_launch_cubin(
            key1,
            _gqa_paged_decode_stage1,
            grid1,
            args1,
            num_warps=4,
            num_stages=2,
            label="gqa-paged-decode-s1",
        ):
            c1 = _gqa_paged_decode_stage1[grid1](*args1, num_warps=4, num_stages=2)
            capture(c1, "gqa-paged-decode-s1")

    if not write_direct:
        split_pad = triton.next_power_of_2(num_splits)
        grid2 = (b * h_q,)
        args2 = (
            o_part,
            lse_part,
            out_ret,
            h_q,
            o_sb,
            o_sh,
            o_sd,
            d,
            num_splits,
            split_pad,
            approx_fdiv,
        )
        key2 = ("decode_splitkv_red", out_ret.dtype, d, num_splits, split_pad, approx_fdiv)
        if not fast_launch_cubin(
            key2,
            _decode_splitkv_reduce,
            grid2,
            args2,
            num_warps=4,
            num_stages=2,
            label="gqa-paged-decode-s2",
        ):
            c2 = _decode_splitkv_reduce[grid2](*args2, num_warps=4, num_stages=2)
            capture(c2, "gqa-paged-decode-s2")

    return out_ret


# =============================================================================
# 2. FlashMLA-style Head-Grouped Tensor Core DeepSeek-MLA Paged Split-KV Decode
# =============================================================================


@triton.jit
def _mla_paged_decode_grouped_stage1(
    Q_nope,
    Q_rope,
    KV_latent_cache,
    K_rope_cache,
    Block_table,
    Seq_lens,
    KV_scale,
    KR_scale,
    O_part,
    Lse_part,
    Out_direct,
    H,
    MAX_BLOCKS_PER_SEQ,
    stride_qnb,
    stride_qnh,
    stride_qnd,
    stride_qrb,
    stride_qrh,
    stride_qrd,
    stride_kvb,
    stride_kvs,
    stride_kvd,
    stride_krb,
    stride_krs,
    stride_krd,
    stride_btb,
    stride_bts,
    stride_ob,
    stride_oh,
    stride_od,
    QK_SCALE,
    H_TILE: tl.constexpr,
    NUM_H_TILES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    D_C: tl.constexpr,
    D_R: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    WRITE_DIRECT: tl.constexpr,
    KV_FP8_EMUL: tl.constexpr = False,
    KR_FP8_EMUL: tl.constexpr = False,
):
    """FlashMLA Head-Grouped Tensor Core Split-KV Decode (16x KV reuse, FP16/BF16 & FP8)."""
    tl.static_assert((D_C == 32) or (D_C == 64) or (D_C == 128) or (D_C == 256))
    tl.static_assert((D_R == 32) or (D_R == 64))
    tl.static_assert((BLOCK_SIZE == 16) or (BLOCK_SIZE == 32) or (BLOCK_SIZE == 64))
    tl.static_assert(H_TILE == 16)
    tl.static_assert(NUM_SPLITS >= 1)
    tl.assume(H > 0)
    tl.assume(MAX_BLOCKS_PER_SEQ > 0)
    tl.assume(stride_qnd == 1)
    tl.assume(stride_qrd == 1)
    tl.assume(stride_kvd == 1)
    tl.assume(stride_krd == 1)
    tl.assume(stride_od == 1)

    pid0 = tl.program_id(0)
    split_id = tl.program_id(1)
    b_idx = pid0 // NUM_H_TILES
    ht_idx = pid0 % NUM_H_TILES

    h_offs = ht_idx * H_TILE + tl.arange(0, H_TILE)
    h_valid = h_offs < H

    raw_seq_len = tl.load(Seq_lens + b_idx)
    seq_len = tl.maximum(0, tl.minimum(raw_seq_len, MAX_BLOCKS_PER_SEQ * BLOCK_SIZE))
    num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    blk_start = split_id * blocks_per_split
    blk_end = tl.minimum(num_blocks, blk_start + blocks_per_split)

    dc = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_C), D_C), D_C)
    dr = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_R), D_R), D_R)
    offs_s = tl.arange(0, BLOCK_SIZE)
    bh_offs = tl.cast(b_idx, tl.int64) * H + tl.cast(h_offs, tl.int64)
    part_idx = bh_offs * NUM_SPLITS + split_id

    if blk_start >= blk_end:
        if WRITE_DIRECT:
            o_ptrs = (
                Out_direct
                + tl.cast(b_idx, tl.int64) * stride_ob
                + tl.cast(h_offs[:, None], tl.int64) * stride_oh
                + dc[None, :] * stride_od
            )
            tl.store(o_ptrs, tl.zeros((H_TILE, D_C), dtype=tl.float32), mask=h_valid[:, None])
        else:
            tl.store(
                O_part + part_idx[:, None] * D_C + dc[None, :],
                tl.zeros((H_TILE, D_C), dtype=tl.float32),
                mask=h_valid[:, None],
            )
            tl.store(
                Lse_part + part_idx,
                tl.full((H_TILE,), -float("inf"), dtype=tl.float32),
                mask=h_valid,
            )
    else:
        qn_ptrs = (
            Q_nope
            + tl.cast(b_idx, tl.int64) * stride_qnb
            + tl.cast(h_offs[:, None], tl.int64) * stride_qnh
            + dc[None, :] * stride_qnd
        )
        qr_ptrs = (
            Q_rope
            + tl.cast(b_idx, tl.int64) * stride_qrb
            + tl.cast(h_offs[:, None], tl.int64) * stride_qrh
            + dr[None, :] * stride_qrd
        )
        q_nope = tl.load(qn_ptrs, mask=h_valid[:, None], other=0.0)
        q_rope = tl.load(qr_ptrs, mask=h_valid[:, None], other=0.0)

        kv_s = tl.load(KV_scale).to(tl.float32)
        kr_s = tl.load(KR_scale).to(tl.float32)
        qk_scale = tl.cast(QK_SCALE, tl.float32)
        qk_nope_scale = qk_scale * kv_s
        qk_rope_scale = qk_scale * kr_s
        bt_base = tl.cast(b_idx, tl.int64) * stride_btb

        m = tl.full((H_TILE,), -float("inf"), dtype=tl.float32)
        denom = tl.zeros((H_TILE,), dtype=tl.float32)
        acc = tl.zeros((H_TILE, D_C), dtype=tl.float32)

        full_end = tl.minimum(blk_end, seq_len // BLOCK_SIZE)

        # 1. Unmasked interior blocks (16x KV reuse on Tensor Cores)
        for blk_i in range(blk_start, full_end):
            phys_blk = tl.load(Block_table + bt_base + blk_i * stride_bts)
            kv_ptrs = (
                KV_latent_cache
                + tl.cast(phys_blk, tl.int64) * stride_kvb
                + offs_s[:, None] * stride_kvs
                + dc[None, :] * stride_kvd
            )
            kr_ptrs = (
                K_rope_cache
                + tl.cast(phys_blk, tl.int64) * stride_krb
                + offs_s[:, None] * stride_krs
                + dr[None, :] * stride_krd
            )
            c_kv_raw = tl.load(kv_ptrs, eviction_policy="evict_first")
            k_r_raw = tl.load(kr_ptrs, eviction_policy="evict_first")
            c_kv = (fp8_e4m3fn_u8_to_fp16(c_kv_raw) if KV_FP8_EMUL else c_kv_raw).to(q_nope.dtype)
            k_r = (fp8_e4m3fn_u8_to_fp16(k_r_raw) if KR_FP8_EMUL else k_r_raw).to(q_rope.dtype)

            scores = tl.dot(q_nope, tl.trans(c_kv)) * qk_nope_scale
            scores += tl.dot(q_rope, tl.trans(k_r)) * qk_rope_scale

            block_max = tl.max(scores, axis=1)
            new_m = tl.maximum(m, block_max)
            p = tl.math.exp2(scores - new_m[:, None])
            alpha = tl.math.exp2(m - new_m)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q_nope.dtype), c_kv, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

        # 2. Tail block
        for blk_i in range(tl.maximum(blk_start, full_end), blk_end):
            phys_blk = tl.load(Block_table + bt_base + blk_i * stride_bts)
            tok_offs = blk_i * BLOCK_SIZE + offs_s
            tok_valid = tok_offs < seq_len
            kv_ptrs = (
                KV_latent_cache
                + tl.cast(phys_blk, tl.int64) * stride_kvb
                + offs_s[:, None] * stride_kvs
                + dc[None, :] * stride_kvd
            )
            kr_ptrs = (
                K_rope_cache
                + tl.cast(phys_blk, tl.int64) * stride_krb
                + offs_s[:, None] * stride_krs
                + dr[None, :] * stride_krd
            )
            c_kv_raw = tl.load(kv_ptrs, mask=tok_valid[:, None], other=0, eviction_policy="evict_first")
            k_r_raw = tl.load(kr_ptrs, mask=tok_valid[:, None], other=0, eviction_policy="evict_first")
            c_kv = (fp8_e4m3fn_u8_to_fp16(c_kv_raw) if KV_FP8_EMUL else c_kv_raw).to(q_nope.dtype)
            k_r = (fp8_e4m3fn_u8_to_fp16(k_r_raw) if KR_FP8_EMUL else k_r_raw).to(q_rope.dtype)

            scores = tl.dot(q_nope, tl.trans(c_kv)) * qk_nope_scale
            scores += tl.dot(q_rope, tl.trans(k_r)) * qk_rope_scale
            scores = tl.where(tok_valid[None, :], scores, -float("inf"))

            block_max = tl.max(scores, axis=1)
            new_m = tl.maximum(m, block_max)
            ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.math.exp2(scores - ref_m[:, None])
            alpha = tl.math.exp2(m - ref_m)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q_nope.dtype), c_kv, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

        has_valid = denom > 0.0
        one = tl.cast(1.0, tl.float32)
        inv_denom = tl.where(has_valid, one / tl.where(has_valid, denom, one), 0.0)
        o_norm = acc * (inv_denom * kv_s)[:, None]
        if WRITE_DIRECT:
            o_ptrs = (
                Out_direct
                + tl.cast(b_idx, tl.int64) * stride_ob
                + tl.cast(h_offs[:, None], tl.int64) * stride_oh
                + dc[None, :] * stride_od
            )
            tl.store(o_ptrs, o_norm, mask=h_valid[:, None])
        else:
            lse = tl.where(
                has_valid,
                m + tl.math.log2(tl.where(has_valid, denom, one)),
                tl.cast(-float("inf"), tl.float32),
            )
            tl.store(O_part + part_idx[:, None] * D_C + dc[None, :], o_norm, mask=h_valid[:, None])
            tl.store(Lse_part + part_idx, lse, mask=h_valid)


def mla_paged_decode(
    q_nope,
    q_rope,
    kv_latent_cache,
    k_rope_cache,
    block_table,
    seq_lens,
    *,
    kv_scale=None,
    k_rope_scale=None,
    scale=None,
    split_kv="auto",
    use_approx_fdiv=None,
    out=None,
):
    """Run FlashMLA Head-Grouped Tensor Core Paged Split-KV Decode (FP16/BF16 & FP8 cache)."""
    squeeze_q = q_nope.ndim == 4
    if squeeze_q and q_nope.shape[2] != 1:
        raise ValueError(f"mla_paged_decode expects N_q == 1 for 4D q_nope, got {q_nope.shape[2]}")
    if q_rope.ndim == 4 and q_rope.shape[2] != 1:
        raise ValueError(f"mla_paged_decode expects N_q == 1 for 4D q_rope, got {q_rope.shape[2]}")
    qn_3d = q_nope.squeeze(2) if squeeze_q else q_nope
    qr_3d = q_rope.squeeze(2) if q_rope.ndim == 4 else q_rope
    b, h, d_c = qn_3d.shape
    d_r = qr_3d.shape[-1]
    _, block_size, _ = kv_latent_cache.shape
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(f"block_size must be in {SUPPORTED_BLOCK_SIZES}, got {block_size}")
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E

    bt = _ensure_int32_contig(block_table)
    sl = _ensure_int32_contig(seq_lens)
    kvs_t, _ = _normalize_scale_tensor(kv_scale, q_nope.device, 1)
    krs_t, _ = _normalize_scale_tensor(k_rope_scale, q_nope.device, 1)

    h_tile = 16
    num_h_tiles = (h + h_tile - 1) // h_tile
    max_seq_kv = bt.shape[1] * block_size
    num_splits = choose_decode_splits(
        b, num_h_tiles, max_seq_kv, block_size, device_sm_count(q_nope.device), split_kv
    )
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)

    if out is not None:
        out_3d = out.squeeze(2) if (out.ndim == 4 and squeeze_q) else out
    else:
        out_3d = torch.empty((b, h, d_c), device=q_nope.device, dtype=q_nope.dtype)

    write_direct = num_splits == 1
    if write_direct:
        o_part = out_3d
        lse_part = kvs_t
    else:
        o_part = get_scratch_tensor("mla_paged_o", (b * h, num_splits, d_c), q_nope.device, torch.float32)
        lse_part = get_scratch_tensor("mla_paged_lse", (b * h, num_splits), q_nope.device, torch.float32)

    kv_fp8_emul = needs_fp8_u8_emul(kv_latent_cache)
    kr_fp8_emul = needs_fp8_u8_emul(k_rope_cache)
    kv_arg = kv_latent_cache.view(torch.uint8) if kv_fp8_emul else kv_latent_cache
    kr_arg = k_rope_cache.view(torch.uint8) if kr_fp8_emul else k_rope_cache

    stages = 1 if (d_c == 256 and block_size == 64) else 2
    grid1 = (b * num_h_tiles, num_splits)
    args1 = (
        qn_3d,
        qr_3d,
        kv_arg,
        kr_arg,
        bt,
        sl,
        kvs_t,
        krs_t,
        o_part,
        lse_part,
        out_3d,
        h,
        bt.shape[1],
        qn_3d.stride(0),
        qn_3d.stride(1),
        qn_3d.stride(2),
        qr_3d.stride(0),
        qr_3d.stride(1),
        qr_3d.stride(2),
        *kv_arg.stride(),
        *kr_arg.stride(),
        bt.stride(0),
        bt.stride(1),
        out_3d.stride(0),
        out_3d.stride(1),
        out_3d.stride(2),
        qk_scale,
        h_tile,
        num_h_tiles,
        block_size,
        d_c,
        d_r,
        num_splits,
        write_direct,
        kv_fp8_emul,
        kr_fp8_emul,
    )
    key1 = (
        "mla_paged_grp_s1",
        qn_3d.dtype,
        qr_3d.dtype,
        kv_arg.dtype,
        kr_arg.dtype,
        out_3d.dtype,
        h_tile,
        num_h_tiles,
        block_size,
        d_c,
        d_r,
        num_splits,
        write_direct,
        kv_fp8_emul,
        kr_fp8_emul,
    )
    if not fast_launch_cubin(
        key1,
        _mla_paged_decode_grouped_stage1,
        grid1,
        args1,
        num_warps=4,
        num_stages=stages,
        label="mla-paged-decode-s1",
    ):
        c1 = _mla_paged_decode_grouped_stage1[grid1](*args1, num_warps=4, num_stages=stages)
        capture(c1, "mla-paged-decode-s1")

    if not write_direct:
        split_pad = triton.next_power_of_2(num_splits)
        grid2 = (b * h,)
        args2 = (
            o_part,
            lse_part,
            out_3d,
            h,
            out_3d.stride(0),
            out_3d.stride(1),
            out_3d.stride(2),
            d_c,
            num_splits,
            split_pad,
            approx_fdiv,
        )
        key2 = ("decode_splitkv_red", out_3d.dtype, d_c, num_splits, split_pad, approx_fdiv)
        if not fast_launch_cubin(
            key2,
            _decode_splitkv_reduce,
            grid2,
            args2,
            num_warps=4,
            num_stages=2,
            label="mla-paged-decode-s2",
        ):
            c2 = _decode_splitkv_reduce[grid2](*args2, num_warps=4, num_stages=2)
            capture(c2, "mla-paged-decode-s2")

    return out_3d.unsqueeze(2) if (squeeze_q and out is None) else (out if out is not None else out_3d)


# =============================================================================
# 3. Fused Paged KV Cache Writer (reshape_and_cache_paged, FP16/BF16 & FP8)
# =============================================================================


@triton.jit
def _reshape_and_cache_paged_kernel(
    K_in,
    V_in,
    K_cache,
    V_cache,
    Slot_mapping,
    K_inv_scale,
    V_inv_scale,
    H_KV,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_ckb,
    stride_cks,
    stride_ckh,
    stride_ckd,
    stride_cvb,
    stride_cvs,
    stride_cvh,
    stride_cvd,
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    K_PER_HEAD_SCALE: tl.constexpr,
    V_PER_HEAD_SCALE: tl.constexpr,
    FP8_U8_EMUL: tl.constexpr = False,
):
    """Scatter [T, H_kv, D] K/V tokens into paged [num_blocks, block_size, H_kv, D] cache."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert((BLOCK_SIZE == 16) or (BLOCK_SIZE == 32) or (BLOCK_SIZE == 64))
    tl.assume(H_KV > 0)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vd == 1)
    tl.assume(stride_ckd == 1)
    tl.assume(stride_cvd == 1)

    tok = tl.program_id(0)
    hkv = tl.program_id(1)
    slot = tl.load(Slot_mapping + tok)
    if slot >= 0:
        phys_blk = slot // BLOCK_SIZE
        blk_off = slot % BLOCK_SIZE
        ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)

        k_val = tl.load(K_in + tl.cast(tok, tl.int64) * stride_kt + tl.cast(hkv, tl.int64) * stride_kh + ds)
        v_val = tl.load(V_in + tl.cast(tok, tl.int64) * stride_vt + tl.cast(hkv, tl.int64) * stride_vh + ds)

        if QUANT_FP8:
            k_is = tl.load(K_inv_scale + (hkv if K_PER_HEAD_SCALE else 0)).to(tl.float32)
            v_is = tl.load(V_inv_scale + (hkv if V_PER_HEAD_SCALE else 0)).to(tl.float32)
            fp8_lim = tl.cast(448.0, tl.float32)
            k_q = tl.clamp(k_val.to(tl.float32) * k_is, -fp8_lim, fp8_lim)
            v_q = tl.clamp(v_val.to(tl.float32) * v_is, -fp8_lim, fp8_lim)
            k_dst = (
                K_cache
                + tl.cast(phys_blk, tl.int64) * stride_ckb
                + tl.cast(blk_off, tl.int64) * stride_cks
                + tl.cast(hkv, tl.int64) * stride_ckh
                + ds
            )
            v_dst = (
                V_cache
                + tl.cast(phys_blk, tl.int64) * stride_cvb
                + tl.cast(blk_off, tl.int64) * stride_cvs
                + tl.cast(hkv, tl.int64) * stride_cvh
                + ds
            )
            if FP8_U8_EMUL:
                tl.store(k_dst, fp32_to_fp8_e4m3fn_u8(k_q))
                tl.store(v_dst, fp32_to_fp8_e4m3fn_u8(v_q))
            else:
                tl.store(k_dst, k_q.to(K_cache.dtype.element_ty))
                tl.store(v_dst, v_q.to(V_cache.dtype.element_ty))
        else:
            k_dst = (
                K_cache
                + tl.cast(phys_blk, tl.int64) * stride_ckb
                + tl.cast(blk_off, tl.int64) * stride_cks
                + tl.cast(hkv, tl.int64) * stride_ckh
                + ds
            )
            v_dst = (
                V_cache
                + tl.cast(phys_blk, tl.int64) * stride_cvb
                + tl.cast(blk_off, tl.int64) * stride_cvs
                + tl.cast(hkv, tl.int64) * stride_cvh
                + ds
            )
            tl.store(k_dst, k_val)
            tl.store(v_dst, v_val)


def reshape_and_cache_paged(
    k,
    v,
    k_cache,
    v_cache,
    slot_mapping,
    *,
    k_scale=None,
    v_scale=None,
):
    """Write ``[T, H_kv, D]`` K/V tokens into paged ``[num_blocks, block_size, H_kv, D]`` caches.

    Supports both FP16/BF16 caches and online FP8 (``float8_e4m3fn``) quantization when
    ``k_cache.dtype == torch.float8_e4m3fn``. Negative entries in ``slot_mapping`` are skipped.
    """
    t, h_kv, d = k.shape
    block_size = k_cache.shape[1]
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(f"block_size must be in {SUPPORTED_BLOCK_SIZES}, got {block_size}")
    sm = _ensure_int32_contig(slot_mapping.reshape(-1))
    quant_fp8 = hasattr(torch, "float8_e4m3fn") and k_cache.dtype == torch.float8_e4m3fn
    if k_cache.dtype != v_cache.dtype:
        raise ValueError(
            f"reshape_and_cache_paged requires matching cache dtypes, got k={k_cache.dtype}, v={v_cache.dtype}"
        )
    if quant_fp8:
        ks_t, k_ph = _normalize_scale_tensor(k_scale, k.device, h_kv)
        vs_t, v_ph = _normalize_scale_tensor(v_scale, k.device, h_kv)
        k_inv = (1.0 / ks_t).contiguous()
        v_inv = (1.0 / vs_t).contiguous()
    else:
        k_inv = _cached_ones_scale(k.device)
        v_inv = k_inv
        k_ph = False
        v_ph = False

    fp8_emul = quant_fp8 and needs_fp8_u8_emul(k_cache)
    kc_arg = k_cache.view(torch.uint8) if fp8_emul else k_cache
    vc_arg = v_cache.view(torch.uint8) if fp8_emul else v_cache

    grid = (t, h_kv)
    args = (
        k,
        v,
        kc_arg,
        vc_arg,
        sm,
        k_inv,
        v_inv,
        h_kv,
        *k.stride(),
        *v.stride(),
        *kc_arg.stride(),
        *vc_arg.stride(),
        block_size,
        d,
        quant_fp8,
        k_ph,
        v_ph,
        fp8_emul,
    )
    key = (
        "reshape_cache_paged",
        k.dtype,
        v.dtype,
        kc_arg.dtype,
        vc_arg.dtype,
        block_size,
        d,
        quant_fp8,
        k_ph,
        v_ph,
        fp8_emul,
    )
    if not fast_launch_cubin(
        key, _reshape_and_cache_paged_kernel, grid, args, num_warps=2, num_stages=2, label="reshape-cache"
    ):
        c = _reshape_and_cache_paged_kernel[grid](*args, num_warps=2, num_stages=2)
        capture(c, "reshape-and-cache-paged")


def bind_reshape_and_cache_paged_fixed_out(
    k,
    v,
    k_cache,
    v_cache,
    slot_mapping_i32,
    *,
    k_inv_scale=None,
    v_inv_scale=None,
):
    """Pre-bind ``reshape_and_cache_paged`` for C++ CubinSequence (``slot_mapping_i32`` ptr updated in-place)."""
    t, h_kv, d = k.shape
    block_size = k_cache.shape[1]
    quant_fp8 = hasattr(torch, "float8_e4m3fn") and k_cache.dtype == torch.float8_e4m3fn
    if quant_fp8:
        k_inv = _cached_ones_scale(k.device) if k_inv_scale is None else k_inv_scale
        v_inv = _cached_ones_scale(k.device) if v_inv_scale is None else v_inv_scale
        k_ph = k_inv.numel() == h_kv and h_kv > 1
        v_ph = v_inv.numel() == h_kv and h_kv > 1
    else:
        k_inv = _cached_ones_scale(k.device)
        v_inv = k_inv
        k_ph = False
        v_ph = False

    fp8_emul = quant_fp8 and needs_fp8_u8_emul(k_cache)
    kc_arg = k_cache.view(torch.uint8) if fp8_emul else k_cache
    vc_arg = v_cache.view(torch.uint8) if fp8_emul else v_cache
    return bind_compiled_kernel(
        _reshape_and_cache_paged_kernel,
        (t, h_kv),
        (
            k,
            v,
            kc_arg,
            vc_arg,
            slot_mapping_i32,
            k_inv,
            v_inv,
            h_kv,
            *k.stride(),
            *v.stride(),
            *kc_arg.stride(),
            *vc_arg.stride(),
            block_size,
            d,
            quant_fp8,
            k_ph,
            v_ph,
            fp8_emul,
        ),
        num_warps=2,
        num_stages=2,
        label="reshape-cache-paged-fixed",
        out_index=None,
    )


def bind_gqa_paged_decode_fixed_out(
    q,
    k_cache,
    v_cache,
    block_table,
    seq_lens_i32,
    out,
    *,
    k_scale=None,
    v_scale=None,
    scale=None,
    num_splits=16,
    o_part=None,
    lse_part=None,
):
    """Pre-bind Head-Grouped TC GQA Paged + Split-KV Decode (FP16/BF16 & FP8) for C++ CubinSequence."""
    b, h_q, d = q.shape[0], q.shape[1], q.shape[-1]
    q_sb, q_sh, q_sd = (q.stride(0), q.stride(1), q.stride(3)) if q.ndim == 4 else q.stride()
    o_sb, o_sh, o_sd = (out.stride(0), out.stride(1), out.stride(3)) if out.ndim == 4 else out.stride()
    _, block_size, h_kv, _ = k_cache.shape
    group_size = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E

    bt = block_table if (block_table.dtype == torch.int32 and block_table.is_contiguous()) else _ensure_int32_contig(block_table)
    if k_scale is None:
        ks_t, k_per_head = _cached_ones_scale(q.device), False
    else:
        ks_t, k_per_head = _normalize_scale_tensor(k_scale, q.device, h_kv)
    if v_scale is None:
        vs_t, v_per_head = _cached_ones_scale(q.device), False
    else:
        vs_t, v_per_head = _normalize_scale_tensor(v_scale, q.device, h_kv)

    fp8_emul = needs_fp8_u8_emul(k_cache)
    kc_arg = k_cache.view(torch.uint8) if fp8_emul else k_cache
    vc_arg = v_cache.view(torch.uint8) if fp8_emul else v_cache

    h_tile = 16
    num_h_tiles = (group_size + h_tile - 1) // h_tile
    ns = max(1, min(int(num_splits), 32))
    write_direct = ns == 1
    prof = device_profile(q.device)
    gqa_stages = 3 if (d <= 128 and block_size <= 32) else 2
    evict_kv = False
    approx_fdiv = has_approx_fdiv()

    keepalive = [bt, ks_t, vs_t, kc_arg, vc_arg]
    if write_direct:
        op, lp = out, ks_t
    else:
        op = torch.empty((b * h_q, ns, d), device=q.device, dtype=torch.float32) if o_part is None else o_part
        lp = torch.empty((b * h_q, ns), device=q.device, dtype=torch.float32) if lse_part is None else lse_part
        keepalive.extend([op, lp])

    k_s1 = bind_compiled_kernel(
        _gqa_paged_decode_grouped_stage1,
        (b * h_kv * num_h_tiles, ns),
        (
            q,
            kc_arg,
            vc_arg,
            bt,
            seq_lens_i32,
            ks_t,
            vs_t,
            op,
            lp,
            out,
            h_q,
            h_kv,
            bt.shape[1],
            q_sb,
            q_sh,
            q_sd,
            *kc_arg.stride(),
            *vc_arg.stride(),
            bt.stride(0),
            bt.stride(1),
            o_sb,
            o_sh,
            o_sd,
            qk_scale,
            0,
            group_size,
            h_tile,
            num_h_tiles,
            block_size,
            d,
            ns,
            k_per_head,
            v_per_head,
            write_direct,
            False,
            evict_kv,
            fp8_emul,
        ),
        num_warps=4,
        num_stages=gqa_stages if prof.has_large_smem else 2,
        label="gqa-paged-decode-s1-fixed",
        out_index=None,
    )
    if write_direct:
        return [k_s1], keepalive
    split_pad = triton.next_power_of_2(ns)
    k_s2 = bind_compiled_kernel(
        _decode_splitkv_reduce,
        (b * h_q,),
        (
            op,
            lp,
            out,
            h_q,
            o_sb,
            o_sh,
            o_sd,
            d,
            ns,
            split_pad,
            approx_fdiv,
        ),
        num_warps=4,
        num_stages=2,
        label="gqa-paged-decode-s2-fixed",
        out_index=None,
    )
    return [k_s1, k_s2], keepalive


# =============================================================================
# 4. Variable-Length Ragged (cu_seqlens) Prefill (+ Sliding Window) for GQA & MLA
# =============================================================================


@triton.jit
def _gqa_ragged_prefill(
    Q,
    K,
    V,
    Out,
    Cu_seqlens_q,
    Cu_seqlens_k,
    H_Q,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_ot,
    stride_oh,
    stride_od,
    QK_SCALE,
    WINDOW_SIZE,
    GROUP_SIZE: tl.constexpr,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    USE_APPROX_FDIV: tl.constexpr,
    PRESCALE_Q: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
):
    """Variable-length Ragged GQA Prefill over packed [total_tokens, H, D] buffers."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert(GROUP_SIZE >= 1)
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.assume(H_Q > 0)
    tl.assume(stride_qd == 1)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vd == 1)
    tl.assume(stride_od == 1)

    block_m = tl.program_id(0)
    bh_q = tl.program_id(1)
    b_idx = bh_q // H_Q
    hq_idx = bh_q % H_Q
    hkv_idx = hq_idx // GROUP_SIZE

    q_start = tl.load(Cu_seqlens_q + b_idx)
    q_end = tl.load(Cu_seqlens_q + b_idx + 1)
    k_start = tl.load(Cu_seqlens_k + b_idx)
    k_end = tl.load(Cu_seqlens_k + b_idx + 1)
    n_q = q_end - q_start
    n_kv = k_end - k_start
    row_start = block_m * BM

    if row_start < n_q:
        rows = row_start + tl.arange(0, BM)
        cols = tl.arange(0, BN)
        ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
        row_mask = rows < n_q

        q_h_off = tl.cast(hq_idx, tl.int64) * stride_qh
        k_h_off = tl.cast(hkv_idx, tl.int64) * stride_kh
        v_h_off = tl.cast(hkv_idx, tl.int64) * stride_vh
        o_h_off = tl.cast(hq_idx, tl.int64) * stride_oh
        qk_scale = tl.cast(QK_SCALE, tl.float32)

        q_tok = tl.cast(q_start + rows, tl.int64)
        q = tl.load(
            Q + q_tok[:, None] * stride_qt + q_h_off + ds[None, :] * stride_qd,
            mask=row_mask[:, None],
            other=0.0,
        )
        if PRESCALE_Q:
            q_work = (q.to(tl.float32) * qk_scale).to(q.dtype)
        else:
            q_work = q

        m = tl.full((BM,), -float("inf"), tl.float32)
        denom = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, D), tl.float32)

        causal_offset = n_kv - n_q
        if CAUSAL:
            stop = tl.minimum(n_kv, row_start + BM + causal_offset)
            total_blocks = tl.cdiv(tl.maximum(0, stop), BN)
            right_full_end = tl.maximum(0, (row_start + causal_offset) // BN)
        else:
            total_blocks = tl.cdiv(n_kv, BN)
            right_full_end = n_kv // BN

        if HAS_WINDOW:
            win_min_key = tl.maximum(0, row_start + causal_offset - WINDOW_SIZE + 1)
            start_block = win_min_key // BN
            left_full_start = tl.cdiv(tl.maximum(0, row_start + BM - 1 + causal_offset - WINDOW_SIZE + 1), BN)
            full_start = tl.minimum(total_blocks, left_full_start)
            full_end = tl.maximum(full_start, tl.minimum(total_blocks, right_full_end))
        else:
            start_block = 0
            full_start = 0
            full_end = right_full_end

        # 1. Left window-edge masked blocks (only when HAS_WINDOW)
        if HAS_WINDOW:
            for j in range(start_block, full_start):
                keys = j * BN + cols
                key_valid = keys < n_kv
                k_tok = tl.cast(k_start + keys, tl.int64)
                k_row = tl.load(
                    K + k_tok[:, None] * stride_kt + k_h_off + ds[None, :] * stride_kd,
                    mask=key_valid[:, None],
                    other=0.0,
                )
                v_row = tl.load(
                    V + k_tok[:, None] * stride_vt + v_h_off + ds[None, :] * stride_vd,
                    mask=key_valid[:, None],
                    other=0.0,
                )
                scores = tl.dot(q_work, tl.trans(k_row))
                if not PRESCALE_Q:
                    scores = scores * qk_scale
                valid = key_valid[None, :] & (keys[None, :] > (rows[:, None] + causal_offset - WINDOW_SIZE))
                if CAUSAL:
                    valid = valid & (keys[None, :] <= (rows[:, None] + causal_offset))
                scores = tl.where(valid, scores, -float("inf"))
                new_m = tl.maximum(m, tl.max(scores, axis=1))
                ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
                p = tl.math.exp2(scores - ref_m[:, None])
                alpha = tl.math.exp2(m - ref_m)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(q.dtype), v_row, acc)
                denom = denom * alpha + tl.sum(p, axis=1)
                m = new_m

        # 2. Unmasked interior blocks
        for j in range(full_start, full_end):
            keys = j * BN + cols
            k_tok = tl.cast(k_start + keys, tl.int64)
            k_row = tl.load(K + k_tok[:, None] * stride_kt + k_h_off + ds[None, :] * stride_kd)
            v_row = tl.load(V + k_tok[:, None] * stride_vt + v_h_off + ds[None, :] * stride_vd)
            scores = tl.dot(q_work, tl.trans(k_row))
            if not PRESCALE_Q:
                scores = scores * qk_scale
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            p = tl.math.exp2(scores - new_m[:, None])
            alpha = tl.math.exp2(m - new_m)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q.dtype), v_row, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

        # 3. Diagonal / tail blocks
        for j in range(full_end, total_blocks):
            keys = j * BN + cols
            key_valid = keys < n_kv
            k_tok = tl.cast(k_start + keys, tl.int64)
            k_row = tl.load(
                K + k_tok[:, None] * stride_kt + k_h_off + ds[None, :] * stride_kd,
                mask=key_valid[:, None],
                other=0.0,
            )
            v_row = tl.load(
                V + k_tok[:, None] * stride_vt + v_h_off + ds[None, :] * stride_vd,
                mask=key_valid[:, None],
                other=0.0,
            )
            scores = tl.dot(q_work, tl.trans(k_row))
            if not PRESCALE_Q:
                scores = scores * qk_scale
            valid = key_valid[None, :]
            if CAUSAL:
                valid = valid & (keys[None, :] <= (rows[:, None] + causal_offset))
            if HAS_WINDOW:
                valid = valid & (keys[None, :] > (rows[:, None] + causal_offset - WINDOW_SIZE))
            scores = tl.where(valid, scores, -float("inf"))
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.math.exp2(scores - ref_m[:, None])
            alpha = tl.math.exp2(m - ref_m)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q.dtype), v_row, acc)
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
            Out + q_tok[:, None] * stride_ot + o_h_off + ds[None, :] * stride_od,
            result,
            mask=row_mask[:, None],
        )


def _default_ragged_gqa_cfg(max_seqlen_q, d):
    if d == 128 and max_seqlen_q >= 256:
        return {"bm": 128, "bn": 64, "warps": 8, "stages": 2}
    if max_seqlen_q >= 128:
        return {"bm": 64, "bn": 64, "warps": 4, "stages": 2}
    return {"bm": 64, "bn": 32, "warps": 4, "stages": 2}


def gqa_ragged_prefill(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    max_seqlen_q=None,
    causal=True,
    window_size=None,
    config=None,
    use_approx_fdiv=None,
):
    """Run variable-length ragged GQA prefill on packed ``[total_tokens, H, D]`` tensors."""
    cu_q = _ensure_int32_contig(cu_seqlens_q)
    cu_k = cu_q if cu_seqlens_k is None else _ensure_int32_contig(cu_seqlens_k)
    b = cu_q.numel() - 1
    _, h_q, d = q.shape
    h_kv = k.shape[1]
    if h_q % h_kv != 0:
        raise ValueError(f"num_heads ({h_q}) must be divisible by num_kv_heads ({h_kv})")
    group_size = h_q // h_kv
    if max_seqlen_q is None:
        max_seqlen_q = int((cu_q[1:] - cu_q[:-1]).max().item()) if b > 0 else 0
    out = torch.empty_like(q)
    if b == 0 or max_seqlen_q == 0:
        return out

    cfg = config or _default_ragged_gqa_cfg(max_seqlen_q, d)
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    prescale_q = q.dtype in (torch.float16, torch.bfloat16)
    has_window = window_size is not None and int(window_size) > 0
    win_int = int(window_size) if has_window else 0

    grid = (triton.cdiv(max_seqlen_q, cfg["bm"]), b * h_q)
    args = (
        q,
        k,
        v,
        out,
        cu_q,
        cu_k,
        h_q,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *out.stride(),
        qk_scale,
        win_int,
        group_size,
        d,
        causal,
        cfg["bm"],
        cfg["bn"],
        approx_fdiv,
        prescale_q,
        has_window,
    )
    key = (
        "gqa_ragged_prefill",
        q.dtype,
        group_size,
        d,
        causal,
        cfg["bm"],
        cfg["bn"],
        approx_fdiv,
        prescale_q,
        has_window,
    )
    if not fast_launch_cubin(
        key,
        _gqa_ragged_prefill,
        grid,
        args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gqa-ragged-prefill",
    ):
        compiled = _gqa_ragged_prefill[grid](
            *args, num_warps=cfg["warps"], num_stages=cfg["stages"]
        )
        capture(compiled, "gqa-ragged-prefill")
    return out


@triton.jit
def _mla_ragged_prefill(
    Q_nope,
    Q_rope,
    KV_latent,
    K_rope,
    Out,
    Cu_seqlens_q,
    Cu_seqlens_k,
    H,
    stride_qnt,
    stride_qnh,
    stride_qnd,
    stride_qrt,
    stride_qrh,
    stride_qrd,
    stride_kvt,
    stride_kvd,
    stride_krt,
    stride_krd,
    stride_ot,
    stride_oh,
    stride_od,
    QK_SCALE,
    D_C: tl.constexpr,
    D_R: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    USE_APPROX_FDIV: tl.constexpr,
):
    """Variable-length Ragged DeepSeek-MLA Prefill over packed token buffers."""
    tl.static_assert((D_C == 32) or (D_C == 64) or (D_C == 128) or (D_C == 256))
    tl.static_assert((D_R == 32) or (D_R == 64))
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.assume(H > 0)
    tl.assume(stride_qnd == 1)
    tl.assume(stride_qrd == 1)
    tl.assume(stride_kvd == 1)
    tl.assume(stride_krd == 1)
    tl.assume(stride_od == 1)

    block_m = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    q_start = tl.load(Cu_seqlens_q + b_idx)
    q_end = tl.load(Cu_seqlens_q + b_idx + 1)
    k_start = tl.load(Cu_seqlens_k + b_idx)
    k_end = tl.load(Cu_seqlens_k + b_idx + 1)
    n_q = q_end - q_start
    n_kv = k_end - k_start
    row_start = block_m * BM

    if row_start < n_q:
        rows = row_start + tl.arange(0, BM)
        cols = tl.arange(0, BN)
        dc = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_C), D_C), D_C)
        dr = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_R), D_R), D_R)
        row_mask = rows < n_q

        qn_h_off = tl.cast(h_idx, tl.int64) * stride_qnh
        qr_h_off = tl.cast(h_idx, tl.int64) * stride_qrh
        o_h_off = tl.cast(h_idx, tl.int64) * stride_oh
        qk_scale = tl.cast(QK_SCALE, tl.float32)

        q_tok = tl.cast(q_start + rows, tl.int64)
        q_nope = tl.load(
            Q_nope + q_tok[:, None] * stride_qnt + qn_h_off + dc[None, :] * stride_qnd,
            mask=row_mask[:, None],
            other=0.0,
        )
        q_rope = tl.load(
            Q_rope + q_tok[:, None] * stride_qrt + qr_h_off + dr[None, :] * stride_qrd,
            mask=row_mask[:, None],
            other=0.0,
        )

        m = tl.full((BM,), -float("inf"), tl.float32)
        denom = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, D_C), tl.float32)

        causal_offset = n_kv - n_q
        if CAUSAL:
            stop = tl.minimum(n_kv, row_start + BM + causal_offset)
            full_blocks = tl.maximum(0, (row_start + causal_offset) // BN)
            total_blocks = tl.cdiv(tl.maximum(0, stop), BN)
        else:
            full_blocks = n_kv // BN
            total_blocks = tl.cdiv(n_kv, BN)

        for j in range(0, full_blocks):
            keys = j * BN + cols
            k_tok = tl.cast(k_start + keys, tl.int64)
            c_kv = tl.load(KV_latent + k_tok[:, None] * stride_kvt + dc[None, :] * stride_kvd)
            k_r = tl.load(K_rope + k_tok[:, None] * stride_krt + dr[None, :] * stride_krd)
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
            key_valid = keys < n_kv
            k_tok = tl.cast(k_start + keys, tl.int64)
            c_kv = tl.load(
                KV_latent + k_tok[:, None] * stride_kvt + dc[None, :] * stride_kvd,
                mask=key_valid[:, None],
                other=0.0,
            )
            k_r = tl.load(
                K_rope + k_tok[:, None] * stride_krt + dr[None, :] * stride_krd,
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
            Out + q_tok[:, None] * stride_ot + o_h_off + dc[None, :] * stride_od,
            result,
            mask=row_mask[:, None],
        )


def mla_ragged_prefill(
    q_nope,
    q_rope,
    kv_latent,
    k_rope,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    max_seqlen_q=None,
    causal=True,
    scale=None,
    config=None,
    use_approx_fdiv=None,
):
    """Run variable-length ragged DeepSeek-MLA prefill on packed token buffers."""
    cu_q = _ensure_int32_contig(cu_seqlens_q)
    cu_k = cu_q if cu_seqlens_k is None else _ensure_int32_contig(cu_seqlens_k)
    b = cu_q.numel() - 1
    _, h, d_c = q_nope.shape
    d_r = q_rope.shape[-1]
    if max_seqlen_q is None:
        max_seqlen_q = int((cu_q[1:] - cu_q[:-1]).max().item()) if b > 0 else 0
    out = torch.empty_like(q_nope)
    if b == 0 or max_seqlen_q == 0:
        return out

    cfg = config or (
        {"bm": 64, "bn": 32, "warps": 4, "stages": 2}
        if (d_c <= 128 and max_seqlen_q >= 128)
        else {"bm": 32, "bn": 32, "warps": 4, "stages": 2}
    )
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)

    grid = (triton.cdiv(max_seqlen_q, cfg["bm"]), b * h)
    args = (
        q_nope,
        q_rope,
        kv_latent,
        k_rope,
        out,
        cu_q,
        cu_k,
        h,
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
    )
    key = ("mla_ragged_prefill", q_nope.dtype, d_c, d_r, causal, cfg["bm"], cfg["bn"], approx_fdiv)
    if not fast_launch_cubin(
        key,
        _mla_ragged_prefill,
        grid,
        args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="mla-ragged-prefill",
    ):
        compiled = _mla_ragged_prefill[grid](
            *args, num_warps=cfg["warps"], num_stages=cfg["stages"]
        )
        capture(compiled, "mla-ragged-prefill")
    return out
