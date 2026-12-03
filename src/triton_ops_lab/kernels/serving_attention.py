"""Production Serving Attention kernels (FlashInfer / FlashMLA parity):
- Paged KV Cache (block_table, block_size in {16, 32, 64}) for GQA and DeepSeek-MLA
- 2-stage Split-KV Decode (zero atomic_add, saturates L4 58 SM / A10 72 SM)
- Variable-length Ragged (cu_seqlens) Prefill for GQA and DeepSeek-MLA
- Ada sm_89 FP8 (float8_e4m3fn) KV Cache online-dequant fused decode (per-tensor / per-head scale)
"""

import math

import torch
import triton
import triton.language as tl

from .capture import capture
from .launch import has_approx_fdiv

LOG2E = 1.4426950408889634
FP8_E4M3_MAX = 448.0
SUPPORTED_BLOCK_SIZES = (16, 32, 64)
MAX_DECODE_SPLITS = 16


def _device_sm_count(device):
    if isinstance(device, torch.device) and device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    return 58


def choose_decode_splits(batch_size, num_heads, max_seq_kv, block_size, num_sms, split_kv="auto"):
    """Select Split-KV factor for decode to saturate L4 (58 SM) / A10 (72 SM) without atomic_add."""
    max_blocks = max(1, (max_seq_kv + block_size - 1) // block_size)
    if split_kv is False or split_kv == 1 or max_blocks < 2:
        return 1
    if isinstance(split_kv, int) and not isinstance(split_kv, bool):
        if split_kv < 1:
            raise ValueError("split_kv must be 'auto', False, or a positive integer")
        return max(1, min(split_kv, max_blocks, MAX_DECODE_SPLITS))
    if split_kv != "auto":
        raise ValueError(f"Unsupported split_kv policy: {split_kv!r}")
    base_ctas = batch_size * num_heads
    if base_ctas >= num_sms:
        return 1
    target = (num_sms + base_ctas - 1) // base_ctas
    # Ensure at least 2 KV blocks per split so Stage-2 overhead is amortized.
    max_useful = min(max_blocks // 2, MAX_DECODE_SPLITS)
    return max(1, min(target, max_useful))


def quantize_kv_fp8(k, v, *, per_head=True):
    """Quantize K/V tensors to float8_e4m3fn with FP32 per-head or per-tensor scale.

    Works on both CPU and CUDA. Accepts 4D ``[num_blocks, block_size, H_kv, D]``
    or ``[B, H_kv, N, D]``. For ``per_head=True``, returns scale of shape ``[H_kv]``;
    for ``per_head=False``, returns scale of shape ``[1]``.
    """
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PyTorch float8_e4m3fn dtype is unavailable in this installation")

    def _quant(t):
        tf = t.float()
        if per_head:
            # Infer head axis: axis 2 for [num_blocks, block_size, H_kv, D], else axis 1.
            # Callers with paged layout [NB, BS, H_kv, D] have axis 2 as H_kv.
            reduce_dims = (0, 1, 3) if t.ndim == 4 else tuple(range(t.ndim - 1))
            amax = tf.abs().amax(dim=reduce_dims).clamp_min(1e-6)
            scale = (amax / FP8_E4M3_MAX).to(torch.float32)
            view_shape = (1, 1, -1, 1) if t.ndim == 4 else (1,) * (t.ndim - 1) + (-1,)
            q_t = (tf / scale.view(view_shape)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        else:
            amax = tf.abs().amax().clamp_min(1e-6)
            scale = (amax / FP8_E4M3_MAX).reshape(1).to(torch.float32)
            q_t = (tf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        return q_t.to(torch.float8_e4m3fn), scale

    k_fp8, k_scale = _quant(k)
    v_fp8, v_scale = _quant(v)
    return k_fp8, v_fp8, k_scale, v_scale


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


def _normalize_scale_tensor(scale, device, num_heads=1):
    """Convert None / float / 1D tensor scale into a contiguous FP32 tensor + per_head flag."""
    if scale is None:
        return torch.ones((1,), device=device, dtype=torch.float32), False
    if isinstance(scale, (int, float)):
        return torch.tensor([float(scale)], device=device, dtype=torch.float32), False
    s = scale.to(device=device, dtype=torch.float32).contiguous().reshape(-1)
    if s.numel() == 1:
        return s, False
    if s.numel() == num_heads:
        return s, True
    raise ValueError(f"Scale tensor must have 1 or {num_heads} elements, got {s.numel()}")


# =============================================================================
# 1. GQA Paged + Split-KV + Optional FP8 Online-Dequant Decode
# =============================================================================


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
    QK_SCALE,
    GROUP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    K_PER_HEAD_SCALE: tl.constexpr,
    V_PER_HEAD_SCALE: tl.constexpr,
):
    """Stage 1 of GQA Paged Split-KV Decode (supports FP16/BF16 and FP8 e4m3fn KV cache).

    Grid: ``(B * H_Q, NUM_SPLITS)``. Zero ``atomic_add``; empty splits explicitly write
    ``-inf`` LSE and ``0.0`` numerator so pre-allocated CUDA Graph workspaces stay clean.
    """
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert((BLOCK_SIZE == 16) or (BLOCK_SIZE == 32) or (BLOCK_SIZE == 64))
    tl.static_assert(GROUP_SIZE >= 1)
    tl.static_assert(NUM_SPLITS >= 1)
    tl.assume(H_Q > 0)
    tl.assume(MAX_BLOCKS_PER_SEQ > 0)
    tl.assume(stride_qd == 1)
    tl.assume(stride_kd == 1)
    tl.assume(stride_vd == 1)

    bh = tl.program_id(0)
    split_id = tl.program_id(1)
    b_idx = bh // H_Q
    hq_idx = bh % H_Q
    hkv_idx = hq_idx // GROUP_SIZE

    seq_len = tl.load(Seq_lens + b_idx)
    num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    blk_start = split_id * blocks_per_split
    blk_end = tl.minimum(num_blocks, blk_start + blocks_per_split)

    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    offs_s = tl.arange(0, BLOCK_SIZE)
    part_idx = tl.cast(bh, tl.int64) * NUM_SPLITS + split_id

    if blk_start >= blk_end:
        tl.store(O_part + part_idx * D + ds, tl.zeros((D,), dtype=tl.float32))
        tl.store(Lse_part + part_idx, tl.cast(-float("inf"), tl.float32))
    else:
        q_base = tl.cast(b_idx, tl.int64) * stride_qb + tl.cast(hq_idx, tl.int64) * stride_qh
        q = tl.load(Q + q_base + ds * stride_qd).to(tl.float32)

        k_s = tl.load(K_scale + (hkv_idx if K_PER_HEAD_SCALE else 0)).to(tl.float32)
        v_s = tl.load(V_scale + (hkv_idx if V_PER_HEAD_SCALE else 0)).to(tl.float32)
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
            tok_valid = tok_offs < seq_len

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
            k_tile = tl.load(k_ptrs, mask=tok_valid[:, None], other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptrs, mask=tok_valid[:, None], other=0.0).to(tl.float32)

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
        # Apply v_scale once per split epilogue (exact for per-tensor & per-head scale).
        o_norm = acc * (inv_denom * v_s)
        lse = tl.where(
            has_valid, m + tl.math.log2(tl.where(has_valid, denom, one)), tl.cast(-float("inf"), tl.float32)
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
    USE_APPROX_FDIV: tl.constexpr,
):
    """Stage 2 of Split-KV Decode: single-pass online log2 reduction across splits (zero atomic_add)."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128) or (D == 256))
    tl.static_assert(NUM_SPLITS >= 1)
    tl.assume(H > 0)
    tl.assume(stride_od == 1)

    bh = tl.program_id(0)
    b_idx = bh // H
    h_idx = bh % H

    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    part_base = tl.cast(bh, tl.int64) * NUM_SPLITS

    m = tl.cast(-float("inf"), tl.float32)
    denom = tl.cast(0.0, tl.float32)
    acc = tl.zeros((D,), dtype=tl.float32)

    for s in tl.static_range(NUM_SPLITS):
        lse_s = tl.load(Lse_part + part_base + s)
        o_s = tl.load(O_part + (part_base + s) * D + ds)
        new_m = tl.maximum(m, lse_s)
        ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
        w_old = tl.math.exp2(m - ref_m)
        w_new = tl.math.exp2(lse_s - ref_m)
        acc = acc * w_old + o_s * w_new
        denom = denom * w_old + w_new
        m = new_m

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
    use_approx_fdiv=None,
):
    """Run GQA Paged + Split-KV Decode (supports FP16/BF16 and FP8 e4m3fn KV cache).

    Args:
        q: ``[B, H_q, 1, D]`` or ``[B, H_q, D]`` FP16/BF16 query tensor.
        k_cache: ``[num_blocks, block_size, H_kv, D]`` FP16/BF16 or ``float8_e4m3fn``.
        v_cache: ``[num_blocks, block_size, H_kv, D]`` matching ``k_cache``.
        block_table: ``[B, max_blocks_per_seq]`` int32 physical block indices.
        seq_lens: ``[B]`` int32 active KV lengths per batch item.
        k_scale: Optional FP32 scalar/``[1]``/``[H_kv]`` dequant scale for ``k_cache``.
        v_scale: Optional FP32 scalar/``[1]``/``[H_kv]`` dequant scale for ``v_cache``.
    """
    squeeze_q = q.ndim == 4
    q_3d = q.squeeze(2) if squeeze_q else q
    b, h_q, d = q_3d.shape
    _, block_size, h_kv, _ = k_cache.shape
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(f"block_size must be in {SUPPORTED_BLOCK_SIZES}, got {block_size}")
    group_size = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E

    bt = block_table.to(dtype=torch.int32).contiguous()
    sl = seq_lens.to(dtype=torch.int32).contiguous()
    ks_t, k_per_head = _normalize_scale_tensor(k_scale, q.device, h_kv)
    vs_t, v_per_head = _normalize_scale_tensor(v_scale, q.device, h_kv)

    max_seq_kv = bt.shape[1] * block_size
    num_splits = choose_decode_splits(
        b, h_q, max_seq_kv, block_size, _device_sm_count(q.device), split_kv
    )
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)

    o_part = torch.empty((b * h_q, num_splits, d), device=q.device, dtype=torch.float32)
    lse_part = torch.empty((b * h_q, num_splits), device=q.device, dtype=torch.float32)
    out_3d = torch.empty((b, h_q, d), device=q.device, dtype=q.dtype)

    c1 = _gqa_paged_decode_stage1[(b * h_q, num_splits)](
        q_3d,
        k_cache,
        v_cache,
        bt,
        sl,
        ks_t,
        vs_t,
        o_part,
        lse_part,
        h_q,
        bt.shape[1],
        q_3d.stride(0),
        q_3d.stride(1),
        q_3d.stride(2),
        *k_cache.stride(),
        *v_cache.stride(),
        bt.stride(0),
        bt.stride(1),
        qk_scale,
        group_size,
        block_size,
        d,
        num_splits,
        k_per_head,
        v_per_head,
        num_warps=4,
        num_stages=2,
    )
    capture(c1, "gqa-paged-decode-s1")

    c2 = _decode_splitkv_reduce[(b * h_q,)](
        o_part,
        lse_part,
        out_3d,
        h_q,
        out_3d.stride(0),
        out_3d.stride(1),
        out_3d.stride(2),
        d,
        num_splits,
        approx_fdiv,
        num_warps=4,
        num_stages=2,
    )
    capture(c2, "gqa-paged-decode-s2")
    return out_3d.unsqueeze(2) if squeeze_q else out_3d


# =============================================================================
# 2. DeepSeek-MLA Paged + Split-KV + Optional FP8 Online-Dequant Decode
# =============================================================================


@triton.jit
def _mla_paged_decode_stage1(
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
    QK_SCALE,
    BLOCK_SIZE: tl.constexpr,
    D_C: tl.constexpr,
    D_R: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Stage 1 of DeepSeek-MLA Paged Split-KV Decode (supports FP16/BF16 and FP8 e4m3fn cache)."""
    tl.static_assert((D_C == 32) or (D_C == 64) or (D_C == 128) or (D_C == 256))
    tl.static_assert((D_R == 32) or (D_R == 64))
    tl.static_assert((BLOCK_SIZE == 16) or (BLOCK_SIZE == 32) or (BLOCK_SIZE == 64))
    tl.static_assert(NUM_SPLITS >= 1)
    tl.assume(H > 0)
    tl.assume(MAX_BLOCKS_PER_SEQ > 0)
    tl.assume(stride_qnd == 1)
    tl.assume(stride_qrd == 1)
    tl.assume(stride_kvd == 1)
    tl.assume(stride_krd == 1)

    bh = tl.program_id(0)
    split_id = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    seq_len = tl.load(Seq_lens + b_idx)
    num_blocks = tl.cdiv(seq_len, BLOCK_SIZE)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    blk_start = split_id * blocks_per_split
    blk_end = tl.minimum(num_blocks, blk_start + blocks_per_split)

    dc = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_C), D_C), D_C)
    dr = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_R), D_R), D_R)
    offs_s = tl.arange(0, BLOCK_SIZE)
    part_idx = tl.cast(bh, tl.int64) * NUM_SPLITS + split_id

    if blk_start >= blk_end:
        tl.store(O_part + part_idx * D_C + dc, tl.zeros((D_C,), dtype=tl.float32))
        tl.store(Lse_part + part_idx, tl.cast(-float("inf"), tl.float32))
    else:
        qn_base = tl.cast(b_idx, tl.int64) * stride_qnb + tl.cast(h_idx, tl.int64) * stride_qnh
        qr_base = tl.cast(b_idx, tl.int64) * stride_qrb + tl.cast(h_idx, tl.int64) * stride_qrh
        q_nope = tl.load(Q_nope + qn_base + dc * stride_qnd).to(tl.float32)
        q_rope = tl.load(Q_rope + qr_base + dr * stride_qrd).to(tl.float32)

        kv_s = tl.load(KV_scale).to(tl.float32)
        kr_s = tl.load(KR_scale).to(tl.float32)
        qk_scale = tl.cast(QK_SCALE, tl.float32)
        bt_base = tl.cast(b_idx, tl.int64) * stride_btb

        m = tl.cast(-float("inf"), tl.float32)
        denom = tl.cast(0.0, tl.float32)
        acc = tl.zeros((D_C,), dtype=tl.float32)

        for blk_i in range(blk_start, blk_end):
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
            c_kv = tl.load(kv_ptrs, mask=tok_valid[:, None], other=0.0).to(tl.float32)
            k_r = tl.load(kr_ptrs, mask=tok_valid[:, None], other=0.0).to(tl.float32)

            s_nope = tl.sum(c_kv * q_nope[None, :], axis=1) * kv_s
            s_rope = tl.sum(k_r * q_rope[None, :], axis=1) * kr_s
            scores = (s_nope + s_rope) * qk_scale
            scores = tl.where(tok_valid, scores, -float("inf"))

            block_max = tl.max(scores, axis=0)
            new_m = tl.maximum(m, block_max)
            ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.math.exp2(scores - ref_m)
            alpha = tl.math.exp2(m - ref_m)
            acc = acc * alpha + tl.sum(p[:, None] * c_kv, axis=0)
            denom = denom * alpha + tl.sum(p, axis=0)
            m = new_m

        has_valid = denom > 0.0
        one = tl.cast(1.0, tl.float32)
        inv_denom = tl.where(has_valid, one / tl.where(has_valid, denom, one), 0.0)
        o_norm = acc * (inv_denom * kv_s)
        lse = tl.where(
            has_valid, m + tl.math.log2(tl.where(has_valid, denom, one)), tl.cast(-float("inf"), tl.float32)
        )
        tl.store(O_part + part_idx * D_C + dc, o_norm)
        tl.store(Lse_part + part_idx, lse)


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
):
    """Run DeepSeek-MLA Paged + Split-KV Decode (supports FP16/BF16 and FP8 e4m3fn cache).

    Args:
        q_nope: ``[B, H, 1, D_c]`` or ``[B, H, D_c]`` FP16/BF16 query latent.
        q_rope: ``[B, H, 1, D_r]`` or ``[B, H, D_r]`` FP16/BF16 query rope.
        kv_latent_cache: ``[num_blocks, block_size, D_c]`` FP16/BF16 or ``float8_e4m3fn``.
        k_rope_cache: ``[num_blocks, block_size, D_r]`` FP16/BF16 or ``float8_e4m3fn``.
        block_table: ``[B, max_blocks_per_seq]`` int32 physical block indices.
        seq_lens: ``[B]`` int32 active KV lengths per batch item.
    """
    squeeze_q = q_nope.ndim == 4
    qn_3d = q_nope.squeeze(2) if squeeze_q else q_nope
    qr_3d = q_rope.squeeze(2) if q_rope.ndim == 4 else q_rope
    b, h, d_c = qn_3d.shape
    d_r = qr_3d.shape[-1]
    _, block_size, _ = kv_latent_cache.shape
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(f"block_size must be in {SUPPORTED_BLOCK_SIZES}, got {block_size}")
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E

    bt = block_table.to(dtype=torch.int32).contiguous()
    sl = seq_lens.to(dtype=torch.int32).contiguous()
    kvs_t, _ = _normalize_scale_tensor(kv_scale, q_nope.device, 1)
    krs_t, _ = _normalize_scale_tensor(k_rope_scale, q_nope.device, 1)

    max_seq_kv = bt.shape[1] * block_size
    num_splits = choose_decode_splits(
        b, h, max_seq_kv, block_size, _device_sm_count(q_nope.device), split_kv
    )
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)

    o_part = torch.empty((b * h, num_splits, d_c), device=q_nope.device, dtype=torch.float32)
    lse_part = torch.empty((b * h, num_splits), device=q_nope.device, dtype=torch.float32)
    out_3d = torch.empty((b, h, d_c), device=q_nope.device, dtype=q_nope.dtype)

    c1 = _mla_paged_decode_stage1[(b * h, num_splits)](
        qn_3d,
        qr_3d,
        kv_latent_cache,
        k_rope_cache,
        bt,
        sl,
        kvs_t,
        krs_t,
        o_part,
        lse_part,
        h,
        bt.shape[1],
        qn_3d.stride(0),
        qn_3d.stride(1),
        qn_3d.stride(2),
        qr_3d.stride(0),
        qr_3d.stride(1),
        qr_3d.stride(2),
        *kv_latent_cache.stride(),
        *k_rope_cache.stride(),
        bt.stride(0),
        bt.stride(1),
        qk_scale,
        block_size,
        d_c,
        d_r,
        num_splits,
        num_warps=4,
        num_stages=2,
    )
    capture(c1, "mla-paged-decode-s1")

    c2 = _decode_splitkv_reduce[(b * h,)](
        o_part,
        lse_part,
        out_3d,
        h,
        out_3d.stride(0),
        out_3d.stride(1),
        out_3d.stride(2),
        d_c,
        num_splits,
        approx_fdiv,
        num_warps=4,
        num_stages=2,
    )
    capture(c2, "mla-paged-decode-s2")
    return out_3d.unsqueeze(2) if squeeze_q else out_3d


# =============================================================================
# 3. Variable-Length Ragged (cu_seqlens) Prefill for GQA & DeepSeek-MLA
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
    GROUP_SIZE: tl.constexpr,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    USE_APPROX_FDIV: tl.constexpr,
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
        m = tl.full((BM,), -float("inf"), tl.float32)
        denom = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, D), tl.float32)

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
            k_row = tl.load(K + k_tok[:, None] * stride_kt + k_h_off + ds[None, :] * stride_kd)
            v_row = tl.load(V + k_tok[:, None] * stride_vt + v_h_off + ds[None, :] * stride_vd)
            scores = tl.dot(q, tl.trans(k_row)) * qk_scale
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            p = tl.math.exp2(scores - new_m[:, None])
            alpha = tl.math.exp2(m - new_m)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q.dtype), v_row, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

        for j in range(full_blocks, total_blocks):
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


def gqa_ragged_prefill(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    max_seqlen_q=None,
    causal=True,
    config=None,
    use_approx_fdiv=None,
):
    """Run variable-length ragged GQA prefill on packed ``[total_tokens, H, D]`` tensors."""
    cfg = config or {"bm": 64, "bn": 32, "warps": 4, "stages": 2}
    cu_q = cu_seqlens_q.to(dtype=torch.int32).contiguous()
    cu_k = cu_q if cu_seqlens_k is None else cu_seqlens_k.to(dtype=torch.int32).contiguous()
    b = cu_q.numel() - 1
    _, h_q, d = q.shape
    h_kv = k.shape[1]
    group_size = h_q // h_kv
    if max_seqlen_q is None:
        max_seqlen_q = int((cu_q[1:] - cu_q[:-1]).max().item()) if b > 0 else 0
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    out = torch.empty_like(q)
    if b == 0 or max_seqlen_q == 0:
        return out

    compiled = _gqa_ragged_prefill[(triton.cdiv(max_seqlen_q, cfg["bm"]), b * h_q)](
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
        group_size,
        d,
        causal,
        cfg["bm"],
        cfg["bn"],
        approx_fdiv,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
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
    cfg = config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2}
    cu_q = cu_seqlens_q.to(dtype=torch.int32).contiguous()
    cu_k = cu_q if cu_seqlens_k is None else cu_seqlens_k.to(dtype=torch.int32).contiguous()
    b = cu_q.numel() - 1
    _, h, d_c = q_nope.shape
    d_r = q_rope.shape[-1]
    if max_seqlen_q is None:
        max_seqlen_q = int((cu_q[1:] - cu_q[:-1]).max().item()) if b > 0 else 0
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    out = torch.empty_like(q_nope)
    if b == 0 or max_seqlen_q == 0:
        return out

    compiled = _mla_ragged_prefill[(triton.cdiv(max_seqlen_q, cfg["bm"]), b * h)](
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
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
    )
    capture(compiled, "mla-ragged-prefill")
    return out
