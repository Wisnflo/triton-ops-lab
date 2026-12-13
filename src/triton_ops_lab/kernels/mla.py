"""Multi-Head Latent Attention (MLA, DeepSeek absorbed compressed-KV + decoupled RoPE) Triton kernels:
- Strided Prefill with tuned tiles & C++ CUBIN v3 fast-dispatch
- FlashMLA Head-Grouped Tensor Core Contiguous Split-KV Decode (16x KV reuse for N_q == 1)
"""

import math

import torch
import triton
import triton.language as tl

from ..contracts import BoundTensorGuard
from .capture import capture
from .cpp_launcher import fast_launch_cubin, get_scratch_tensor
from .launch import bind_compiled_kernel, device_sm_count, has_approx_fdiv
from .serving_attention import _decode_splitkv_reduce, choose_decode_splits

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
    """DeepSeek-style absorbed MLA forward kernel with strided view support."""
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


@triton.jit
def _mla_decode_grouped_stage1(
    Q_nope,
    Q_rope,
    KV_latent,
    K_rope,
    O_part,
    Lse_part,
    Out_direct,
    H,
    N_KV,
    stride_qnb,
    stride_qnh,
    stride_qnd,
    stride_qrb,
    stride_qrh,
    stride_qrd,
    stride_kvb,
    stride_kvn,
    stride_kvd,
    stride_krb,
    stride_krn,
    stride_krd,
    stride_ob,
    stride_oh,
    stride_od,
    QK_SCALE,
    H_TILE: tl.constexpr,
    NUM_H_TILES: tl.constexpr,
    BN: tl.constexpr,
    D_C: tl.constexpr,
    D_R: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    WRITE_DIRECT: tl.constexpr,
):
    """FlashMLA Head-Grouped Tensor Core Contiguous Split-KV Decode (16x KV reuse)."""
    tl.static_assert((D_C == 32) or (D_C == 64) or (D_C == 128) or (D_C == 256))
    tl.static_assert((D_R == 32) or (D_R == 64))
    tl.static_assert(H_TILE == 16)
    tl.static_assert(BN >= 16)
    tl.static_assert(NUM_SPLITS >= 1)
    tl.assume(H > 0)
    tl.assume(N_KV > 0)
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

    num_blocks = tl.cdiv(N_KV, BN)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    blk_start = split_id * blocks_per_split
    blk_end = tl.minimum(num_blocks, blk_start + blocks_per_split)

    dc = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_C), D_C), D_C)
    dr = tl.max_contiguous(tl.multiple_of(tl.arange(0, D_R), D_R), D_R)
    cols = tl.arange(0, BN)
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
        qk_scale = tl.cast(QK_SCALE, tl.float32)

        kv_base = tl.cast(b_idx, tl.int64) * stride_kvb
        kr_base = tl.cast(b_idx, tl.int64) * stride_krb

        m = tl.full((H_TILE,), -float("inf"), dtype=tl.float32)
        denom = tl.zeros((H_TILE,), dtype=tl.float32)
        acc = tl.zeros((H_TILE, D_C), dtype=tl.float32)

        full_end = tl.minimum(blk_end, N_KV // BN)
        for j in range(blk_start, full_end):
            keys = j * BN + cols
            c_kv = tl.load(
                KV_latent + kv_base + keys[:, None] * stride_kvn + dc[None, :] * stride_kvd,
                eviction_policy="evict_first",
            )
            k_r = tl.load(
                K_rope + kr_base + keys[:, None] * stride_krn + dr[None, :] * stride_krd,
                eviction_policy="evict_first",
            )
            scores = tl.dot(q_nope, tl.trans(c_kv))
            scores = tl.dot(q_rope, tl.trans(k_r), scores) * qk_scale
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            p = tl.math.exp2(scores - new_m[:, None])
            alpha = tl.math.exp2(m - new_m)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q_nope.dtype), c_kv, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

        for j in range(tl.maximum(blk_start, full_end), blk_end):
            keys = j * BN + cols
            key_valid = keys < N_KV
            c_kv = tl.load(
                KV_latent + kv_base + keys[:, None] * stride_kvn + dc[None, :] * stride_kvd,
                mask=key_valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            k_r = tl.load(
                K_rope + kr_base + keys[:, None] * stride_krn + dr[None, :] * stride_krd,
                mask=key_valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(q_nope, tl.trans(c_kv))
            scores = tl.dot(q_rope, tl.trans(k_r), scores) * qk_scale
            scores = tl.where(key_valid[None, :], scores, -float("inf"))
            new_m = tl.maximum(m, tl.max(scores, axis=1))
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
        o_norm = acc * inv_denom[:, None]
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


def _alloc_mla_out(b, h, n_q, d_c, device, dtype, out_layout):
    if out_layout == "bnhd":
        return torch.empty((b, n_q, h, d_c), device=device, dtype=dtype).transpose(1, 2)
    return torch.empty((b, h, n_q, d_c), device=device, dtype=dtype)


def _default_mla_prefill_cfg(n_q, d_c):
    if d_c <= 128 and n_q >= 128:
        return {"bm": 64, "bn": 32, "warps": 4, "stages": 2}
    return {"bm": 32, "bn": 32, "warps": 4, "stages": 2}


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
    out_layout="bhnd",
    use_approx_fdiv=None,
):
    b, h, n_q, d_c = q_nope.shape
    d_r = q_rope.shape[-1]
    n_kv = kv_latent.shape[1]
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    if out is None:
        out = _alloc_mla_out(b, h, n_q, d_c, q_nope.device, q_nope.dtype, out_layout)

    # Automatic FlashMLA Head-Grouped Tensor Core Split-KV Decode fast path for N_Q == 1.
    if (
        n_q == 1
        and config is None
        and q_nope.dtype in (torch.float16, torch.bfloat16)
        and n_kv >= 32
    ):
        bn = 32 if (d_c >= 128 or n_kv < 1024) else 64
        h_tile = 16
        num_h_tiles = (h + h_tile - 1) // h_tile
        num_splits = choose_decode_splits(
            b, num_h_tiles, n_kv, bn, device_sm_count(q_nope.device), "auto"
        )
        write_direct = num_splits == 1
        qn_3d = q_nope.squeeze(2)
        qr_3d = q_rope.squeeze(2)
        out_3d = out.squeeze(2)
        if write_direct:
            o_part = out_3d
            lse_part = out_3d
        else:
            o_part = get_scratch_tensor("mla_dec_o", (b * h, num_splits, d_c), q_nope.device, torch.float32)
            lse_part = get_scratch_tensor("mla_dec_lse", (b * h, num_splits), q_nope.device, torch.float32)

        stages = 1 if (d_c == 256 and bn == 64) else 2
        grid1 = (b * num_h_tiles, num_splits)
        args1 = (
            qn_3d,
            qr_3d,
            kv_latent,
            k_rope,
            o_part,
            lse_part,
            out_3d,
            h,
            n_kv,
            qn_3d.stride(0),
            qn_3d.stride(1),
            qn_3d.stride(2),
            qr_3d.stride(0),
            qr_3d.stride(1),
            qr_3d.stride(2),
            *kv_latent.stride(),
            *k_rope.stride(),
            out_3d.stride(0),
            out_3d.stride(1),
            out_3d.stride(2),
            qk_scale,
            h_tile,
            num_h_tiles,
            bn,
            d_c,
            d_r,
            num_splits,
            write_direct,
        )
        key1 = (
            "mla_dec_grp_s1",
            q_nope.dtype,
            h_tile,
            num_h_tiles,
            bn,
            d_c,
            d_r,
            num_splits,
            write_direct,
        )
        if not fast_launch_cubin(
            key1,
            _mla_decode_grouped_stage1,
            grid1,
            args1,
            num_warps=4,
            num_stages=stages,
            label="mla-decode-s1",
        ):
            c1 = _mla_decode_grouped_stage1[grid1](*args1, num_warps=4, num_stages=stages)
            capture(c1, "mla-decode-s1")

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
                label="mla-decode-s2",
            ):
                c2 = _decode_splitkv_reduce[grid2](*args2, num_warps=4, num_stages=2)
                capture(c2, "mla-decode-s2")
        return out

    cfg = config or _default_mla_prefill_cfg(n_q, d_c)
    grid = (triton.cdiv(n_q, cfg["bm"]), b * h)
    args = (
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
    )
    key = ("mla_attn", q_nope.dtype, d_c, d_r, causal, cfg["bm"], cfg["bn"], approx_fdiv)
    if not fast_launch_cubin(
        key,
        _mla_attention,
        grid,
        args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="mla-attention",
    ):
        compiled = _mla_attention[grid](*args, num_warps=cfg["warps"], num_stages=cfg["stages"])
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
    b, h, n_q, d_c = q_nope.shape
    d_r = q_rope.shape[-1]
    n_kv = kv_latent.shape[1]
    guard = BoundTensorGuard((q_nope, q_rope, kv_latent, k_rope))
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    device, dtype = q_nope.device, q_nope.dtype
    dummy_out = _alloc_mla_out(b, h, n_q, d_c, device, dtype, out_layout)

    if n_q == 1 and config is None and dtype in (torch.float16, torch.bfloat16) and n_kv >= 32:
        bn = 32 if (d_c >= 128 or n_kv < 1024) else 64
        h_tile = 16
        num_h_tiles = (h + h_tile - 1) // h_tile
        num_splits = choose_decode_splits(
            b, num_h_tiles, n_kv, bn, device_sm_count(device), "auto"
        )
        write_direct = num_splits == 1
        qn_3d = q_nope.squeeze(2)
        qr_3d = q_rope.squeeze(2)
        dummy_3d = dummy_out.squeeze(2)
        stages = 1 if (d_c == 256 and bn == 64) else 2
        if write_direct:
            launch_s1 = bind_compiled_kernel(
                _mla_decode_grouped_stage1,
                (b * num_h_tiles, 1),
                (
                    qn_3d,
                    qr_3d,
                    kv_latent,
                    k_rope,
                    dummy_3d,
                    dummy_3d,
                    dummy_3d,
                    h,
                    n_kv,
                    qn_3d.stride(0),
                    qn_3d.stride(1),
                    qn_3d.stride(2),
                    qr_3d.stride(0),
                    qr_3d.stride(1),
                    qr_3d.stride(2),
                    *kv_latent.stride(),
                    *k_rope.stride(),
                    dummy_3d.stride(0),
                    dummy_3d.stride(1),
                    dummy_3d.stride(2),
                    qk_scale,
                    h_tile,
                    num_h_tiles,
                    bn,
                    d_c,
                    d_r,
                    1,
                    True,
                ),
                num_warps=4,
                num_stages=stages,
                label="mla-decode-direct-prepared",
                out_index=6,
            )

            def invoke_direct():
                guard.check()
                out = _alloc_mla_out(b, h, n_q, d_c, device, dtype, out_layout)
                launch_s1(out.squeeze(2))
                return out

            invoke_direct.compiled = launch_s1.compiled
            return invoke_direct

        o_part = torch.empty((b * h, num_splits, d_c), device=device, dtype=torch.float32)
        lse_part = torch.empty((b * h, num_splits), device=device, dtype=torch.float32)
        launch_s1 = bind_compiled_kernel(
            _mla_decode_grouped_stage1,
            (b * num_h_tiles, num_splits),
            (
                qn_3d,
                qr_3d,
                kv_latent,
                k_rope,
                o_part,
                lse_part,
                dummy_3d,
                h,
                n_kv,
                qn_3d.stride(0),
                qn_3d.stride(1),
                qn_3d.stride(2),
                qr_3d.stride(0),
                qr_3d.stride(1),
                qr_3d.stride(2),
                *kv_latent.stride(),
                *k_rope.stride(),
                dummy_3d.stride(0),
                dummy_3d.stride(1),
                dummy_3d.stride(2),
                qk_scale,
                h_tile,
                num_h_tiles,
                bn,
                d_c,
                d_r,
                num_splits,
                False,
            ),
            num_warps=4,
            num_stages=stages,
            label="mla-decode-s1-prepared",
            out_index=None,
        )
        split_pad = triton.next_power_of_2(num_splits)
        launch_s2 = bind_compiled_kernel(
            _decode_splitkv_reduce,
            (b * h,),
            (
                o_part,
                lse_part,
                dummy_3d,
                h,
                dummy_3d.stride(0),
                dummy_3d.stride(1),
                dummy_3d.stride(2),
                d_c,
                num_splits,
                split_pad,
                approx_fdiv,
            ),
            num_warps=4,
            num_stages=2,
            label="mla-decode-s2-prepared",
            out_index=2,
        )

        def invoke_split():
            guard.check()
            launch_s1()
            out = _alloc_mla_out(b, h, n_q, d_c, device, dtype, out_layout)
            launch_s2(out.squeeze(2))
            return out

        invoke_split.compiled = launch_s1.compiled
        invoke_split.compiled_reduce = launch_s2.compiled
        return invoke_split

    cfg = dict(config or _default_mla_prefill_cfg(n_q, d_c))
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
