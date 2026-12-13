"""Grouped-Query Attention (GQA, H_q % H_kv == 0) Triton forward kernels:
- Large-tile Q-prescaled Prefill with Strided view, Sliding Window, & C++ CUBIN v3 dispatch
- Head-Grouped Tensor Core Contiguous Split-KV Decode (N_q == 1, GROUP_SIZE-fold KV reuse)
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
    PRESCALE_Q: tl.constexpr = False,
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
    if PRESCALE_Q:
        q_work = (q.to(tl.float32) * qk_scale).to(q.dtype)
    else:
        q_work = q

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
        scores = tl.dot(q_work, tl.trans(k_row))
        if not PRESCALE_Q:
            scores = scores * qk_scale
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
        scores = tl.dot(q_work, tl.trans(k_row))
        if not PRESCALE_Q:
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


@triton.jit
def _gqa_decode_grouped_stage1(
    Q,
    K,
    V,
    O_part,
    Lse_part,
    Out_direct,
    H_Q,
    H_KV,
    N_KV,
    stride_qb,
    stride_qh,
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
    stride_od,
    QK_SCALE,
    GROUP_SIZE: tl.constexpr,
    H_TILE: tl.constexpr,
    NUM_H_TILES: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    WRITE_DIRECT: tl.constexpr,
):
    """Head-Grouped Tensor Core Contiguous Split-KV GQA Decode (N_Q == 1)."""
    tl.static_assert((D == 32) or (D == 64) or (D == 128))
    tl.static_assert(H_TILE == 16)
    tl.static_assert(BN >= 16)
    tl.static_assert(NUM_SPLITS >= 1)
    tl.assume(H_Q > 0)
    tl.assume(H_KV > 0)
    tl.assume(N_KV > 0)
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

    num_blocks = tl.cdiv(N_KV, BN)
    blocks_per_split = tl.cdiv(num_blocks, NUM_SPLITS)
    blk_start = split_id * blocks_per_split
    blk_end = tl.minimum(num_blocks, blk_start + blocks_per_split)

    ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    cols = tl.arange(0, BN)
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
        qk_scale = tl.cast(QK_SCALE, tl.float32)

        k_base = tl.cast(b_idx, tl.int64) * stride_kb + tl.cast(hkv_idx, tl.int64) * stride_kh
        v_base = tl.cast(b_idx, tl.int64) * stride_vb + tl.cast(hkv_idx, tl.int64) * stride_vh

        m = tl.full((H_TILE,), -float("inf"), dtype=tl.float32)
        denom = tl.zeros((H_TILE,), dtype=tl.float32)
        acc = tl.zeros((H_TILE, D), dtype=tl.float32)

        full_end = tl.minimum(blk_end, N_KV // BN)
        for j in range(blk_start, full_end):
            keys = j * BN + cols
            k_row = tl.load(
                K + k_base + keys[:, None] * stride_kn + ds[None, :] * stride_kd,
                eviction_policy="evict_first",
            )
            v_row = tl.load(
                V + v_base + keys[:, None] * stride_vn + ds[None, :] * stride_vd,
                eviction_policy="evict_first",
            )
            scores = tl.dot(q_tile, tl.trans(k_row)) * qk_scale
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            p = tl.math.exp2(scores - new_m[:, None])
            alpha = tl.math.exp2(m - new_m)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q_tile.dtype), v_row, acc)
            denom = denom * alpha + tl.sum(p, axis=1)
            m = new_m

        for j in range(tl.maximum(blk_start, full_end), blk_end):
            keys = j * BN + cols
            key_valid = keys < N_KV
            k_row = tl.load(
                K + k_base + keys[:, None] * stride_kn + ds[None, :] * stride_kd,
                mask=key_valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            v_row = tl.load(
                V + v_base + keys[:, None] * stride_vn + ds[None, :] * stride_vd,
                mask=key_valid[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(q_tile, tl.trans(k_row)) * qk_scale
            scores = tl.where(key_valid[None, :], scores, -float("inf"))
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.math.exp2(scores - ref_m[:, None])
            alpha = tl.math.exp2(m - ref_m)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q_tile.dtype), v_row, acc)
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


def _alloc_gqa_out(b, h_q, n_q, d, device, dtype, out_layout):
    if out_layout == "bnhd":
        return torch.empty((b, n_q, h_q, d), device=device, dtype=dtype).transpose(1, 2)
    return torch.empty((b, h_q, n_q, d), device=device, dtype=dtype)


def _default_gqa_prefill_cfg(n_q, d):
    if d == 128 and n_q >= 256:
        return {"bm": 128, "bn": 64, "warps": 8, "stages": 2}
    if n_q >= 128:
        return {"bm": 64, "bn": 64, "warps": 4, "stages": 2}
    return {"bm": 32, "bn": 32, "warps": 4, "stages": 2}


def gqa_attention(
    q,
    k,
    v,
    causal=False,
    config=None,
    *,
    out=None,
    out_layout="bhnd",
    use_approx_fdiv=None,
):
    b, h_q, n_q, d = q.shape
    h_kv, n_kv = k.shape[1], k.shape[2]
    group_size = h_q // h_kv
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    if out is None:
        out = _alloc_gqa_out(b, h_q, n_q, d, q.device, q.dtype, out_layout)

    # Automatic Head-Grouped Tensor Core Split-KV Decode fast path for N_Q == 1.
    if (
        n_q == 1
        and config is None
        and q.dtype in (torch.float16, torch.bfloat16)
        and n_kv >= 32
    ):
        bn = 32 if n_kv < 1024 else 64
        h_tile = 16
        num_h_tiles = (group_size + h_tile - 1) // h_tile
        num_splits = choose_decode_splits(
            b, h_kv * num_h_tiles, n_kv, bn, device_sm_count(q.device), "auto"
        )
        write_direct = num_splits == 1
        q_3d = q.squeeze(2)
        out_3d = out.squeeze(2)
        if write_direct:
            o_part = out_3d
            lse_part = out_3d
        else:
            o_part = get_scratch_tensor("gqa_dec_o", (b * h_q, num_splits, d), q.device, torch.float32)
            lse_part = get_scratch_tensor("gqa_dec_lse", (b * h_q, num_splits), q.device, torch.float32)

        grid1 = (b * h_kv * num_h_tiles, num_splits)
        args1 = (
            q_3d,
            k,
            v,
            o_part,
            lse_part,
            out_3d,
            h_q,
            h_kv,
            n_kv,
            q_3d.stride(0),
            q_3d.stride(1),
            q_3d.stride(2),
            *k.stride(),
            *v.stride(),
            out_3d.stride(0),
            out_3d.stride(1),
            out_3d.stride(2),
            qk_scale,
            group_size,
            h_tile,
            num_h_tiles,
            bn,
            d,
            num_splits,
            write_direct,
        )
        key1 = (
            "gqa_dec_grp_s1",
            q.dtype,
            group_size,
            h_tile,
            num_h_tiles,
            bn,
            d,
            num_splits,
            write_direct,
        )
        if not fast_launch_cubin(
            key1,
            _gqa_decode_grouped_stage1,
            grid1,
            args1,
            num_warps=4,
            num_stages=2,
            label="gqa-decode-s1",
        ):
            c1 = _gqa_decode_grouped_stage1[grid1](*args1, num_warps=4, num_stages=2)
            capture(c1, "gqa-decode-s1")

        if not write_direct:
            split_pad = triton.next_power_of_2(num_splits)
            grid2 = (b * h_q,)
            args2 = (
                o_part,
                lse_part,
                out_3d,
                h_q,
                out_3d.stride(0),
                out_3d.stride(1),
                out_3d.stride(2),
                d,
                num_splits,
                split_pad,
                approx_fdiv,
            )
            key2 = ("decode_splitkv_red", out_3d.dtype, d, num_splits, split_pad, approx_fdiv)
            if not fast_launch_cubin(
                key2,
                _decode_splitkv_reduce,
                grid2,
                args2,
                num_warps=4,
                num_stages=2,
                label="gqa-decode-s2",
            ):
                c2 = _decode_splitkv_reduce[grid2](*args2, num_warps=4, num_stages=2)
                capture(c2, "gqa-decode-s2")
        return out

    cfg = config or _default_gqa_prefill_cfg(n_q, d)
    prescale_q = q.dtype in (torch.float16, torch.bfloat16) and n_q >= 64
    grid = (triton.cdiv(n_q, cfg["bm"]), b * h_q)
    args = (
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
        prescale_q,
    )
    key = (
        "gqa_attn",
        q.dtype,
        group_size,
        d,
        causal,
        cfg["bm"],
        cfg["bn"],
        approx_fdiv,
        prescale_q,
    )
    if not fast_launch_cubin(
        key,
        _gqa_attention,
        grid,
        args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gqa-attention",
    ):
        compiled = _gqa_attention[grid](*args, num_warps=cfg["warps"], num_stages=cfg["stages"])
        capture(compiled, "gqa-attention")
    return out


def bind_gqa_prefill_fixed_out(q, k, v, out, *, causal=True, config=None, use_approx_fdiv=None):
    """Pre-bind GQA Prefill writing directly into fixed ``out`` for C++ CubinSequence."""
    b, h_q, n_q, d = q.shape
    h_kv, n_kv = k.shape[1], k.shape[2]
    group_size = h_q // h_kv
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    cfg = config or _default_gqa_prefill_cfg(n_q, d)
    prescale_q = q.dtype in (torch.float16, torch.bfloat16) and n_q >= 64
    return bind_compiled_kernel(
        _gqa_attention,
        (triton.cdiv(n_q, cfg["bm"]), b * h_q),
        (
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
            prescale_q,
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gqa-prefill-fixed",
        out_index=None,
    )


def prepare_gqa_attention(
    q, k, v, causal=False, config=None, *, out_layout="bhnd", use_approx_fdiv=None
):
    """Pre-bind CUDA GQA inputs (contiguous or strided with stride(-1)==1) and kernel."""
    if out_layout not in {"bhnd", "bnhd"}:
        raise ValueError(f"Unsupported out_layout: {out_layout!r}")
    b, h_q, n_q, d = q.shape
    h_kv, n_kv = k.shape[1], k.shape[2]
    group_size = h_q // h_kv
    guard = BoundTensorGuard((q, k, v))
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    approx_fdiv = has_approx_fdiv() if use_approx_fdiv is None else bool(use_approx_fdiv)
    device, dtype = q.device, q.dtype
    dummy_out = _alloc_gqa_out(b, h_q, n_q, d, device, dtype, out_layout)

    if n_q == 1 and config is None and dtype in (torch.float16, torch.bfloat16) and n_kv >= 32:
        bn = 32 if n_kv < 1024 else 64
        h_tile = 16
        num_h_tiles = (group_size + h_tile - 1) // h_tile
        num_splits = choose_decode_splits(
            b, h_kv * num_h_tiles, n_kv, bn, device_sm_count(device), "auto"
        )
        write_direct = num_splits == 1
        q_3d = q.squeeze(2)
        dummy_3d = dummy_out.squeeze(2)
        if write_direct:
            launch_s1 = bind_compiled_kernel(
                _gqa_decode_grouped_stage1,
                (b * h_kv * num_h_tiles, 1),
                (
                    q_3d,
                    k,
                    v,
                    dummy_3d,
                    dummy_3d,
                    dummy_3d,
                    h_q,
                    h_kv,
                    n_kv,
                    q_3d.stride(0),
                    q_3d.stride(1),
                    q_3d.stride(2),
                    *k.stride(),
                    *v.stride(),
                    dummy_3d.stride(0),
                    dummy_3d.stride(1),
                    dummy_3d.stride(2),
                    qk_scale,
                    group_size,
                    h_tile,
                    num_h_tiles,
                    bn,
                    d,
                    1,
                    True,
                ),
                num_warps=4,
                num_stages=2,
                label="gqa-decode-direct-prepared",
                out_index=5,
            )

            def invoke_direct():
                guard.check()
                out = _alloc_gqa_out(b, h_q, n_q, d, device, dtype, out_layout)
                launch_s1(out.squeeze(2))
                return out

            invoke_direct.compiled = launch_s1.compiled
            invoke_direct.group_size = group_size
            return invoke_direct

        o_part = torch.empty((b * h_q, num_splits, d), device=device, dtype=torch.float32)
        lse_part = torch.empty((b * h_q, num_splits), device=device, dtype=torch.float32)
        launch_s1 = bind_compiled_kernel(
            _gqa_decode_grouped_stage1,
            (b * h_kv * num_h_tiles, num_splits),
            (
                q_3d,
                k,
                v,
                o_part,
                lse_part,
                dummy_3d,
                h_q,
                h_kv,
                n_kv,
                q_3d.stride(0),
                q_3d.stride(1),
                q_3d.stride(2),
                *k.stride(),
                *v.stride(),
                dummy_3d.stride(0),
                dummy_3d.stride(1),
                dummy_3d.stride(2),
                qk_scale,
                group_size,
                h_tile,
                num_h_tiles,
                bn,
                d,
                num_splits,
                False,
            ),
            num_warps=4,
            num_stages=2,
            label="gqa-decode-s1-prepared",
            out_index=None,
        )
        split_pad = triton.next_power_of_2(num_splits)
        launch_s2 = bind_compiled_kernel(
            _decode_splitkv_reduce,
            (b * h_q,),
            (
                o_part,
                lse_part,
                dummy_3d,
                h_q,
                dummy_3d.stride(0),
                dummy_3d.stride(1),
                dummy_3d.stride(2),
                d,
                num_splits,
                split_pad,
                approx_fdiv,
            ),
            num_warps=4,
            num_stages=2,
            label="gqa-decode-s2-prepared",
            out_index=2,
        )

        def invoke_split():
            guard.check()
            launch_s1()
            out = _alloc_gqa_out(b, h_q, n_q, d, device, dtype, out_layout)
            launch_s2(out.squeeze(2))
            return out

        invoke_split.compiled = launch_s1.compiled
        invoke_split.compiled_reduce = launch_s2.compiled
        invoke_split.group_size = group_size
        return invoke_split

    cfg = dict(config or _default_gqa_prefill_cfg(n_q, d))
    prescale_q = dtype in (torch.float16, torch.bfloat16) and n_q >= 64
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
            prescale_q,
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
