"""Mamba-2 State-Space Duality (SSD) Chunked Selective Scan in Pure Triton.

Implements the exact parallel chunked Mamba-2 / Gated Linear Recurrence algorithm:
    h_t = exp(dt_t * A_h) * h_{t-1} + x_t (x) (dt_t * B_t)
    y_t = <h_t, C_t> + D_h * x_t

Two-stage Tensor Core (HMMA) + MUFU.EX2 decomposition:
  - Stage 1 (``_ssd_chunk_intra_and_state_kernel``): Parallel across all ``(B, H, n_chunks)``.
    Computes intra-chunk causal attention output ``y_intra`` and chunk final state ``[P, N]``
    using Tensor Core HMMA and exact FP32 ``exp2`` decay factors.
  - Stage 2 (``_ssd_inter_chunk_pass_kernel``): Scans inter-chunk decaying states across
    chunks in registers (only ``L // chunk_size`` steps) and fuses inter-chunk outputs +
    optional ``D * x`` skip connection in ONE pass.

Zero Python time-step loops, O(L) memory, zero atomics, zero f64, 0 spills.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .capture import capture
from .cpp_launcher import fast_launch_cubin, get_scratch_tensor


@triton.jit
def _ssd_chunk_intra_and_state_kernel(
    X,
    Dt,
    A,
    B_mat,
    C_mat,
    Y_intra,
    ChunkStates,
    ChunkCumsum,
    B_SZ,
    L,
    H,
    G,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_dtb,
    stride_dtl,
    stride_dth,
    stride_bb,
    stride_bl,
    stride_bg,
    stride_bn,
    stride_cb,
    stride_cl,
    stride_cg,
    stride_cn,
    stride_yb,
    stride_yl,
    stride_yh,
    stride_yp,
    N_CHUNKS,
    CHUNK_SIZE: tl.constexpr,
    P: tl.constexpr,
    N_STATE: tl.constexpr,
):
    """Stage 1: Parallel intra-chunk causal HMMA output & chunk terminal state [P, N_STATE]."""
    tl.static_assert((CHUNK_SIZE == 32) or (CHUNK_SIZE == 64))
    tl.static_assert((P == 16) or (P == 32) or (P == 64))
    tl.static_assert((N_STATE == 16) or (N_STATE == 32) or (N_STATE == 64))

    bh = tl.program_id(0)
    c_idx = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H
    g_idx = h_idx // (H // G)

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_p = tl.max_contiguous(tl.multiple_of(tl.arange(0, P), P), P)
    offs_n = tl.max_contiguous(tl.multiple_of(tl.arange(0, N_STATE), N_STATE), N_STATE)
    l_offs = c_idx * CHUNK_SIZE + offs_c

    a_h = tl.load(A + h_idx).to(tl.float32)
    dt_ptrs = (
        Dt
        + tl.cast(b_idx, tl.int64) * stride_dtb
        + tl.cast(l_offs, tl.int64) * stride_dtl
        + tl.cast(h_idx, tl.int64) * stride_dth
    )
    dt_vec = tl.load(dt_ptrs).to(tl.float32)
    dA = dt_vec * a_h
    dA_cs = tl.cumsum(dA, axis=0)
    chunk_total_dA = tl.sum(dA, axis=0)

    # Save dA_cs [B, H, n_chunks, CHUNK_SIZE] for Stage 2 inter-chunk scaling
    cs_base = (tl.cast(bh, tl.int64) * N_CHUNKS + c_idx) * CHUNK_SIZE
    tl.store(ChunkCumsum + cs_base + offs_c, dA_cs)

    x_ptrs = (
        X
        + tl.cast(b_idx, tl.int64) * stride_xb
        + tl.cast(l_offs[:, None], tl.int64) * stride_xl
        + tl.cast(h_idx, tl.int64) * stride_xh
        + offs_p[None, :] * stride_xp
    )
    b_ptrs = (
        B_mat
        + tl.cast(b_idx, tl.int64) * stride_bb
        + tl.cast(l_offs[:, None], tl.int64) * stride_bl
        + tl.cast(g_idx, tl.int64) * stride_bg
        + offs_n[None, :] * stride_bn
    )
    c_ptrs = (
        C_mat
        + tl.cast(b_idx, tl.int64) * stride_cb
        + tl.cast(l_offs[:, None], tl.int64) * stride_cl
        + tl.cast(g_idx, tl.int64) * stride_cg
        + offs_n[None, :] * stride_cn
    )
    x_tile = tl.load(x_ptrs)
    b_tile = tl.load(b_ptrs)
    c_tile = tl.load(c_ptrs)

    log2e = tl.cast(1.4426950408889634, tl.float32)
    # 1. Intra-chunk causal output: y_intra = ((C @ B^T) * exp(dA_cs_i - dA_cs_j) * dt_j) @ X
    cb = tl.dot(c_tile, tl.trans(b_tile))
    causal = offs_c[:, None] >= offs_c[None, :]
    diff = tl.where(causal, dA_cs[:, None] - dA_cs[None, :], tl.cast(-1.0e9, tl.float32))
    decay = tl.where(causal, tl.math.exp2(diff * log2e), tl.cast(0.0, tl.float32))
    attn = (cb * decay * dt_vec[None, :]).to(x_tile.dtype)
    y_intra = tl.dot(attn, x_tile)

    y_ptrs = (
        Y_intra
        + tl.cast(b_idx, tl.int64) * stride_yb
        + tl.cast(l_offs[:, None], tl.int64) * stride_yl
        + tl.cast(h_idx, tl.int64) * stride_yh
        + offs_p[None, :] * stride_yp
    )
    tl.store(y_ptrs, y_intra)

    # 2. Chunk terminal state [P, N_STATE]: X^T @ (B * exp(total_dA - dA_cs) * dt)
    tail_scale = tl.math.exp2((chunk_total_dA - dA_cs) * log2e) * dt_vec
    b_scaled = (b_tile.to(tl.float32) * tail_scale[:, None]).to(x_tile.dtype)
    state = tl.dot(tl.trans(x_tile), b_scaled)

    st_base = (tl.cast(bh, tl.int64) * N_CHUNKS + c_idx) * P * N_STATE
    tl.store(ChunkStates + st_base + offs_p[:, None] * N_STATE + offs_n[None, :], state)


@triton.jit
def _ssd_inter_chunk_pass_kernel(
    X,
    C_mat,
    D_skip,
    Y_intra,
    ChunkStates,
    ChunkCumsum,
    Out,
    H,
    G,
    stride_xb,
    stride_xl,
    stride_xh,
    stride_xp,
    stride_cb,
    stride_cl,
    stride_cg,
    stride_cn,
    stride_yb,
    stride_yl,
    stride_yh,
    stride_yp,
    stride_ob,
    stride_ol,
    stride_oh,
    stride_op,
    N_CHUNKS,
    CHUNK_SIZE: tl.constexpr,
    P: tl.constexpr,
    N_STATE: tl.constexpr,
    HAS_D: tl.constexpr,
):
    """Stage 2: Sequential inter-chunk state recurrence in registers + fused output write."""
    tl.static_assert((CHUNK_SIZE == 32) or (CHUNK_SIZE == 64))
    tl.static_assert((P == 16) or (P == 32) or (P == 64))
    tl.static_assert((N_STATE == 16) or (N_STATE == 32) or (N_STATE == 64))

    bh = tl.program_id(0)
    b_idx = bh // H
    h_idx = bh % H
    g_idx = h_idx // (H // G)

    offs_c = tl.arange(0, CHUNK_SIZE)
    offs_p = tl.max_contiguous(tl.multiple_of(tl.arange(0, P), P), P)
    offs_n = tl.max_contiguous(tl.multiple_of(tl.arange(0, N_STATE), N_STATE), N_STATE)
    log2e = tl.cast(1.4426950408889634, tl.float32)
    d_val = tl.load(D_skip + h_idx).to(tl.float32) if HAS_D else tl.cast(0.0, tl.float32)

    # Running recurrent state h [P, N_STATE] kept entirely in FP32 registers across chunks!
    state = tl.zeros((P, N_STATE), dtype=tl.float32)

    for c_idx in range(0, N_CHUNKS):
        l_offs = c_idx * CHUNK_SIZE + offs_c
        cs_base = (tl.cast(bh, tl.int64) * N_CHUNKS + c_idx) * CHUNK_SIZE
        dA_cs = tl.load(ChunkCumsum + cs_base + offs_c)
        chunk_total_dA = tl.load(ChunkCumsum + cs_base + (CHUNK_SIZE - 1))

        y_ptrs = (
            Y_intra
            + tl.cast(b_idx, tl.int64) * stride_yb
            + tl.cast(l_offs[:, None], tl.int64) * stride_yl
            + tl.cast(h_idx, tl.int64) * stride_yh
            + offs_p[None, :] * stride_yp
        )
        y_val = tl.load(y_ptrs).to(tl.float32)

        if c_idx > 0:
            c_ptrs = (
                C_mat
                + tl.cast(b_idx, tl.int64) * stride_cb
                + tl.cast(l_offs[:, None], tl.int64) * stride_cl
                + tl.cast(g_idx, tl.int64) * stride_cg
                + offs_n[None, :] * stride_cn
            )
            c_tile = tl.load(c_ptrs)
            c_decay = (c_tile.to(tl.float32) * tl.math.exp2(dA_cs * log2e)[:, None]).to(c_tile.dtype)
            # y_inter [CHUNK_SIZE, P] = c_decay [CHUNK_SIZE, N_STATE] @ state^T [N_STATE, P]
            y_val += tl.dot(c_decay, tl.trans(state.to(c_tile.dtype)))

        if HAS_D:
            x_ptrs = (
                X
                + tl.cast(b_idx, tl.int64) * stride_xb
                + tl.cast(l_offs[:, None], tl.int64) * stride_xl
                + tl.cast(h_idx, tl.int64) * stride_xh
                + offs_p[None, :] * stride_xp
            )
            y_val += d_val * tl.load(x_ptrs).to(tl.float32)

        o_ptrs = (
            Out
            + tl.cast(b_idx, tl.int64) * stride_ob
            + tl.cast(l_offs[:, None], tl.int64) * stride_ol
            + tl.cast(h_idx, tl.int64) * stride_oh
            + offs_p[None, :] * stride_op
        )
        tl.store(o_ptrs, y_val)

        st_base = (tl.cast(bh, tl.int64) * N_CHUNKS + c_idx) * P * N_STATE
        c_state = tl.load(ChunkStates + st_base + offs_p[:, None] * N_STATE + offs_n[None, :])
        chunk_decay = tl.math.exp2(chunk_total_dA * log2e)
        state = state * chunk_decay + c_state


def ssd_chunk_scan(x, dt, a, b_mat, c_mat, *, d_skip=None, chunk_size=64):
    """Execute Mamba-2 SSD Chunked Selective Scan on ``x [B, L, H, P]``.

    Automatically pads non-multiple ``L`` to ``chunk_size`` with zero ``dt`` and slices back.
    """
    if x.ndim != 4 or dt.ndim != 3 or b_mat.ndim != 4 or c_mat.ndim != 4:
        raise ValueError("ssd_chunk_scan expects x[B,L,H,P], dt[B,L,H], A[H], B[B,L,G,N], C[B,L,G,N]")
    bsz, seq_len, n_heads, head_dim = x.shape
    n_groups = b_mat.shape[2]
    d_state = b_mat.shape[3]
    if chunk_size not in (32, 64):
        raise ValueError("chunk_size must be 32 or 64")
    if head_dim not in (16, 32, 64) or d_state not in (16, 32, 64):
        raise ValueError("ssd_chunk_scan supports head_dim P and state_dim N in {16, 32, 64}")
    if n_heads % n_groups != 0:
        raise ValueError("H must be divisible by G")

    pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad_len > 0:
        x_in = F.pad(x, (0, 0, 0, 0, 0, pad_len)).contiguous()
        dt_in = F.pad(dt, (0, 0, 0, pad_len)).contiguous()
        b_in = F.pad(b_mat, (0, 0, 0, 0, 0, pad_len)).contiguous()
        c_in = F.pad(c_mat, (0, 0, 0, 0, 0, pad_len)).contiguous()
    else:
        x_in = x if x.is_contiguous() else x.contiguous()
        dt_in = dt if dt.is_contiguous() else dt.contiguous()
        b_in = b_mat if b_mat.is_contiguous() else b_mat.contiguous()
        c_in = c_mat if c_mat.is_contiguous() else c_mat.contiguous()

    a_c = a if (a.dtype == torch.float32 and a.is_contiguous()) else a.float().contiguous()
    has_d = d_skip is not None
    d_c = (
        (d_skip if (d_skip.dtype == torch.float32 and d_skip.is_contiguous()) else d_skip.float().contiguous())
        if has_d
        else a_c
    )

    l_pad = x_in.shape[1]
    n_chunks = l_pad // chunk_size
    device = x_in.device

    y_intra = get_scratch_tensor("ssd_y_intra", (bsz, l_pad, n_heads, head_dim), device, x_in.dtype)
    chunk_states = get_scratch_tensor(
        "ssd_states", (bsz * n_heads, n_chunks, head_dim, d_state), device, torch.float32
    )
    chunk_cumsum = get_scratch_tensor(
        "ssd_cumsum", (bsz * n_heads, n_chunks, chunk_size), device, torch.float32
    )
    out = torch.empty((bsz, l_pad, n_heads, head_dim), device=device, dtype=x_in.dtype)

    grid1 = (bsz * n_heads, n_chunks)
    args1 = (
        x_in,
        dt_in,
        a_c,
        b_in,
        c_in,
        y_intra,
        chunk_states,
        chunk_cumsum,
        bsz,
        l_pad,
        n_heads,
        n_groups,
        *x_in.stride(),
        *dt_in.stride(),
        *b_in.stride(),
        *c_in.stride(),
        *y_intra.stride(),
        n_chunks,
        chunk_size,
        head_dim,
        d_state,
    )
    key1 = ("ssd_s1", x_in.dtype, dt_in.dtype, a_c.dtype, b_in.dtype, c_in.dtype, chunk_size, head_dim, d_state)
    warps = 4
    if not fast_launch_cubin(
        key1, _ssd_chunk_intra_and_state_kernel, grid1, args1, num_warps=warps, num_stages=2, label="ssd-chunk-s1"
    ):
        c1 = _ssd_chunk_intra_and_state_kernel[grid1](*args1, num_warps=warps, num_stages=2)
        capture(c1, "ssd-chunk-s1")

    grid2 = (bsz * n_heads,)
    args2 = (
        x_in,
        c_in,
        d_c,
        y_intra,
        chunk_states,
        chunk_cumsum,
        out,
        n_heads,
        n_groups,
        *x_in.stride(),
        *c_in.stride(),
        *y_intra.stride(),
        *out.stride(),
        n_chunks,
        chunk_size,
        head_dim,
        d_state,
        has_d,
    )
    key2 = ("ssd_s2", x_in.dtype, c_in.dtype, d_c.dtype, chunk_size, head_dim, d_state, has_d)
    if not fast_launch_cubin(
        key2, _ssd_inter_chunk_pass_kernel, grid2, args2, num_warps=warps, num_stages=2, label="ssd-chunk-s2"
    ):
        c2 = _ssd_inter_chunk_pass_kernel[grid2](*args2, num_warps=warps, num_stages=2)
        capture(c2, "ssd-chunk-s2")

    return out[:, :seq_len] if pad_len > 0 else out
