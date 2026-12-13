"""Bandwidth-optimal Decode GEMV & Small-M Skinny GEMM kernels (M <= 16) + Fused SwiGLU-GEMV + W8A16 FP8.

Designed specifically for autoregressive LLM decode (M = 1..16) where 2D Tensor Core GEMM tiles
(BM=64/128) waste >90% of rows and suffer severe wave quantization. Features:
- Layout-aware 100% coalesced LDG.128 memory streaming for both row-major B [K, N] and
  col-major B = W.T [N, K].T (PyTorch nn.Linear weights)
- Deterministic 2-stage Split-K reduction (zero atomic_add, CUDA Graph safe)
- Fused Bias, MUFU.TANH GELU, Residual, and Gate+Up+SwiGLU epilogues
- Ada sm_89 W8A16 FP8 (float8_e4m3fn) weight decode GEMV (2x memory bandwidth speedup)
- Transparent C++ CUBIN v3 fast-dispatch cache (zero Python launch overhead in Event mode)
"""

import functools

import torch
import triton
import triton.language as tl

from .capture import capture
from .cpp_launcher import fast_launch_cubin, get_scratch_tensor
from .fp8_emul import fp8_e4m3fn_u8_to_dtype, fp8_e4m3fn_u8_to_fp16
from .launch import bind_compiled_kernel, device_profile, needs_fp8_u8_emul
from .matmul import _gelu_act

LOG2E = 1.4426950408889634
NEG_LOG2E = -1.4426950408889634
MAX_GEMV_SPLITS = 16


@functools.lru_cache(maxsize=512)
def choose_gemv_split_k(n, k, bn, bk, num_sms, split_k="auto"):
    """Select Split-K factor for GEMV to saturate GPU SMs while amortizing Stage-2 reduce."""
    k_tiles = max(1, (k + bk - 1) // bk)
    if split_k is False or split_k == 1 or k_tiles < 4:
        return 1
    if isinstance(split_k, int) and not isinstance(split_k, bool):
        if split_k < 1:
            raise ValueError("split_k must be 'auto', False, or a positive integer")
        return max(1, min(split_k, k_tiles, MAX_GEMV_SPLITS))
    if split_k != "auto":
        raise ValueError(f"Unsupported split_k policy: {split_k!r}")
    n_tiles = max(1, (n + bn - 1) // bn)
    if n_tiles >= num_sms:
        return 1
    # Target ~2 waves across SMs for GDDR6/HBM latency hiding, keeping >= 4 K-tiles per split.
    target = (2 * num_sms + n_tiles - 1) // n_tiles
    max_useful = min(k_tiles // 4, MAX_GEMV_SPLITS)
    return max(1, min(target, max_useful))


# =============================================================================
# 1. Row-major B [K, N] (stride_bn == 1) M=1 & Small-M (M <= 16) GEMV
# =============================================================================


@triton.jit
def _gemv_m1_rowmajor_b(
    A,
    B,
    ScaleB,
    Bias,
    Residual,
    Out,
    N,
    K,
    stride_bk,
    stride_bn,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_SCALE_B: tl.constexpr,
    PER_COL_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    FAST_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_B: tl.constexpr = False,
    FP8_U8_EMUL: tl.constexpr = False,
):
    """M=1 row-major B [K, N] Split-K GEMV with 100% coalesced LDG.128 along N.

    When SPLIT_K == 1, writes directly to Out with fused ScaleB/Bias/GELU/Residual.
    When SPLIT_K > 1, writes deterministic FP32 partial [SPLIT_K, N] into Out.
    Supports FP16/BF16 and float8_e4m3fn B weights with exact FP32 accumulation.
    """
    tl.static_assert(BN >= 16)
    tl.static_assert(BK >= 16)
    tl.static_assert(SPLIT_K >= 1)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(stride_bn == 1)

    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BK)

    k_tiles_total = tl.cdiv(K, BK)
    k_tiles_per_split = tl.cdiv(k_tiles_total, SPLIT_K)
    tile_start = pid_k * k_tiles_per_split
    tile_end = tl.minimum(k_tiles_total, tile_start + k_tiles_per_split)

    acc = tl.zeros((BN,), dtype=tl.float32)

    if tile_start < tile_end:
        full_tiles = K // BK
        interior_end = tl.minimum(tile_end, full_tiles)

        a_ptr = A + tile_start * BK + offs_k
        b_ptr = (
            B
            + tl.cast(tile_start * BK + offs_k[:, None], tl.int64) * stride_bk
            + tl.cast(offs_n[None, :], tl.int64)
        )
        b_step = tl.cast(BK, tl.int64) * stride_bk

        for _ in range(tile_start, interior_end):
            a_vec = tl.load(a_ptr).to(tl.float32)
            if EVEN_N:
                b_raw = tl.load(b_ptr, eviction_policy="evict_first") if EVICT_B else tl.load(b_ptr)
            else:
                if EVICT_B:
                    b_raw = tl.load(b_ptr, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                else:
                    b_raw = tl.load(b_ptr, mask=mask_n[None, :], other=0)
            b_tile = (fp8_e4m3fn_u8_to_fp16(b_raw) if FP8_U8_EMUL else b_raw).to(tl.float32)
            acc += tl.sum(a_vec[:, None] * b_tile, axis=0)
            a_ptr += BK
            b_ptr += b_step

        for t_idx in range(interior_end, tile_end):
            k_cur = t_idx * BK + offs_k
            mask_k = k_cur < K
            a_vec = tl.load(a_ptr, mask=mask_k, other=0.0).to(tl.float32)
            b_mask = mask_k[:, None] if EVEN_N else (mask_k[:, None] & mask_n[None, :])
            if EVICT_B:
                b_raw = tl.load(b_ptr, mask=b_mask, other=0, eviction_policy="evict_first")
            else:
                b_raw = tl.load(b_ptr, mask=b_mask, other=0)
            b_tile = (fp8_e4m3fn_u8_to_fp16(b_raw) if FP8_U8_EMUL else b_raw).to(tl.float32)
            acc += tl.sum(a_vec[:, None] * b_tile, axis=0)
            a_ptr += BK
            b_ptr += b_step

    if SPLIT_K == 1:
        if HAS_SCALE_B:
            if PER_COL_B:
                sb = tl.load(ScaleB + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            else:
                sb = tl.load(ScaleB).to(tl.float32)
            acc = acc * sb
        if HAS_BIAS:
            acc += tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        if GELU:
            acc = _gelu_act(acc, FAST_GELU)
        if HAS_RESIDUAL:
            acc += tl.load(Residual + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        if EVEN_N:
            tl.store(Out + offs_n, acc)
        else:
            tl.store(Out + offs_n, acc, mask=mask_n)
    else:
        part_ptr = Out + tl.cast(pid_k, tl.int64) * N + offs_n
        if EVEN_N:
            tl.store(part_ptr, acc)
        else:
            tl.store(part_ptr, acc, mask=mask_n)


@triton.jit
def _gemv_smallm_rowmajor_b(
    A,
    B,
    ScaleB,
    Bias,
    Residual,
    Out,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_rm,
    stride_rn,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_SCALE_B: tl.constexpr,
    PER_COL_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    FAST_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_B: tl.constexpr = False,
    FP8_U8_EMUL: tl.constexpr = False,
):
    """Unified Small-M (1 <= M <= 16) Tensor Core Split-K Skinny GEMM for row-major B [K, N].

    Pads M strictly to 16 (minimum HMMA row size), uses LDGSTS.128 async software pipelining
    and Tensor Core HMMA (avoiding SIMT FP32 issue bottlenecks on L2-resident weights), and
    shares each coalesced B tile across all M batch items in registers.
    """
    tl.static_assert(BN >= 16)
    tl.static_assert(BK >= 16)
    tl.static_assert(SPLIT_K >= 1)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(stride_ak == 1)
    tl.assume(stride_bn == 1)

    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = tl.arange(0, 16)
    mask_m = offs_m < M
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BK)

    k_tiles_total = tl.cdiv(K, BK)
    k_tiles_per_split = tl.cdiv(k_tiles_total, SPLIT_K)
    tile_start = pid_k * k_tiles_per_split
    tile_end = tl.minimum(k_tiles_total, tile_start + k_tiles_per_split)

    acc = tl.zeros((16, BN), dtype=tl.float32)

    if tile_start < tile_end:
        full_tiles = K // BK
        interior_end = tl.minimum(tile_end, full_tiles)

        a_ptr = (
            A
            + tl.cast(offs_m[:, None], tl.int64) * stride_am
            + tl.cast(tile_start * BK + offs_k[None, :], tl.int64)
        )
        b_ptr = (
            B
            + tl.cast(tile_start * BK + offs_k[:, None], tl.int64) * stride_bk
            + tl.cast(offs_n[None, :], tl.int64)
        )
        b_step = tl.cast(BK, tl.int64) * stride_bk

        for _ in range(tile_start, interior_end):
            a_tile = tl.load(a_ptr, mask=mask_m[:, None], other=0.0)
            if EVEN_N:
                b_raw = tl.load(b_ptr, eviction_policy="evict_first") if EVICT_B else tl.load(b_ptr)
            else:
                if EVICT_B:
                    b_raw = tl.load(b_ptr, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                else:
                    b_raw = tl.load(b_ptr, mask=mask_n[None, :], other=0)
            b_tile = fp8_e4m3fn_u8_to_dtype(b_raw, a_tile.dtype) if FP8_U8_EMUL else b_raw.to(a_tile.dtype)
            acc = tl.dot(a_tile, b_tile, acc)
            a_ptr += BK
            b_ptr += b_step

        for t_idx in range(interior_end, tile_end):
            k_cur = t_idx * BK + offs_k
            mask_k = k_cur < K
            a_tile = tl.load(a_ptr, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b_mask = mask_k[:, None] if EVEN_N else (mask_k[:, None] & mask_n[None, :])
            if EVICT_B:
                b_raw = tl.load(b_ptr, mask=b_mask, other=0, eviction_policy="evict_first")
            else:
                b_raw = tl.load(b_ptr, mask=b_mask, other=0)
            b_tile = fp8_e4m3fn_u8_to_dtype(b_raw, a_tile.dtype) if FP8_U8_EMUL else b_raw.to(a_tile.dtype)
            acc = tl.dot(a_tile, b_tile, acc)
            a_ptr += BK
            b_ptr += b_step

    out_mask = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        if HAS_SCALE_B:
            if PER_COL_B:
                sb = tl.load(ScaleB + offs_n, mask=mask_n, other=1.0).to(tl.float32)[None, :]
            else:
                sb = tl.load(ScaleB).to(tl.float32)
            acc = acc * sb
        if HAS_BIAS:
            acc += tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        if GELU:
            acc = _gelu_act(acc, FAST_GELU)
        if HAS_RESIDUAL:
            res = tl.load(
                Residual
                + tl.cast(offs_m[:, None], tl.int64) * stride_rm
                + tl.cast(offs_n[None, :], tl.int64) * stride_rn,
                mask=out_mask,
                other=0.0,
            ).to(tl.float32)
            acc += res
        tl.store(
            Out + tl.cast(offs_m[:, None], tl.int64) * N + tl.cast(offs_n[None, :], tl.int64),
            acc,
            mask=out_mask,
        )
    else:
        part_base = tl.cast(pid_k, tl.int64) * M * N
        tl.store(
            Out
            + part_base
            + tl.cast(offs_m[:, None], tl.int64) * N
            + tl.cast(offs_n[None, :], tl.int64),
            acc,
            mask=out_mask,
        )


# =============================================================================
# 2. Col-major B [K, N] (B = W_nk.T, stride_bk == 1, PyTorch nn.Linear layout)
# =============================================================================


@triton.jit
def _gemv_m1_colmajor_b(
    A,
    B,
    ScaleB,
    Bias,
    Residual,
    Out,
    N,
    K,
    stride_bn,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_SCALE_B: tl.constexpr,
    PER_COL_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    FAST_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    FP8_U8_EMUL: tl.constexpr = False,
):
    """M=1 col-major B (W_nk [N, K].T) GEMV with 100% coalesced LDG.128 along K."""
    tl.static_assert(BN >= 1)
    tl.static_assert(BK >= 32)
    tl.static_assert(SPLIT_K >= 1)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(stride_bn > 0)

    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

    k_tiles_total = tl.cdiv(K, BK)
    k_tiles_per_split = tl.cdiv(k_tiles_total, SPLIT_K)
    tile_start = pid_k * k_tiles_per_split
    tile_end = tl.minimum(k_tiles_total, tile_start + k_tiles_per_split)

    acc = tl.zeros((BN,), dtype=tl.float32)

    if tile_start < tile_end:
        full_tiles = K // BK
        interior_end = tl.minimum(tile_end, full_tiles)
        a_ptr = A + tile_start * BK + offs_k
        b_ptr = (
            B
            + tl.cast(offs_n[:, None], tl.int64) * stride_bn
            + tl.cast(tile_start * BK + offs_k[None, :], tl.int64)
        )
        for _ in range(tile_start, interior_end):
            a_vec = tl.load(a_ptr).to(tl.float32)
            b_raw = tl.load(b_ptr, mask=mask_n[:, None], other=0, eviction_policy="evict_first")
            b_tile = (fp8_e4m3fn_u8_to_fp16(b_raw) if FP8_U8_EMUL else b_raw).to(tl.float32)
            acc += tl.sum(b_tile * a_vec[None, :], axis=1)
            a_ptr += BK
            b_ptr += BK

        for t_idx in range(interior_end, tile_end):
            k_cur = t_idx * BK + offs_k
            mask_k = k_cur < K
            a_vec = tl.load(a_ptr, mask=mask_k, other=0.0).to(tl.float32)
            b_raw = tl.load(
                b_ptr,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            b_tile = (fp8_e4m3fn_u8_to_fp16(b_raw) if FP8_U8_EMUL else b_raw).to(tl.float32)
            acc += tl.sum(b_tile * a_vec[None, :], axis=1)
            a_ptr += BK
            b_ptr += BK

    if SPLIT_K == 1:
        if HAS_SCALE_B:
            if PER_COL_B:
                sb = tl.load(ScaleB + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            else:
                sb = tl.load(ScaleB).to(tl.float32)
            acc = acc * sb
        if HAS_BIAS:
            acc += tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        if GELU:
            acc = _gelu_act(acc, FAST_GELU)
        if HAS_RESIDUAL:
            acc += tl.load(Residual + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(Out + offs_n, acc, mask=mask_n)
    else:
        part_ptr = Out + tl.cast(pid_k, tl.int64) * N + offs_n
        tl.store(part_ptr, acc, mask=mask_n)


# =============================================================================
# 3. Deterministic 2D Vectorized Split-K Reduce (LDG.128, zero atomic_add)
# =============================================================================


@triton.jit
def _gemv_splitk_reduce(
    Partial,
    ScaleB,
    Bias,
    Residual,
    Out,
    M,
    N,
    stride_rm,
    stride_rn,
    SPLIT_K: tl.constexpr,
    SPLIT_PAD: tl.constexpr,
    BN: tl.constexpr,
    HAS_SCALE_B: tl.constexpr,
    PER_COL_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    FAST_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """Single-shot 2D vectorized reduction over [SPLIT_K, M, N] -> [M, N] + fused epilogue."""
    tl.static_assert(BN >= 16)
    tl.static_assert(SPLIT_K >= 1)
    tl.static_assert(SPLIT_PAD >= SPLIT_K)
    tl.assume(M > 0)
    tl.assume(N > 0)

    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    mask_n = offs_n < N
    offs_s = tl.arange(0, SPLIT_PAD)
    mask_s = offs_s < SPLIT_K

    part_ptrs = (
        Partial
        + tl.cast(offs_s[:, None], tl.int64) * (tl.cast(M, tl.int64) * N)
        + tl.cast(pid_m, tl.int64) * N
        + tl.cast(offs_n[None, :], tl.int64)
    )
    vals = tl.load(part_ptrs, mask=mask_s[:, None] & mask_n[None, :], other=0.0)
    acc = tl.sum(vals, axis=0)

    if HAS_SCALE_B:
        if PER_COL_B:
            sb = tl.load(ScaleB + offs_n, mask=mask_n, other=1.0).to(tl.float32)
        else:
            sb = tl.load(ScaleB).to(tl.float32)
        acc = acc * sb
    if HAS_BIAS:
        acc += tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    if GELU:
        acc = _gelu_act(acc, FAST_GELU)
    if HAS_RESIDUAL:
        res = tl.load(
            Residual
            + tl.cast(pid_m, tl.int64) * stride_rm
            + tl.cast(offs_n, tl.int64) * stride_rn,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        acc += res
    tl.store(Out + tl.cast(pid_m, tl.int64) * N + offs_n, acc, mask=mask_n)


# =============================================================================
# 4. Fused Gate + Up + SwiGLU Decode GEMV (zero gate/up HBM intermediate!)
# =============================================================================


@triton.jit
def _gemv_swiglu_m1_rowmajor(
    A,
    W_gate_up,
    ScaleGU,
    Out,
    N,
    K,
    stride_wk,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    PER_COL_SCALE: tl.constexpr,
    EVEN_N: tl.constexpr,
    FP8_U8_EMUL: tl.constexpr = False,
):
    """Fused M=1 Gate+Up+SwiGLU GEMV over packed W_gate_up [K, 2*N].

    Reads input activation A [K] ONCE, computes both gate and up accumulators in FP32,
    and when SPLIT_K == 1 applies silu(gate) * up in registers without writing gate/up to HBM.
    """
    tl.static_assert(BN >= 16)
    tl.static_assert(BK >= 16)
    tl.static_assert(SPLIT_K >= 1)
    tl.assume(N > 0)
    tl.assume(K > 0)

    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BK)

    k_tiles_total = tl.cdiv(K, BK)
    k_tiles_per_split = tl.cdiv(k_tiles_total, SPLIT_K)
    tile_start = pid_k * k_tiles_per_split
    tile_end = tl.minimum(k_tiles_total, tile_start + k_tiles_per_split)

    acc_g = tl.zeros((BN,), dtype=tl.float32)
    acc_u = tl.zeros((BN,), dtype=tl.float32)

    if tile_start < tile_end:
        full_tiles = K // BK
        interior_end = tl.minimum(tile_end, full_tiles)
        a_ptr = A + tile_start * BK + offs_k
        wg_ptr = (
            W_gate_up
            + tl.cast(tile_start * BK + offs_k[:, None], tl.int64) * stride_wk
            + tl.cast(offs_n[None, :], tl.int64)
        )
        wu_ptr = wg_ptr + N
        w_step = tl.cast(BK, tl.int64) * stride_wk

        for _ in range(tile_start, interior_end):
            a_vec = tl.load(a_ptr).to(tl.float32)
            if EVEN_N:
                wg_raw = tl.load(wg_ptr, eviction_policy="evict_first")
                wu_raw = tl.load(wu_ptr, eviction_policy="evict_first")
            else:
                wg_raw = tl.load(wg_ptr, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                wu_raw = tl.load(wu_ptr, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
            wg = (fp8_e4m3fn_u8_to_fp16(wg_raw) if FP8_U8_EMUL else wg_raw).to(tl.float32)
            wu = (fp8_e4m3fn_u8_to_fp16(wu_raw) if FP8_U8_EMUL else wu_raw).to(tl.float32)
            acc_g += tl.sum(a_vec[:, None] * wg, axis=0)
            acc_u += tl.sum(a_vec[:, None] * wu, axis=0)
            a_ptr += BK
            wg_ptr += w_step
            wu_ptr += w_step

        for t_idx in range(interior_end, tile_end):
            k_cur = t_idx * BK + offs_k
            mask_k = k_cur < K
            a_vec = tl.load(a_ptr, mask=mask_k, other=0.0).to(tl.float32)
            w_mask = mask_k[:, None] if EVEN_N else (mask_k[:, None] & mask_n[None, :])
            wg_raw = tl.load(wg_ptr, mask=w_mask, other=0, eviction_policy="evict_first")
            wu_raw = tl.load(wu_ptr, mask=w_mask, other=0, eviction_policy="evict_first")
            wg = (fp8_e4m3fn_u8_to_fp16(wg_raw) if FP8_U8_EMUL else wg_raw).to(tl.float32)
            wu = (fp8_e4m3fn_u8_to_fp16(wu_raw) if FP8_U8_EMUL else wu_raw).to(tl.float32)
            acc_g += tl.sum(a_vec[:, None] * wg, axis=0)
            acc_u += tl.sum(a_vec[:, None] * wu, axis=0)
            a_ptr += BK
            wg_ptr += w_step
            wu_ptr += w_step

    if SPLIT_K == 1:
        if HAS_SCALE:
            if PER_COL_SCALE:
                sg = tl.load(ScaleGU + offs_n, mask=mask_n, other=1.0).to(tl.float32)
                su = tl.load(ScaleGU + N + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            else:
                sg = tl.load(ScaleGU).to(tl.float32)
                su = sg
            acc_g = acc_g * sg
            acc_u = acc_u * su
        one = tl.cast(1.0, tl.float32)
        neg_log2e = tl.cast(-1.4426950408889634, tl.float32)
        sig = one / (one + tl.math.exp2(acc_g * neg_log2e))
        out = (acc_g * sig) * acc_u
        if EVEN_N:
            tl.store(Out + offs_n, out)
        else:
            tl.store(Out + offs_n, out, mask=mask_n)
    else:
        part_base = tl.cast(pid_k, tl.int64) * (2 * N)
        if EVEN_N:
            tl.store(Out + part_base + offs_n, acc_g)
            tl.store(Out + part_base + N + offs_n, acc_u)
        else:
            tl.store(Out + part_base + offs_n, acc_g, mask=mask_n)
            tl.store(Out + part_base + N + offs_n, acc_u, mask=mask_n)


@triton.jit
def _gemv_swiglu_tc_rowmajor(
    A,
    W_gate_up,
    ScaleGU,
    Out,
    N,
    K,
    stride_wk,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    PER_COL_SCALE: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_B: tl.constexpr = False,
    FP8_U8_EMUL: tl.constexpr = False,
):
    """Tensor Core HMMA Fused M=1 Gate+Up+SwiGLU GEMV over packed W_gate_up [K, 2*N].

    Uses 16xBN HMMA + LDGSTS.128 async software pipelining (avoiding SIMT FP32 issue limits
    on L2-resident weights) with bit-exact FP8->FP16/BF16 W8A16 cast and zero HBM intermediate.
    """
    tl.static_assert(BN >= 16)
    tl.static_assert(BK >= 16)
    tl.static_assert(SPLIT_K >= 1)
    tl.assume(N > 0)
    tl.assume(K > 0)

    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = tl.arange(0, 16)
    mask_m = offs_m < 1
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    mask_n = offs_n < N
    offs_k = tl.arange(0, BK)

    k_tiles_total = tl.cdiv(K, BK)
    k_tiles_per_split = tl.cdiv(k_tiles_total, SPLIT_K)
    tile_start = pid_k * k_tiles_per_split
    tile_end = tl.minimum(k_tiles_total, tile_start + k_tiles_per_split)

    acc_g = tl.zeros((16, BN), dtype=tl.float32)
    acc_u = tl.zeros((16, BN), dtype=tl.float32)

    if tile_start < tile_end:
        full_tiles = K // BK
        interior_end = tl.minimum(tile_end, full_tiles)
        a_ptr = A + tl.cast(offs_m[:, None], tl.int64) * K + tl.cast(tile_start * BK + offs_k[None, :], tl.int64)
        wg_ptr = (
            W_gate_up
            + tl.cast(tile_start * BK + offs_k[:, None], tl.int64) * stride_wk
            + tl.cast(offs_n[None, :], tl.int64)
        )
        wu_ptr = wg_ptr + N
        w_step = tl.cast(BK, tl.int64) * stride_wk

        for _ in range(tile_start, interior_end):
            a_tile = tl.load(a_ptr, mask=mask_m[:, None], other=0.0)
            if EVEN_N:
                if EVICT_B:
                    wg_raw = tl.load(wg_ptr, eviction_policy="evict_first")
                    wu_raw = tl.load(wu_ptr, eviction_policy="evict_first")
                else:
                    wg_raw = tl.load(wg_ptr)
                    wu_raw = tl.load(wu_ptr)
            else:
                if EVICT_B:
                    wg_raw = tl.load(wg_ptr, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                    wu_raw = tl.load(wu_ptr, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                else:
                    wg_raw = tl.load(wg_ptr, mask=mask_n[None, :], other=0)
                    wu_raw = tl.load(wu_ptr, mask=mask_n[None, :], other=0)
            wg = fp8_e4m3fn_u8_to_dtype(wg_raw, a_tile.dtype) if FP8_U8_EMUL else wg_raw.to(a_tile.dtype)
            wu = fp8_e4m3fn_u8_to_dtype(wu_raw, a_tile.dtype) if FP8_U8_EMUL else wu_raw.to(a_tile.dtype)
            acc_g = tl.dot(a_tile, wg, acc_g)
            acc_u = tl.dot(a_tile, wu, acc_u)
            a_ptr += BK
            wg_ptr += w_step
            wu_ptr += w_step

        for t_idx in range(interior_end, tile_end):
            k_cur = t_idx * BK + offs_k
            mask_k = k_cur < K
            a_tile = tl.load(a_ptr, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w_mask = mask_k[:, None] if EVEN_N else (mask_k[:, None] & mask_n[None, :])
            if EVICT_B:
                wg_raw = tl.load(wg_ptr, mask=w_mask, other=0, eviction_policy="evict_first")
                wu_raw = tl.load(wu_ptr, mask=w_mask, other=0, eviction_policy="evict_first")
            else:
                wg_raw = tl.load(wg_ptr, mask=w_mask, other=0)
                wu_raw = tl.load(wu_ptr, mask=w_mask, other=0)
            wg = fp8_e4m3fn_u8_to_dtype(wg_raw, a_tile.dtype) if FP8_U8_EMUL else wg_raw.to(a_tile.dtype)
            wu = fp8_e4m3fn_u8_to_dtype(wu_raw, a_tile.dtype) if FP8_U8_EMUL else wu_raw.to(a_tile.dtype)
            acc_g = tl.dot(a_tile, wg, acc_g)
            acc_u = tl.dot(a_tile, wu, acc_u)
            a_ptr += BK
            wg_ptr += w_step
            wu_ptr += w_step

    out_mask = mask_m[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        if HAS_SCALE:
            if PER_COL_SCALE:
                sg = tl.load(ScaleGU + offs_n, mask=mask_n, other=1.0).to(tl.float32)[None, :]
                su = tl.load(ScaleGU + N + offs_n, mask=mask_n, other=1.0).to(tl.float32)[None, :]
            else:
                sg = tl.load(ScaleGU).to(tl.float32)
                su = sg
            acc_g = acc_g * sg
            acc_u = acc_u * su
        one = tl.cast(1.0, tl.float32)
        neg_log2e = tl.cast(-1.4426950408889634, tl.float32)
        sig = one / (one + tl.math.exp2(acc_g * neg_log2e))
        out = (acc_g * sig) * acc_u
        tl.store(
            Out + tl.cast(offs_m[:, None], tl.int64) * N + tl.cast(offs_n[None, :], tl.int64),
            out,
            mask=out_mask,
        )
    else:
        part_base = tl.cast(pid_k, tl.int64) * (2 * N)
        tl.store(
            Out + part_base + tl.cast(offs_m[:, None], tl.int64) * N + tl.cast(offs_n[None, :], tl.int64),
            acc_g,
            mask=out_mask,
        )
        tl.store(
            Out
            + part_base
            + N
            + tl.cast(offs_m[:, None], tl.int64) * N
            + tl.cast(offs_n[None, :], tl.int64),
            acc_u,
            mask=out_mask,
        )


@triton.jit
def _gemv_swiglu_splitk_reduce(
    Partial,
    ScaleGU,
    Out,
    N,
    SPLIT_K: tl.constexpr,
    SPLIT_PAD: tl.constexpr,
    BN: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    PER_COL_SCALE: tl.constexpr,
):
    """Reduce [SPLIT_K, 2*N] partial and apply fused SwiGLU in registers."""
    tl.static_assert(BN >= 16)
    tl.static_assert(SPLIT_PAD >= SPLIT_K)
    tl.assume(N > 0)

    pid_n = tl.program_id(0)
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    mask_n = offs_n < N
    offs_s = tl.arange(0, SPLIT_PAD)
    mask_s = offs_s < SPLIT_K
    mask = mask_s[:, None] & mask_n[None, :]

    base = tl.cast(offs_s[:, None], tl.int64) * (2 * N) + tl.cast(offs_n[None, :], tl.int64)
    acc_g = tl.sum(tl.load(Partial + base, mask=mask, other=0.0), axis=0)
    acc_u = tl.sum(tl.load(Partial + base + N, mask=mask, other=0.0), axis=0)

    if HAS_SCALE:
        if PER_COL_SCALE:
            sg = tl.load(ScaleGU + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            su = tl.load(ScaleGU + N + offs_n, mask=mask_n, other=1.0).to(tl.float32)
        else:
            sg = tl.load(ScaleGU).to(tl.float32)
            su = sg
        acc_g = acc_g * sg
        acc_u = acc_u * su

    one = tl.cast(1.0, tl.float32)
    neg_log2e = tl.cast(-1.4426950408889634, tl.float32)
    sig = one / (one + tl.math.exp2(acc_g * neg_log2e))
    out = (acc_g * sig) * acc_u
    tl.store(Out + offs_n, out, mask=mask_n)


# =============================================================================
# Python Dispatchers & C++ CUBIN v3 Fast-Path
# =============================================================================


@functools.lru_cache(maxsize=512)
def _select_rowmajor_params(n, k, num_sms, split_k="auto", is_high_bw=False):
    # Architecture-aware high-SM large-SMEM datacenter (A100/H100/B200) policy:
    # Saturates 108+ SMs with 4-stage cp.async Tensor Core HMMA (1,463-1,482 GB/s = 88.8% SOL).
    if is_high_bw and split_k == "auto":
        if 512 <= n <= 1536 and k <= 1536:
            return 16, (64 if k >= 256 else 32), 1, 4, 4
        if 512 <= n <= 1536 and k > 1536:
            ks = min(4, choose_gemv_split_k(n, k, 64, 64, num_sms, split_k))
            return 64, 64, ks, 4, 4
        if n >= 4096 and k < 2048:
            # Wide-N, shallow-K (e.g. Qwen2.5-0.5B up 896x4864): single-kernel 152+ CTAs, zero reduce.
            return 32, (64 if k >= 256 else 32), 1, 4, 4
        if 2048 <= n <= 4096 and k >= 2048:
            ks = min(4, max(1, (k // 64) // 4))
            return 64, 64, ks, 4, 4
        if 4096 < n < 8192 and k >= 2048:
            # Packed 8B QKV (e.g. Qwen3-8B / Llama-3-8B 4096x6144): 192 CTAs (~2 waves on 108 SMs), 4-stage cp.async.
            return 64, 64, 2, 4, 4
        if n == 8192 and k == 2048:
            # Llama-1B up (2048x8192): BN=32 launches 256 CTAs (>2 waves on 108 SMs) with ks=1.
            return 32, 64, 1, 4, 4
        if n >= 8192 and k >= 2048:
            return 64, 64, 1, 4, 4
    # For small-N, small-K projections (e.g. Qwen2.5-0.5B QKV 896x1152 & O 896x896),
    # BN=16 fills ~1 full SM wave in ONE single kernel (SPLIT_K=1) with warps=2, stages=3
    # (L4-verified 2.71x-3.33x Cold / 1.76x-2.10x Graph vs cuBLAS on both T3.4 & T3.9).
    if split_k == "auto" and 512 <= n <= 1536 and k <= 1536:
        bn = 16
        bk = 64 if k >= 256 else 32
        n_tiles = max(1, (n + bn - 1) // bn)
        if n_tiles >= max(1, (num_sms * 3) // 4):
            return bn, bk, 1, 2, 3
        ks = choose_gemv_split_k(n, k, bn, bk, num_sms, split_k)
        return bn, bk, ks, 2, 3
    # Narrow-N, deep-K projections (e.g. Qwen2.5-0.5B down 4864x896): BN=32 with ks=2
    # saturates all 58 SMs with minimal Stage-2 reduce cost (1.04x-1.06x Cold / 3.4x-3.6x Graph).
    if split_k == "auto" and 512 <= n <= 1536 and k > 1536:
        bn = 32
        bk = 64
        ks = min(2, choose_gemv_split_k(n, k, bn, bk, num_sms, split_k))
        return bn, bk, ks, 4, 3
    # Square L2-resident projections (e.g. Llama-3-8B QKV/O 4096x4096): BN=64, BK=32, ks=1
    # halves SMEM per stage for higher CTA occupancy (1.02x-1.04x Cold / 5.0x-5.3x Graph).
    if split_k == "auto" and 2048 <= n <= 4096 and 2048 <= k <= 4096:
        return 64, 32, 1, 4, 3
    # Wide HBM-bound FFN projections (e.g. Llama-3-8B up/gate 4096x14336 / 4096x28672):
    # BN=128 guarantees 128-byte coalesced L2 cacheline bursts even for 1-byte FP8 weights
    # and cuts CTA count in half (~2 full waves on 58 SMs with zero tail wave).
    if split_k == "auto" and n >= 8192 and k >= 2048:
        bn = 128
        bk = 64
        ks = choose_gemv_split_k(n, k, bn, bk, num_sms, split_k)
        return bn, bk, ks, 4, 3
    bn = 64
    bk = 32 if k < 1024 else 64
    ks = choose_gemv_split_k(n, k, bn, bk, num_sms, split_k)
    warps = 4
    stages = 2
    return bn, bk, ks, warps, stages


def _select_colmajor_params(n, k, num_sms, split_k="auto"):
    bn = 8 if n >= 256 else 4
    bk = 256 if k >= 256 else 128
    ks = choose_gemv_split_k(n, k, bn, bk, num_sms, split_k)
    warps = 4
    stages = 2
    return bn, bk, ks, warps, stages


def gemv(
    a,
    b,
    bias=None,
    *,
    activation=None,
    residual=None,
    scale_b=None,
    out=None,
    split_k="auto",
):
    """Execute bandwidth-optimal Decode GEMV / Small-M Skinny GEMM (M <= 16).

    Supports FP16/BF16 activations ``a [M, K]`` with either FP16/BF16 or
    ``float8_e4m3fn`` weights ``b [K, N]`` (both row-major and col-major ``W.T``).
    """
    m, k = a.shape
    n = b.shape[1]
    if m > 16:
        raise ValueError(f"gemv targets small M <= 16, got M={m}")
    a_c = a if a.is_contiguous() else a.contiguous()
    out_buf = torch.empty((m, n), device=a_c.device, dtype=a_c.dtype) if out is None else out
    fast_gelu = a_c.dtype in (torch.float16, torch.bfloat16)
    has_bias = bias is not None
    has_res = residual is not None
    is_gelu = activation == "gelu"
    bias_ptr = bias if has_bias else a_c
    res_ptr = residual if has_res else a_c
    rm, rn = residual.stride() if has_res else (n, 1)

    has_scale = scale_b is not None
    if has_scale:
        if isinstance(scale_b, (int, float)):
            sb_t = torch.tensor([float(scale_b)], device=a_c.device, dtype=torch.float32)
        else:
            sb_t = (
                scale_b
                if (scale_b.dtype == torch.float32 and scale_b.is_contiguous() and scale_b.ndim == 1)
                else scale_b.to(device=a_c.device, dtype=torch.float32).contiguous().reshape(-1)
            )
        per_col_b = sb_t.numel() == n and n > 1
    else:
        sb_t = a_c
        per_col_b = False

    prof = device_profile(a_c.device)
    num_sms = prof.sm_count
    is_high_bw = prof.is_datacenter_high_bw
    is_colmajor_b = b.stride(0) == 1 and b.stride(1) >= k

    if m == 1 and is_colmajor_b:
        fp8_emul = needs_fp8_u8_emul(b)
        b_arg = b.view(torch.uint8) if fp8_emul else b
        bn, bk, ks, warps, stages = _select_colmajor_params(n, k, num_sms, split_k)
        s1_out = (
            out_buf
            if ks == 1
            else get_scratch_tensor("gemv_sk", (ks, m, n), a_c.device, torch.float32)
        )
        grid1 = (triton.cdiv(n, bn), ks)
        args1 = (
            a_c,
            b_arg,
            sb_t,
            bias_ptr,
            res_ptr,
            s1_out,
            n,
            k,
            b_arg.stride(1),
            ks,
            bn,
            bk,
            has_scale,
            per_col_b,
            has_bias,
            is_gelu,
            fast_gelu,
            has_res,
            fp8_emul,
        )
        key1 = (
            "gemv_m1_col",
            a_c.dtype,
            b_arg.dtype,
            sb_t.dtype,
            bias_ptr.dtype,
            res_ptr.dtype,
            s1_out.dtype,
            ks,
            bn,
            bk,
            has_scale,
            per_col_b,
            has_bias,
            is_gelu,
            fast_gelu,
            has_res,
            fp8_emul,
        )
        if not fast_launch_cubin(
            key1, _gemv_m1_colmajor_b, grid1, args1, num_warps=warps, num_stages=stages, label="gemv-m1-col"
        ):
            c1 = _gemv_m1_colmajor_b[grid1](*args1, num_warps=warps, num_stages=stages)
            capture(c1, "gemv-m1-col")
        if ks == 1:
            return out_buf
        split_pad = triton.next_power_of_2(ks)
        bn_r = 64
        grid2 = (triton.cdiv(n, bn_r), m)
        args2 = (
            s1_out,
            sb_t,
            bias_ptr,
            res_ptr,
            out_buf,
            m,
            n,
            rm,
            rn,
            ks,
            split_pad,
            bn_r,
            has_scale,
            per_col_b,
            has_bias,
            is_gelu,
            fast_gelu,
            has_res,
        )
        key2 = (
            "gemv_red",
            sb_t.dtype,
            bias_ptr.dtype,
            res_ptr.dtype,
            out_buf.dtype,
            ks,
            split_pad,
            bn_r,
            has_scale,
            per_col_b,
            has_bias,
            is_gelu,
            fast_gelu,
            has_res,
        )
        if not fast_launch_cubin(
            key2, _gemv_splitk_reduce, grid2, args2, num_warps=4, num_stages=2, label="gemv-splitk-red"
        ):
            c2 = _gemv_splitk_reduce[grid2](*args2, num_warps=4, num_stages=2)
            capture(c2, "gemv-splitk-red")
        return out_buf

    # Row-major B path (ensure stride_bn == 1)
    b_rm = b if b.stride(1) == 1 else b.contiguous()
    fp8_emul = needs_fp8_u8_emul(b_rm)
    b_arg = b_rm.view(torch.uint8) if fp8_emul else b_rm
    bn, bk, ks, warps, stages = _select_rowmajor_params(n, k, num_sms, split_k, is_high_bw)
    weight_bytes = k * n * b_rm.element_size()
    # For true >L2 HBM-bound M=1 FP16/BF16 GEMV (>L2 on L4 58-SM), route through
    # register-lean vectorized LDG.128 _gemv_m1_rowmajor_b (~90-95% HBM SOL on L4).
    # On high-SM large-SMEM datacenter GPUs (A100/H100), keep 4-stage cp.async TC HMMA.
    hbm_m1_vec = (
        not is_high_bw
        and m == 1
        and b_rm.dtype in (torch.float16, torch.bfloat16)
        and weight_bytes > prof.l2_cache_bytes
        and not has_scale
    )
    use_tc = a_c.dtype in (torch.float16, torch.bfloat16) and not hbm_m1_vec
    if hbm_m1_vec:
        if n >= 8192:
            bn = 128
            bk = 32
        else:
            bn = 64
            bk = 64
        ks = choose_gemv_split_k(n, k, bn, bk, num_sms, split_k)
        warps = 4
        stages = 3
    elif use_tc and not is_high_bw and not (512 <= n <= 1536 and k <= 1536):
        stages = 3
    if is_high_bw and fp8_emul and split_k == "auto" and n >= 8192 and k >= 2048:
        if n >= 24576:
            # Wide FP8 projections (e.g. Qwen3-8B Gate+Up 4096x24576, LM Head 4096x151936):
            # BN=128 guarantees 128-byte coalesced L2 bursts with 192+ single-stage CTAs (zero reduce).
            bn = 128
            ks = 1
            stages = 3
        else:
            # Software FP8 E4M3FN decode on sm_80 benefits from 4x CTA concurrency to hide ALU latency.
            ks = min(4, max(1, (k // bk) // 4))
    even_n = (n % bn) == 0
    evict_b = (weight_bytes > (48 * 1024 * 1024)) if is_high_bw else (weight_bytes > (128 * 1024 * 1024))
    s1_out = (
        out_buf
        if ks == 1
        else get_scratch_tensor("gemv_sk", (ks, m, n), a_c.device, torch.float32)
    )
    grid1 = (triton.cdiv(n, bn), ks)

    if m == 1 and not use_tc:
        args1 = (
            a_c,
            b_arg,
            sb_t,
            bias_ptr,
            res_ptr,
            s1_out,
            n,
            k,
            b_arg.stride(0),
            b_arg.stride(1),
            ks,
            bn,
            bk,
            has_scale,
            per_col_b,
            has_bias,
            is_gelu,
            fast_gelu,
            has_res,
            even_n,
            evict_b,
            fp8_emul,
        )
        key1 = (
            "gemv_m1_rm",
            a_c.dtype,
            b_arg.dtype,
            sb_t.dtype,
            bias_ptr.dtype,
            res_ptr.dtype,
            s1_out.dtype,
            ks,
            bn,
            bk,
            has_scale,
            per_col_b,
            has_bias,
            is_gelu,
            fast_gelu,
            has_res,
            even_n,
            evict_b,
            fp8_emul,
        )
        if not fast_launch_cubin(
            key1, _gemv_m1_rowmajor_b, grid1, args1, num_warps=warps, num_stages=stages, label="gemv-m1-rm"
        ):
            c1 = _gemv_m1_rowmajor_b[grid1](*args1, num_warps=warps, num_stages=stages)
            capture(c1, "gemv-m1-rm")
    else:
        args1 = (
            a_c,
            b_arg,
            sb_t,
            bias_ptr,
            res_ptr,
            s1_out,
            m,
            n,
            k,
            a_c.stride(0),
            a_c.stride(1),
            b_arg.stride(0),
            b_arg.stride(1),
            rm,
            rn,
            ks,
            bn,
            bk,
            has_scale,
            per_col_b,
            has_bias,
            is_gelu,
            fast_gelu,
            has_res,
            even_n,
            evict_b,
            fp8_emul,
        )
        key1 = (
            "gemv_smallm_rm",
            a_c.dtype,
            b_arg.dtype,
            sb_t.dtype,
            bias_ptr.dtype,
            res_ptr.dtype,
            s1_out.dtype,
            ks,
            bn,
            bk,
            has_scale,
            per_col_b,
            has_bias,
            is_gelu,
            fast_gelu,
            has_res,
            even_n,
            evict_b,
            fp8_emul,
        )
        if not fast_launch_cubin(
            key1,
            _gemv_smallm_rowmajor_b,
            grid1,
            args1,
            num_warps=warps,
            num_stages=stages,
            label="gemv-smallm-rm",
        ):
            c1 = _gemv_smallm_rowmajor_b[grid1](*args1, num_warps=warps, num_stages=stages)
            capture(c1, "gemv-smallm-rm")

    if ks == 1:
        return out_buf

    split_pad = triton.next_power_of_2(ks)
    bn_r = 64
    grid2 = (triton.cdiv(n, bn_r), m)
    args2 = (
        s1_out,
        sb_t,
        bias_ptr,
        res_ptr,
        out_buf,
        m,
        n,
        rm,
        rn,
        ks,
        split_pad,
        bn_r,
        has_scale,
        per_col_b,
        has_bias,
        is_gelu,
        fast_gelu,
        has_res,
    )
    key2 = (
        "gemv_red",
        sb_t.dtype,
        bias_ptr.dtype,
        res_ptr.dtype,
        out_buf.dtype,
        ks,
        split_pad,
        bn_r,
        has_scale,
        per_col_b,
        has_bias,
        is_gelu,
        fast_gelu,
        has_res,
    )
    if not fast_launch_cubin(
        key2, _gemv_splitk_reduce, grid2, args2, num_warps=4, num_stages=2, label="gemv-splitk-red"
    ):
        c2 = _gemv_splitk_reduce[grid2](*args2, num_warps=4, num_stages=2)
        capture(c2, "gemv-splitk-red")
    return out_buf


def gemv_swiglu(a, w_gate_up, *, scale_gu=None, out=None, split_k="auto"):
    """Fused M=1 Gate+Up+SwiGLU GEMV over packed row-major ``w_gate_up [K, 2*N]``.

    Supports both FP16/BF16 and ``float8_e4m3fn`` weights (W8A16).
    """
    m, k = a.shape
    if m != 1:
        raise ValueError(f"gemv_swiglu requires M=1, got M={m}")
    two_n = w_gate_up.shape[1]
    if two_n % 2 != 0:
        raise ValueError("w_gate_up second dim must be even (2 * intermediate_size)")
    n = two_n // 2
    a_c = a if a.is_contiguous() else a.contiguous()
    w_rm = w_gate_up if w_gate_up.stride(1) == 1 else w_gate_up.contiguous()
    out_buf = torch.empty((1, n), device=a_c.device, dtype=a_c.dtype) if out is None else out

    has_scale = scale_gu is not None
    if has_scale:
        if isinstance(scale_gu, (int, float)):
            sg_t = torch.tensor([float(scale_gu)], device=a_c.device, dtype=torch.float32)
        else:
            sg_t = (
                scale_gu
                if (scale_gu.dtype == torch.float32 and scale_gu.is_contiguous() and scale_gu.ndim == 1)
                else scale_gu.to(device=a_c.device, dtype=torch.float32).contiguous().reshape(-1)
            )
        per_col_scale = sg_t.numel() == two_n
    else:
        sg_t = a_c
        per_col_scale = False

    prof = device_profile(a_c.device)
    num_sms = prof.sm_count
    fp8_emul = needs_fp8_u8_emul(w_rm)
    w_arg = w_rm.view(torch.uint8) if fp8_emul else w_rm
    use_tc = a_c.dtype in (torch.float16, torch.bfloat16)
    bn = 64 if n >= 2048 else 32
    bk = 64 if k >= 256 else 32
    ks = choose_gemv_split_k(n, k, bn, bk, num_sms, split_k)
    tc_stages = 4 if prof.has_large_smem else 3
    even_n = (n % bn) == 0
    evict_b = (k * two_n * w_rm.element_size()) > (24 * 1024 * 1024)

    s1_out = (
        out_buf
        if ks == 1
        else get_scratch_tensor("gemv_swiglu_sk", (ks, two_n), a_c.device, torch.float32)
    )
    grid1 = (triton.cdiv(n, bn), ks)
    if use_tc:
        args1 = (
            a_c,
            w_arg,
            sg_t,
            s1_out,
            n,
            k,
            w_arg.stride(0),
            ks,
            bn,
            bk,
            has_scale,
            per_col_scale,
            even_n,
            evict_b,
            fp8_emul,
        )
        key1 = (
            "gemv_swiglu_tc",
            a_c.dtype,
            w_arg.dtype,
            sg_t.dtype,
            s1_out.dtype,
            ks,
            bn,
            bk,
            has_scale,
            per_col_scale,
            even_n,
            evict_b,
            fp8_emul,
        )
        if not fast_launch_cubin(
            key1, _gemv_swiglu_tc_rowmajor, grid1, args1, num_warps=4, num_stages=tc_stages, label="gemv-swiglu-tc"
        ):
            c1 = _gemv_swiglu_tc_rowmajor[grid1](*args1, num_warps=4, num_stages=tc_stages)
            capture(c1, "gemv-swiglu-tc")
    else:
        args1 = (
            a_c,
            w_arg,
            sg_t,
            s1_out,
            n,
            k,
            w_arg.stride(0),
            ks,
            bn,
            bk,
            has_scale,
            per_col_scale,
            even_n,
            fp8_emul,
        )
        key1 = (
            "gemv_swiglu_m1",
            a_c.dtype,
            w_arg.dtype,
            sg_t.dtype,
            s1_out.dtype,
            ks,
            bn,
            bk,
            has_scale,
            per_col_scale,
            even_n,
            fp8_emul,
        )
        if not fast_launch_cubin(
            key1, _gemv_swiglu_m1_rowmajor, grid1, args1, num_warps=4, num_stages=2, label="gemv-swiglu-m1"
        ):
            c1 = _gemv_swiglu_m1_rowmajor[grid1](*args1, num_warps=4, num_stages=2)
            capture(c1, "gemv-swiglu-m1")

    if ks == 1:
        return out_buf

    split_pad = triton.next_power_of_2(ks)
    bn_r = 64
    grid2 = (triton.cdiv(n, bn_r),)
    args2 = (s1_out, sg_t, out_buf, n, ks, split_pad, bn_r, has_scale, per_col_scale)
    key2 = ("gemv_swiglu_red", sg_t.dtype, out_buf.dtype, ks, split_pad, bn_r, has_scale, per_col_scale)
    if not fast_launch_cubin(
        key2,
        _gemv_swiglu_splitk_reduce,
        grid2,
        args2,
        num_warps=4,
        num_stages=2,
        label="gemv-swiglu-red",
    ):
        c2 = _gemv_swiglu_splitk_reduce[grid2](*args2, num_warps=4, num_stages=2)
        capture(c2, "gemv-swiglu-red")
    return out_buf


def bind_gemv_m1_fixed_out(
    a,
    b,
    out,
    *,
    bias=None,
    activation=None,
    residual=None,
    scale_b=None,
    split_k="auto",
):
    """Pre-bind M=1 row-major GEMV writing directly into fixed ``out`` for C++ CubinSequence."""
    m, k = a.shape
    n = b.shape[1]
    if m != 1:
        raise ValueError("bind_gemv_m1_fixed_out requires M=1")
    b_rm = b if b.stride(1) == 1 else b.contiguous()
    fast_gelu = a.dtype in (torch.float16, torch.bfloat16)
    has_bias = bias is not None
    has_res = residual is not None
    is_gelu = activation == "gelu"
    bias_ptr = bias if has_bias else a
    res_ptr = residual if has_res else a
    rm, rn = residual.stride() if has_res else (n, 1)

    has_scale = scale_b is not None
    if has_scale:
        if isinstance(scale_b, (int, float)):
            sb_t = torch.tensor([float(scale_b)], device=a.device, dtype=torch.float32)
        else:
            sb_t = scale_b.to(device=a.device, dtype=torch.float32).contiguous().reshape(-1)
        per_col_b = sb_t.numel() == n and n > 1
    else:
        sb_t = a
        per_col_b = False

    prof = device_profile(a.device)
    num_sms = prof.sm_count
    is_high_bw = prof.is_datacenter_high_bw
    fp8_emul = needs_fp8_u8_emul(b_rm)
    b_arg = b_rm.view(torch.uint8) if fp8_emul else b_rm
    bn, bk, ks, warps, stages = _select_rowmajor_params(n, k, num_sms, split_k, is_high_bw)
    weight_bytes = k * n * b_rm.element_size()
    hbm_m1_vec = (
        not is_high_bw
        and b_rm.dtype in (torch.float16, torch.bfloat16)
        and weight_bytes > prof.l2_cache_bytes
        and not has_scale
    )
    use_tc = a.dtype in (torch.float16, torch.bfloat16) and not hbm_m1_vec
    if hbm_m1_vec:
        if n >= 8192:
            bn = 128
            bk = 32
        else:
            bn = 64
            bk = 64
        ks = choose_gemv_split_k(n, k, bn, bk, num_sms, split_k)
        warps = 4
        stages = 3
    elif use_tc and not is_high_bw and not (512 <= n <= 1536 and k <= 1536):
        stages = 3
    if is_high_bw and fp8_emul and split_k == "auto" and n >= 24576 and k >= 2048:
        bn = 128
        ks = 1
        stages = 3
    even_n = (n % bn) == 0
    evict_b = False if is_high_bw else (weight_bytes > (128 * 1024 * 1024))
    if ks == 1:
        if use_tc:
            k1 = bind_compiled_kernel(
                _gemv_smallm_rowmajor_b,
                (triton.cdiv(n, bn), 1),
                (
                    a,
                    b_arg,
                    sb_t,
                    bias_ptr,
                    res_ptr,
                    out,
                    1,
                    n,
                    k,
                    a.stride(0),
                    a.stride(1),
                    b_arg.stride(0),
                    b_arg.stride(1),
                    rm,
                    rn,
                    1,
                    bn,
                    bk,
                    has_scale,
                    per_col_b,
                    has_bias,
                    is_gelu,
                    fast_gelu,
                    has_res,
                    even_n,
                    evict_b,
                    fp8_emul,
                ),
                num_warps=warps,
                num_stages=stages,
                label="gemv-m1-tc-fixed",
                out_index=None,
            )
        else:
            k1 = bind_compiled_kernel(
                _gemv_m1_rowmajor_b,
                (triton.cdiv(n, bn), 1),
                (
                    a,
                    b_arg,
                    sb_t,
                    bias_ptr,
                    res_ptr,
                    out,
                    n,
                    k,
                    b_arg.stride(0),
                    b_arg.stride(1),
                    1,
                    bn,
                    bk,
                    has_scale,
                    per_col_b,
                    has_bias,
                    is_gelu,
                    fast_gelu,
                    has_res,
                    even_n,
                    evict_b,
                    fp8_emul,
                ),
                num_warps=warps,
                num_stages=stages,
                label="gemv-m1-fixed",
                out_index=None,
            )
        return [k1], (b_rm, b_arg, sb_t)

    partial = torch.empty((ks, 1, n), device=a.device, dtype=torch.float32)
    if use_tc:
        k1 = bind_compiled_kernel(
            _gemv_smallm_rowmajor_b,
            (triton.cdiv(n, bn), ks),
            (
                a,
                b_arg,
                sb_t,
                bias_ptr,
                res_ptr,
                partial,
                1,
                n,
                k,
                a.stride(0),
                a.stride(1),
                b_arg.stride(0),
                b_arg.stride(1),
                rm,
                rn,
                ks,
                bn,
                bk,
                has_scale,
                per_col_b,
                has_bias,
                is_gelu,
                fast_gelu,
                has_res,
                even_n,
                evict_b,
                fp8_emul,
            ),
            num_warps=warps,
            num_stages=stages,
            label="gemv-m1-tc-s1-fixed",
            out_index=None,
        )
    else:
        k1 = bind_compiled_kernel(
            _gemv_m1_rowmajor_b,
            (triton.cdiv(n, bn), ks),
            (
                a,
                b_arg,
                sb_t,
                bias_ptr,
                res_ptr,
                partial,
                n,
                k,
                b_arg.stride(0),
                b_arg.stride(1),
                ks,
                bn,
                bk,
                has_scale,
                per_col_b,
                has_bias,
                is_gelu,
                fast_gelu,
                has_res,
                even_n,
                evict_b,
                fp8_emul,
            ),
            num_warps=warps,
            num_stages=stages,
            label="gemv-m1-s1-fixed",
            out_index=None,
        )
    split_pad = triton.next_power_of_2(ks)
    bn_r = 64
    k2 = bind_compiled_kernel(
        _gemv_splitk_reduce,
        (triton.cdiv(n, bn_r), 1),
        (
            partial,
            sb_t,
            bias_ptr,
            res_ptr,
            out,
            1,
            n,
            rm,
            rn,
            ks,
            split_pad,
            bn_r,
            has_scale,
            per_col_b,
            has_bias,
            is_gelu,
            fast_gelu,
            has_res,
        ),
        num_warps=4,
        num_stages=2,
        label="gemv-m1-s2-fixed",
        out_index=None,
    )
    return [k1, k2], (b_rm, sb_t, partial)


def bind_gemv_swiglu_m1_fixed_out(a, w_gate_up, out, *, scale_gu=None, split_k="auto"):
    """Pre-bind M=1 Fused Gate+Up+SwiGLU GEMV into fixed ``out`` for C++ CubinSequence."""
    _, k = a.shape
    two_n = w_gate_up.shape[1]
    n = two_n // 2
    w_rm = w_gate_up if w_gate_up.stride(1) == 1 else w_gate_up.contiguous()
    has_scale = scale_gu is not None
    if has_scale:
        if isinstance(scale_gu, (int, float)):
            sg_t = torch.tensor([float(scale_gu)], device=a.device, dtype=torch.float32)
        else:
            sg_t = scale_gu.to(device=a.device, dtype=torch.float32).contiguous().reshape(-1)
        per_col_scale = sg_t.numel() == two_n
    else:
        sg_t = a
        per_col_scale = False

    prof = device_profile(a.device)
    num_sms = prof.sm_count
    fp8_emul = needs_fp8_u8_emul(w_rm)
    w_arg = w_rm.view(torch.uint8) if fp8_emul else w_rm
    use_tc = a.dtype in (torch.float16, torch.bfloat16)
    bn = 64 if n >= 2048 else 32
    bk = 64 if k >= 256 else 32
    ks = choose_gemv_split_k(n, k, bn, bk, num_sms, split_k)
    tc_stages = 4 if prof.has_large_smem else 3
    even_n = (n % bn) == 0
    evict_b = (k * two_n * w_rm.element_size()) > (24 * 1024 * 1024)
    if ks == 1:
        if use_tc:
            k1 = bind_compiled_kernel(
                _gemv_swiglu_tc_rowmajor,
                (triton.cdiv(n, bn), 1),
                (
                    a,
                    w_arg,
                    sg_t,
                    out,
                    n,
                    k,
                    w_arg.stride(0),
                    1,
                    bn,
                    bk,
                    has_scale,
                    per_col_scale,
                    even_n,
                    evict_b,
                    fp8_emul,
                ),
                num_warps=4,
                num_stages=tc_stages,
                label="gemv-swiglu-tc-fixed",
                out_index=None,
            )
        else:
            k1 = bind_compiled_kernel(
                _gemv_swiglu_m1_rowmajor,
                (triton.cdiv(n, bn), 1),
                (
                    a,
                    w_arg,
                    sg_t,
                    out,
                    n,
                    k,
                    w_arg.stride(0),
                    1,
                    bn,
                    bk,
                    has_scale,
                    per_col_scale,
                    even_n,
                    fp8_emul,
                ),
                num_warps=4,
                num_stages=2,
                label="gemv-swiglu-m1-fixed",
                out_index=None,
            )
        return [k1], (w_rm, w_arg, sg_t)

    partial = torch.empty((ks, two_n), device=a.device, dtype=torch.float32)
    if use_tc:
        k1 = bind_compiled_kernel(
            _gemv_swiglu_tc_rowmajor,
            (triton.cdiv(n, bn), ks),
            (
                a,
                w_arg,
                sg_t,
                partial,
                n,
                k,
                w_arg.stride(0),
                ks,
                bn,
                bk,
                has_scale,
                per_col_scale,
                even_n,
                evict_b,
                fp8_emul,
            ),
            num_warps=4,
            num_stages=tc_stages,
            label="gemv-swiglu-tc-s1-fixed",
            out_index=None,
        )
    else:
        k1 = bind_compiled_kernel(
            _gemv_swiglu_m1_rowmajor,
            (triton.cdiv(n, bn), ks),
            (
                a,
                w_arg,
                sg_t,
                partial,
                n,
                k,
                w_arg.stride(0),
                ks,
                bn,
                bk,
                has_scale,
                per_col_scale,
                even_n,
                fp8_emul,
            ),
            num_warps=4,
            num_stages=2,
            label="gemv-swiglu-s1-fixed",
            out_index=None,
        )
    split_pad = triton.next_power_of_2(ks)
    bn_r = 64
    k2 = bind_compiled_kernel(
        _gemv_swiglu_splitk_reduce,
        (triton.cdiv(n, bn_r),),
        (partial, sg_t, out, n, ks, split_pad, bn_r, has_scale, per_col_scale),
        num_warps=4,
        num_stages=2,
        label="gemv-swiglu-s2-fixed",
        out_index=None,
    )
    return [k1, k2], (w_rm, sg_t, partial)
