"""Tiled GEMM with pointer-increment K-loop, in-place MMA, MUFU.TANH GELU, Residual epilogue, and Split-K."""

import torch
import triton
import triton.language as tl

from ..contracts import BoundTensorGuard
from .capture import capture
from .cpp_launcher import fast_launch_cubin
from .launch import bind_compiled_kernel, device_profile, device_sm_count, triton_version_tuple

MAX_SPLIT_K = 8


def _device_sm_count(device):
    return device_sm_count(device)


def choose_split_k(m, n, k, bm, bn, bk, num_sms, split_k="auto"):
    """Select Split-K factor for small/narrow GEMM shapes that under-utilize SMs.

    Returns 1 for standard single-stage GEMM, or an integer in ``[2, MAX_SPLIT_K]``
    for 2-stage FP32 partial reduction + fused epilogue (zero ``atomic_add``).
    In ``"auto"`` mode, only triggers when ``(grid_mn <= num_sms // 4 and k_tiles >= 8)``
    or ``k_tiles >= 16`` (with ``grid_mn < num_sms``) so small/medium squares avoid
    2-stage launch/reduction tax while skinny/deep-K shapes gain full SM parallelism.
    """
    k_tiles = (k + bk - 1) // bk
    if split_k is False or split_k == 1 or k_tiles < 2:
        return 1
    if isinstance(split_k, int) and not isinstance(split_k, bool):
        if split_k < 1:
            raise ValueError("split_k must be 'auto', False, or a positive integer")
        return max(1, min(split_k, k_tiles, MAX_SPLIT_K))
    if split_k != "auto":
        raise ValueError(f"Unsupported split_k policy: {split_k!r}")
    grid_mn = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    if grid_mn >= num_sms:
        return 1
    if not ((grid_mn <= num_sms // 4 and k_tiles >= 8) or k_tiles >= 16):
        return 1
    target = (num_sms + grid_mn - 1) // grid_mn
    max_useful = min(k_tiles, MAX_SPLIT_K)
    if k_tiles >= 4 and grid_mn * 2 >= num_sms // 2:
        max_useful = min(max_useful, k_tiles // 2)
    chosen = max(1, min(target, max_useful))
    if (
        chosen > 1
        and k_tiles % chosen != 0
        and chosen + 1 <= max_useful
        and k_tiles % (chosen + 1) == 0
    ):
        chosen += 1
    return chosen


@triton.jit
def _gelu_act(x, FAST_GELU: tl.constexpr):
    half = tl.cast(0.5, tl.float32)
    one = tl.cast(1.0, tl.float32)
    if FAST_GELU:
        # Horner FMA + hardware MUFU.TANH (sm_75+) for FP16/BF16 epilogue.
        c0 = tl.cast(0.7978845608028654, tl.float32)
        c1 = tl.cast(0.035677408136300125, tl.float32)
        u = x * (c0 + c1 * (x * x))
        t = tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            [u],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        return half * x * (one + t)
    inv_sqrt2 = tl.cast(0.7071067811865476, tl.float32)
    return half * x * (one + tl.math.erf(x * inv_sqrt2))


@triton.jit
def _gemm(
    A,
    B,
    Bias,
    Residual,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    BK,
    BN,
    RM,
    RN,
    BM: tl.constexpr,
    BN_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    FAST_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    tl.static_assert(BM >= 16)
    tl.static_assert(BN_TILE >= 16)
    tl.static_assert(BK_TILE >= 16)
    tl.static_assert(GROUP >= 1)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(AM > 0)
    tl.assume(AK > 0)
    tl.assume(BK > 0)
    tl.assume(BN > 0)

    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN_TILE)
    group_id = pid // (GROUP * nn)
    first_m = group_id * GROUP
    size_m = tl.minimum(nm - first_m, GROUP)
    pm = first_m + (pid % (GROUP * nn)) % size_m
    pn = (pid % (GROUP * nn)) // size_m

    offs_m = tl.max_contiguous(tl.multiple_of(pm * BM + tl.arange(0, BM), BM), BM)
    offs_n = tl.max_contiguous(
        tl.multiple_of(pn * BN_TILE + tl.arange(0, BN_TILE), BN_TILE), BN_TILE
    )
    offs_k = tl.arange(0, BK_TILE)

    a_ptrs = A + (tl.cast(offs_m[:, None], tl.int64) * AM + tl.cast(offs_k[None, :], tl.int64) * AK)
    b_ptrs = B + (tl.cast(offs_k[:, None], tl.int64) * BK + tl.cast(offs_n[None, :], tl.int64) * BN)
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N

    acc = tl.zeros((BM, BN_TILE), dtype=tl.float32)
    k_tiles = tl.cdiv(K, BK_TILE)
    for k_idx in range(0, k_tiles):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m, other=0.0)
            b = tl.load(b_ptrs, mask=mask_n, other=0.0)
        else:
            k_rem = K - k_idx * BK_TILE
            a = tl.load(a_ptrs, mask=mask_m & (offs_k[None, :] < k_rem), other=0.0)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & mask_n, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += tl.cast(BK_TILE, tl.int64) * AK
        b_ptrs += tl.cast(BK_TILE, tl.int64) * BK

    if HAS_BIAS:
        acc += tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)[None, :].to(tl.float32)
    if GELU:
        acc = _gelu_act(acc, FAST_GELU)
    if HAS_RESIDUAL:
        res = tl.load(
            Residual
            + tl.cast(offs_m[:, None], tl.int64) * RM
            + tl.cast(offs_n[None, :], tl.int64) * RN,
            mask=mask_m & mask_n,
            other=0.0,
        ).to(tl.float32)
        acc += res
    tl.store(
        Out + tl.cast(offs_m[:, None], tl.int64) * N + tl.cast(offs_n[None, :], tl.int64),
        acc,
        mask=mask_m & mask_n,
    )


@triton.jit
def _gemm_even(
    A,
    B,
    Bias,
    Residual,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    BK,
    BN,
    RM,
    RN,
    BM: tl.constexpr,
    BN_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    FAST_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """Unmasked Prefill GEMM fast-path when M % BM == 0, N % BN_TILE == 0, and K % BK_TILE == 0."""
    tl.static_assert(BM >= 16)
    tl.static_assert(BN_TILE >= 16)
    tl.static_assert(BK_TILE >= 16)
    tl.static_assert(GROUP >= 1)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(AM > 0)
    tl.assume(AK > 0)
    tl.assume(BK > 0)
    tl.assume(BN > 0)

    pid = tl.program_id(0)
    nm = M // BM
    nn = N // BN_TILE
    group_id = pid // (GROUP * nn)
    first_m = group_id * GROUP
    size_m = tl.minimum(nm - first_m, GROUP)
    pm = first_m + (pid % (GROUP * nn)) % size_m
    pn = (pid % (GROUP * nn)) // size_m

    offs_m = tl.max_contiguous(tl.multiple_of(pm * BM + tl.arange(0, BM), BM), BM)
    offs_n = tl.max_contiguous(
        tl.multiple_of(pn * BN_TILE + tl.arange(0, BN_TILE), BN_TILE), BN_TILE
    )
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK_TILE), BK_TILE), BK_TILE)

    a_ptrs = A + (tl.cast(offs_m[:, None], tl.int64) * AM + tl.cast(offs_k[None, :], tl.int64) * AK)
    b_ptrs = B + (tl.cast(offs_k[:, None], tl.int64) * BK + tl.cast(offs_n[None, :], tl.int64) * BN)

    acc = tl.zeros((BM, BN_TILE), dtype=tl.float32)
    k_tiles = K // BK_TILE
    for _ in range(0, k_tiles):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += tl.cast(BK_TILE, tl.int64) * AK
        b_ptrs += tl.cast(BK_TILE, tl.int64) * BK

    if HAS_BIAS:
        acc += tl.load(Bias + offs_n)[None, :].to(tl.float32)
    if GELU:
        acc = _gelu_act(acc, FAST_GELU)
    if HAS_RESIDUAL:
        acc += tl.load(
            Residual
            + tl.cast(offs_m[:, None], tl.int64) * RM
            + tl.cast(offs_n[None, :], tl.int64) * RN
        ).to(tl.float32)
    tl.store(Out + tl.cast(offs_m[:, None], tl.int64) * N + tl.cast(offs_n[None, :], tl.int64), acc)


@triton.jit
def _gemm_splitk(
    A,
    B,
    Partial,
    M,
    N,
    K,
    AM,
    AK,
    BK,
    BN,
    BM: tl.constexpr,
    BN_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    GROUP: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Stage 1 of Split-K GEMM: write deterministic FP32 partial tiles to workspace."""
    tl.static_assert(BM >= 16)
    tl.static_assert(BN_TILE >= 16)
    tl.static_assert(BK_TILE >= 16)
    tl.static_assert(GROUP >= 1)
    tl.static_assert(SPLIT_K >= 2)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(AM > 0)
    tl.assume(AK > 0)
    tl.assume(BK > 0)
    tl.assume(BN > 0)

    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN_TILE)
    group_id = pid // (GROUP * nn)
    first_m = group_id * GROUP
    size_m = tl.minimum(nm - first_m, GROUP)
    pm = first_m + (pid % (GROUP * nn)) % size_m
    pn = (pid % (GROUP * nn)) // size_m

    offs_m = tl.max_contiguous(tl.multiple_of(pm * BM + tl.arange(0, BM), BM), BM)
    offs_n = tl.max_contiguous(
        tl.multiple_of(pn * BN_TILE + tl.arange(0, BN_TILE), BN_TILE), BN_TILE
    )
    offs_k = tl.arange(0, BK_TILE)
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N

    k_tiles = tl.cdiv(K, BK_TILE)
    tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
    k_start = pid_k * tiles_per_split
    k_end = tl.minimum(k_tiles, k_start + tiles_per_split)

    k_base = tl.cast(k_start, tl.int64) * BK_TILE
    a_ptrs = A + (
        tl.cast(offs_m[:, None], tl.int64) * AM + (k_base + tl.cast(offs_k[None, :], tl.int64)) * AK
    )
    b_ptrs = B + (
        (k_base + tl.cast(offs_k[:, None], tl.int64)) * BK + tl.cast(offs_n[None, :], tl.int64) * BN
    )

    acc = tl.zeros((BM, BN_TILE), dtype=tl.float32)
    for k_idx in range(k_start, k_end):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m, other=0.0)
            b = tl.load(b_ptrs, mask=mask_n, other=0.0)
        else:
            k_rem = K - k_idx * BK_TILE
            a = tl.load(a_ptrs, mask=mask_m & (offs_k[None, :] < k_rem), other=0.0)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & mask_n, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += tl.cast(BK_TILE, tl.int64) * AK
        b_ptrs += tl.cast(BK_TILE, tl.int64) * BK

    split_offset = tl.cast(pid_k, tl.int64) * M * N
    tl.store(
        Partial
        + split_offset
        + tl.cast(offs_m[:, None], tl.int64) * N
        + tl.cast(offs_n[None, :], tl.int64),
        acc,
        mask=mask_m & mask_n,
    )


@triton.jit
def _gemm_splitk_reduce(
    Partial,
    Bias,
    Residual,
    Out,
    SIZE,
    N,
    SPLIT_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    FAST_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Stage 2 of Split-K GEMM: coalesced FP32 partial reduction + fused Bias/GELU/Residual."""
    tl.static_assert(SPLIT_K >= 2)
    tl.static_assert(BLOCK >= 32)
    tl.assume(SIZE > 0)
    tl.assume(N > 0)

    base = tl.cast(tl.program_id(0), tl.int64) * BLOCK
    offs_i = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), BLOCK), BLOCK)
    i = base + offs_i
    mask = i < SIZE
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(Partial + tl.cast(s, tl.int64) * SIZE + base + offs_i, mask=mask, other=0.0)
    if HAS_BIAS:
        acc += tl.load(Bias + (i % N), mask=mask, other=0.0).to(tl.float32)
    if GELU:
        acc = _gelu_act(acc, FAST_GELU)
    if HAS_RESIDUAL:
        acc += tl.load(Residual + base + offs_i, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + base + offs_i, acc, mask=mask)


@triton.jit
def _epilogue(
    X,
    Bias,
    Residual,
    Out,
    SIZE,
    N,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    FAST_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tl.static_assert(BLOCK >= 32)
    tl.assume(SIZE > 0)
    tl.assume(N > 0)
    base = tl.cast(tl.program_id(0), tl.int64) * BLOCK
    offs_i = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK), BLOCK), BLOCK)
    i = base + offs_i
    mask = i < SIZE
    z = tl.load(X + base + offs_i, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        z += tl.load(Bias + (i % N), mask=mask, other=0.0).to(tl.float32)
    if GELU:
        z = _gelu_act(z, FAST_GELU)
    if HAS_RESIDUAL:
        z += tl.load(Residual + base + offs_i, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + base + offs_i, z, mask=mask)


@triton.jit
def _gemm_persistent(
    A,
    B,
    Bias,
    Residual,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    BK,
    BN,
    RM,
    RN,
    NUM_SMS,
    BM: tl.constexpr,
    BN_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    FAST_GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_MN: tl.constexpr = False,
):
    """SM-Persistent GEMM with L2 Swizzle, pointer-increment K-loop, unmasked EVEN_MN, and fused epilogue."""
    tl.static_assert(BM >= 16)
    tl.static_assert(BN_TILE >= 16)
    tl.static_assert(BK_TILE >= 16)
    tl.static_assert(GROUP >= 1)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(AM > 0)
    tl.assume(AK > 0)
    tl.assume(BK > 0)
    tl.assume(BN > 0)

    start_pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN_TILE)
    total_tiles = nm * nn
    k_tiles = tl.cdiv(K, BK_TILE)
    offs_k = tl.arange(0, BK_TILE)

    for tile_id in range(start_pid, total_tiles, NUM_SMS):
        group_id = tile_id // (GROUP * nn)
        first_m = group_id * GROUP
        size_m = tl.minimum(nm - first_m, GROUP)
        pm = first_m + (tile_id % (GROUP * nn)) % size_m
        pn = (tile_id % (GROUP * nn)) // size_m

        offs_m = tl.max_contiguous(tl.multiple_of(pm * BM + tl.arange(0, BM), BM), BM)
        offs_n = tl.max_contiguous(
            tl.multiple_of(pn * BN_TILE + tl.arange(0, BN_TILE), BN_TILE), BN_TILE
        )
        mask_m = offs_m[:, None] < M
        mask_n = offs_n[None, :] < N

        a_ptrs = A + (tl.cast(offs_m[:, None], tl.int64) * AM + tl.cast(offs_k[None, :], tl.int64) * AK)
        b_ptrs = B + (tl.cast(offs_k[:, None], tl.int64) * BK + tl.cast(offs_n[None, :], tl.int64) * BN)

        acc = tl.zeros((BM, BN_TILE), dtype=tl.float32)
        for k_idx in range(0, k_tiles):
            if EVEN_K:
                if EVEN_MN:
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m, other=0.0)
                    b = tl.load(b_ptrs, mask=mask_n, other=0.0)
            else:
                k_rem = K - k_idx * BK_TILE
                a = tl.load(a_ptrs, mask=mask_m & (offs_k[None, :] < k_rem), other=0.0)
                b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & mask_n, other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK_TILE * AK
            b_ptrs += BK_TILE * BK

        if HAS_BIAS:
            if EVEN_MN:
                acc += tl.load(Bias + offs_n)[None, :].to(tl.float32)
            else:
                acc += tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)[None, :].to(tl.float32)
        if GELU:
            acc = _gelu_act(acc, FAST_GELU)
        if HAS_RESIDUAL:
            res_ptrs = (
                Residual
                + tl.cast(offs_m[:, None], tl.int64) * RM
                + tl.cast(offs_n[None, :], tl.int64) * RN
            )
            if EVEN_MN:
                res = tl.load(res_ptrs).to(tl.float32)
            else:
                res = tl.load(res_ptrs, mask=mask_m & mask_n, other=0.0).to(tl.float32)
            acc += res
        out_ptrs = Out + tl.cast(offs_m[:, None], tl.int64) * N + tl.cast(offs_n[None, :], tl.int64)
        if EVEN_MN:
            tl.store(out_ptrs, acc)
        else:
            tl.store(out_ptrs, acc, mask=mask_m & mask_n)


@triton.jit
def _gemm_fp8(
    A,
    B,
    ScaleA,
    ScaleB,
    Bias,
    Residual,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    BK,
    BN,
    RM,
    RN,
    NUM_SMS,
    BM: tl.constexpr,
    BN_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    GROUP: tl.constexpr,
    PER_ROW_A: tl.constexpr,
    PER_COL_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EVEN_K: tl.constexpr,
    PERSISTENT: tl.constexpr,
    EVEN_MN: tl.constexpr = False,
    USE_INT64_OFFS: tl.constexpr = False,
):
    """Ada sm_89 native FP8 (float8_e4m3fn) GEMM with 16B-aligned K, register-lean 32b offsets, & L2 Swizzle."""
    tl.static_assert(BM >= 16)
    tl.static_assert(BN_TILE >= 16)
    tl.static_assert(BK_TILE >= 32)
    tl.static_assert(GROUP >= 1)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K > 0)

    start_pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN_TILE)
    total_tiles = nm * nn
    k_tiles = tl.cdiv(K, BK_TILE)
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK_TILE), BK_TILE), BK_TILE)
    step = NUM_SMS if PERSISTENT else total_tiles

    for tile_id in range(start_pid, total_tiles, step):
        group_id = tile_id // (GROUP * nn)
        first_m = group_id * GROUP
        size_m = tl.minimum(nm - first_m, GROUP)
        pm = first_m + (tile_id % (GROUP * nn)) % size_m
        pn = (tile_id % (GROUP * nn)) // size_m

        offs_m = tl.max_contiguous(tl.multiple_of(pm * BM + tl.arange(0, BM), BM), BM)
        offs_n = tl.max_contiguous(
            tl.multiple_of(pn * BN_TILE + tl.arange(0, BN_TILE), BN_TILE), BN_TILE
        )

        if USE_INT64_OFFS:
            a_ptrs = A + (tl.cast(offs_m[:, None], tl.int64) * AM + tl.cast(offs_k[None, :], tl.int64) * AK)
            b_ptrs = B + (tl.cast(offs_k[:, None], tl.int64) * BK + tl.cast(offs_n[None, :], tl.int64) * BN)
        else:
            a_ptrs = A + (offs_m[:, None] * AM + offs_k[None, :] * AK)
            b_ptrs = B + (offs_k[:, None] * BK + offs_n[None, :] * BN)

        acc = tl.zeros((BM, BN_TILE), dtype=tl.float32)
        if EVEN_MN and EVEN_K:
            for _ in range(0, k_tiles):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                acc = tl.dot(a, b, acc)
                a_ptrs += BK_TILE * AK
                b_ptrs += BK_TILE * BK
        else:
            mask_m = offs_m[:, None] < M
            mask_n = offs_n[None, :] < N
            for k_idx in range(0, k_tiles):
                if EVEN_K:
                    a = tl.load(a_ptrs, mask=mask_m, other=0.0)
                    b = tl.load(b_ptrs, mask=mask_n, other=0.0)
                else:
                    k_rem = K - k_idx * BK_TILE
                    a = tl.load(a_ptrs, mask=mask_m & (offs_k[None, :] < k_rem), other=0.0)
                    b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & mask_n, other=0.0)
                acc = tl.dot(a, b, acc)
                a_ptrs += BK_TILE * AK
                b_ptrs += BK_TILE * BK

        if PER_ROW_A:
            if EVEN_MN:
                sa = tl.load(ScaleA + offs_m).to(tl.float32)[:, None]
            else:
                sa = tl.load(ScaleA + offs_m, mask=offs_m < M, other=1.0).to(tl.float32)[:, None]
        else:
            sa = tl.load(ScaleA).to(tl.float32)
        if PER_COL_B:
            if EVEN_MN:
                sb = tl.load(ScaleB + offs_n).to(tl.float32)[None, :]
            else:
                sb = tl.load(ScaleB + offs_n, mask=offs_n < N, other=1.0).to(tl.float32)[None, :]
        else:
            sb = tl.load(ScaleB).to(tl.float32)
        acc = acc * (sa * sb)

        if HAS_BIAS:
            if EVEN_MN:
                acc += tl.load(Bias + offs_n)[None, :].to(tl.float32)
            else:
                acc += tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)[None, :].to(tl.float32)
        if GELU:
            acc = _gelu_act(acc, True)
        if HAS_RESIDUAL:
            if USE_INT64_OFFS:
                res_ptrs = (
                    Residual
                    + tl.cast(offs_m[:, None], tl.int64) * RM
                    + tl.cast(offs_n[None, :], tl.int64) * RN
                )
            else:
                res_ptrs = Residual + offs_m[:, None] * RM + offs_n[None, :] * RN
            if EVEN_MN:
                res = tl.load(res_ptrs).to(tl.float32)
            else:
                res = tl.load(
                    res_ptrs, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0
                ).to(tl.float32)
            acc += res
        if USE_INT64_OFFS:
            out_ptrs = Out + tl.cast(offs_m[:, None], tl.int64) * N + tl.cast(offs_n[None, :], tl.int64)
        else:
            out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
        if EVEN_MN:
            tl.store(out_ptrs, acc)
        else:
            tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _gemm_fp8_blockwise(
    A,
    B,
    ScaleA,
    ScaleB,
    Bias,
    Residual,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    BK,
    BN,
    SAM,
    SAK,
    SBK,
    SBN,
    RM,
    RN,
    NUM_SMS,
    BM: tl.constexpr,
    BN_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GELU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EVEN_K: tl.constexpr,
    PERSISTENT: tl.constexpr,
    EVEN_MN: tl.constexpr = False,
    USE_INT64_OFFS: tl.constexpr = False,
):
    """DeepSeek-V3 style Blockwise Scaled FP8 GEMM (1x128 activation scale x 128x128 weight scale).

    Aligns K-loop tile ``BK_TILE == 128`` and N-tile ``BN_TILE == 128`` directly with blockwise
    quantization granularity so each ``128x128x128`` native Ada FP8 Tensor Core tile pays only
    one 1D vector scale load ``sa[BM]`` and one scalar load ``sb`` (~10x tighter precision than
    per-tensor FP8 with <0.5% overhead and zero cuBLASLt equivalent on sm_89).
    """
    tl.static_assert(BM >= 16)
    tl.static_assert(BN_TILE == 128)
    tl.static_assert(BK_TILE == 128)
    tl.static_assert(GROUP >= 1)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K > 0)

    start_pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN_TILE)
    total_tiles = nm * nn
    k_tiles = tl.cdiv(K, BK_TILE)
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK_TILE), BK_TILE), BK_TILE)
    step = NUM_SMS if PERSISTENT else total_tiles

    for tile_id in range(start_pid, total_tiles, step):
        group_id = tile_id // (GROUP * nn)
        first_m = group_id * GROUP
        size_m = tl.minimum(nm - first_m, GROUP)
        pm = first_m + (tile_id % (GROUP * nn)) % size_m
        pn = (tile_id % (GROUP * nn)) // size_m

        offs_m = tl.max_contiguous(tl.multiple_of(pm * BM + tl.arange(0, BM), BM), BM)
        offs_n = tl.max_contiguous(
            tl.multiple_of(pn * BN_TILE + tl.arange(0, BN_TILE), BN_TILE), BN_TILE
        )
        if USE_INT64_OFFS:
            a_ptrs = A + (tl.cast(offs_m[:, None], tl.int64) * AM + tl.cast(offs_k[None, :], tl.int64) * AK)
            b_ptrs = B + (tl.cast(offs_k[:, None], tl.int64) * BK + tl.cast(offs_n[None, :], tl.int64) * BN)
            sa_ptrs = ScaleA + tl.cast(offs_m, tl.int64) * SAM
            sb_ptr = ScaleB + tl.cast(pn, tl.int64) * SBN
        else:
            a_ptrs = A + (offs_m[:, None] * AM + offs_k[None, :] * AK)
            b_ptrs = B + (offs_k[:, None] * BK + offs_n[None, :] * BN)
            sa_ptrs = ScaleA + offs_m * SAM
            sb_ptr = ScaleB + pn * SBN

        acc = tl.zeros((BM, BN_TILE), dtype=tl.float32)
        if EVEN_MN and EVEN_K:
            for _ in range(0, k_tiles):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                sa = tl.load(sa_ptrs).to(tl.float32)
                sb = tl.load(sb_ptr).to(tl.float32)
                acc += tl.dot(a, b) * (sa[:, None] * sb)
                a_ptrs += BK_TILE * AK
                b_ptrs += BK_TILE * BK
                sa_ptrs += SAK
                sb_ptr += SBK
        else:
            mask_m = offs_m[:, None] < M
            mask_n = offs_n[None, :] < N
            mask_m1 = offs_m < M
            for k_idx in range(0, k_tiles):
                if EVEN_K:
                    a = tl.load(a_ptrs, mask=mask_m, other=0.0)
                    b = tl.load(b_ptrs, mask=mask_n, other=0.0)
                else:
                    k_rem = K - k_idx * BK_TILE
                    a = tl.load(a_ptrs, mask=mask_m & (offs_k[None, :] < k_rem), other=0.0)
                    b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & mask_n, other=0.0)
                sa = tl.load(sa_ptrs, mask=mask_m1, other=1.0).to(tl.float32)
                sb = tl.load(sb_ptr).to(tl.float32)
                acc += tl.dot(a, b) * (sa[:, None] * sb)
                a_ptrs += BK_TILE * AK
                b_ptrs += BK_TILE * BK
                sa_ptrs += SAK
                sb_ptr += SBK

        if HAS_BIAS:
            if EVEN_MN:
                acc += tl.load(Bias + offs_n)[None, :].to(tl.float32)
            else:
                acc += tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)[None, :].to(tl.float32)
        if GELU:
            acc = _gelu_act(acc, True)
        if HAS_RESIDUAL:
            if USE_INT64_OFFS:
                res_ptrs = (
                    Residual
                    + tl.cast(offs_m[:, None], tl.int64) * RM
                    + tl.cast(offs_n[None, :], tl.int64) * RN
                )
            else:
                res_ptrs = Residual + offs_m[:, None] * RM + offs_n[None, :] * RN
            if EVEN_MN:
                res = tl.load(res_ptrs).to(tl.float32)
            else:
                res = tl.load(
                    res_ptrs, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0
                ).to(tl.float32)
            acc += res
        if USE_INT64_OFFS:
            out_ptrs = Out + tl.cast(offs_m[:, None], tl.int64) * N + tl.cast(offs_n[None, :], tl.int64)
        else:
            out_ptrs = Out + offs_m[:, None] * N + offs_n[None, :]
        if EVEN_MN:
            tl.store(out_ptrs, acc)
        else:
            tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def quantize_fp8_blockwise(a, b, *, block_size=128):
    """DeepSeek-V3 style quantization: 1x128 per-token activation & 128x128 block weight FP8."""
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PyTorch float8_e4m3fn dtype is unavailable in this installation")
    if block_size != 128:
        raise ValueError("quantize_fp8_blockwise requires block_size=128")
    m, k = a.shape
    kb, n = b.shape
    if kb != k:
        raise ValueError(f"Inner dimension mismatch: {k} vs {kb}")
    fp8_max = 448.0
    k_blocks = (k + block_size - 1) // block_size
    n_blocks = (n + block_size - 1) // block_size
    k_pad = k_blocks * block_size
    n_pad = n_blocks * block_size

    af = a.float()
    if k_pad != k:
        af = torch.nn.functional.pad(af, (0, k_pad - k))
    af_blk = af.view(m, k_blocks, block_size)
    sa = (af_blk.abs().amax(dim=-1).clamp_min(1e-6) / fp8_max).to(torch.float32).contiguous()
    qa = (af_blk / sa[:, :, None]).clamp(-fp8_max, fp8_max).view(m, k_pad)[:, :k].to(torch.float8_e4m3fn)

    bf = b.float()
    if k_pad != k or n_pad != n:
        bf = torch.nn.functional.pad(bf, (0, n_pad - n, 0, k_pad - k))
    bf_blk = bf.view(k_blocks, block_size, n_blocks, block_size)
    sb = (
        (bf_blk.abs().amax(dim=(1, 3)).clamp_min(1e-6) / fp8_max)
        .to(torch.float32)
        .contiguous()
    )
    qb_row = (
        (bf_blk / sb[:, None, :, None])
        .clamp(-fp8_max, fp8_max)
        .view(k_pad, n_pad)[:k, :n]
        .to(torch.float8_e4m3fn)
    )
    # Column-major [K, N] (stride(0) == 1) for native sm_89 FP8 Tensor Core loads.
    qb_col = qb_row.t().contiguous().t()
    return qa.contiguous(), sa, qb_col, sb


def quantize_fp8(x, *, per_row=False):
    """Quantize a 2D tensor to float8_e4m3fn with FP32 per-tensor or per-row scale."""
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PyTorch float8_e4m3fn dtype is unavailable in this installation")
    fp8_max = 448.0
    xf = x.float()
    if per_row:
        amax = xf.abs().amax(dim=-1).clamp_min(1e-6)
        scale = (amax / fp8_max).to(torch.float32)
        q = (xf / scale[:, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    else:
        amax = xf.abs().amax().clamp_min(1e-6)
        scale = (amax / fp8_max).reshape(1).to(torch.float32)
        q = (xf / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q, scale


def _default_persistent_cfg(m, n, k, *, has_large_smem=False):
    if has_large_smem:
        # Datacenter large-SMEM GPUs (>=140 KB opt-in SMEM, e.g. A100/H100/B200): 4-stage cp.async.
        if m * n >= 4096 * 4096 and k >= 512:
            return {"bm": 128, "bn": 128, "bk": 64, "warps": 8, "stages": 4, "group": 8}
        if min(m, n) >= 512 and k >= 512:
            return {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 4, "group": 8}
        return {"bm": 64, "bn": 128, "bk": 32, "warps": 4, "stages": 4, "group": 8}
    if m * n >= 2048 * 2048 and k >= 512:
        return {"bm": 128, "bn": 128, "bk": 32, "warps": 8, "stages": 3, "group": 8}
    if min(m, n) >= 512 and k >= 256:
        return {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 3, "group": 8}
    return {"bm": 64, "bn": 64, "bk": 32, "warps": 4, "stages": 3, "group": 8}


def _default_fp8_cfg(m, n, k):
    ver = triton_version_tuple()
    is_legacy_t34 = ver != (0, 0, 0) and ver < (3, 6, 0)
    # Very large grids (e.g. llama8b-ffn 4096x4096x14336): on Triton 3.4, 128x256x64
    # cuts B-load traffic 2x (144.3 TFLOPS Cold, 0 spills); on Triton 3.9, 128x128x128
    # persistent avoids register spills while maximizing L2 reuse across SM waves.
    if m * n >= 4096 * 8192 and k >= 128:
        if is_legacy_t34:
            return {"bm": 128, "bn": 256, "bk": 64, "warps": 8, "stages": 3, "group": 8, "persistent": False}
        return {"bm": 128, "bn": 128, "bk": 128, "warps": 8, "stages": 3, "group": 8, "persistent": True}
    if m * n > 1024 * 1024 and k >= 128:
        return {"bm": 128, "bn": 128, "bk": 128, "warps": 8, "stages": 3, "group": 8, "persistent": True}
    if m * n > 1024 * 1024 and k >= 64:
        return {"bm": 128, "bn": 128, "bk": 64, "warps": 8, "stages": 3, "group": 8, "persistent": True}
    # Small FP8 GEMMs (e.g. 1024^3): 64x128x128 (4 warps, non-persistent) achieves
    # 2x N-reuse per A-load and beats cuBLASLt FP8 in both Cold-L2 (110.7%) and Graph (102.0%).
    if min(m, n) >= 512 and k >= 128:
        return {
            "bm": 64,
            "bn": 128,
            "bk": 128,
            "warps": 4,
            "stages": 2 if is_legacy_t34 else 3,
            "group": 8,
            "persistent": False,
        }
    if min(m, n) >= 512 and k >= 64:
        return {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 3, "group": 8, "persistent": False}
    return {"bm": 64, "bn": 64, "bk": 64, "warps": 4, "stages": 3, "group": 8, "persistent": False}


@triton.jit
def _gemm_swiglu_prefill(
    A,
    W_gate,
    W_up,
    Out,
    M,
    N,
    K,
    AM,
    AK,
    GK,
    GN,
    UK,
    UN,
    BM: tl.constexpr,
    BN_TILE: tl.constexpr,
    BK_TILE: tl.constexpr,
    GROUP: tl.constexpr,
    EVEN_MN: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Fused Prefill GEMM + SwiGLU: Out = silu(A @ W_gate) * (A @ W_up) in one single kernel.

    Loads each A tile [BM, BK] ONCE for both W_gate and W_up, keeps both FP32 accumulators
    in registers (32 regs/thread at 64x64 w/ 8 warps -> 0 spills), applies MUFU.EX2 SiLU
    fused in registers, and eliminates the [M, 2*N] intermediate HBM round-trip completely.
    """
    tl.static_assert(BM >= 16)
    tl.static_assert(BN_TILE >= 16)
    tl.static_assert(BK_TILE >= 16)
    tl.static_assert(GROUP >= 1)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K > 0)
    tl.assume(AM > 0)
    tl.assume(AK > 0)
    tl.assume(GK > 0)
    tl.assume(GN > 0)
    tl.assume(UK > 0)
    tl.assume(UN > 0)

    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN_TILE)
    group_id = pid // (GROUP * nn)
    first_m = group_id * GROUP
    size_m = tl.minimum(nm - first_m, GROUP)
    pm = first_m + (pid % (GROUP * nn)) % size_m
    pn = (pid % (GROUP * nn)) // size_m

    offs_m = tl.max_contiguous(tl.multiple_of(pm * BM + tl.arange(0, BM), BM), BM)
    offs_n = tl.max_contiguous(
        tl.multiple_of(pn * BN_TILE + tl.arange(0, BN_TILE), BN_TILE), BN_TILE
    )
    offs_k = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK_TILE), BK_TILE), BK_TILE)

    a_ptrs = A + (tl.cast(offs_m[:, None], tl.int64) * AM + tl.cast(offs_k[None, :], tl.int64) * AK)
    g_ptrs = W_gate + (tl.cast(offs_k[:, None], tl.int64) * GK + tl.cast(offs_n[None, :], tl.int64) * GN)
    u_ptrs = W_up + (tl.cast(offs_k[:, None], tl.int64) * UK + tl.cast(offs_n[None, :], tl.int64) * UN)

    acc_g = tl.zeros((BM, BN_TILE), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN_TILE), dtype=tl.float32)
    k_tiles = tl.cdiv(K, BK_TILE)

    if EVEN_MN and EVEN_K:
        for _ in range(0, k_tiles):
            a = tl.load(a_ptrs)
            wg = tl.load(g_ptrs)
            wu = tl.load(u_ptrs)
            acc_g = tl.dot(a, wg, acc_g)
            acc_u = tl.dot(a, wu, acc_u)
            a_ptrs += tl.cast(BK_TILE, tl.int64) * AK
            g_ptrs += tl.cast(BK_TILE, tl.int64) * GK
            u_ptrs += tl.cast(BK_TILE, tl.int64) * UK
    else:
        mask_m = offs_m[:, None] < M
        mask_n = offs_n[None, :] < N
        for k_idx in range(0, k_tiles):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=mask_m, other=0.0)
                wg = tl.load(g_ptrs, mask=mask_n, other=0.0)
                wu = tl.load(u_ptrs, mask=mask_n, other=0.0)
            else:
                k_rem = K - k_idx * BK_TILE
                mask_k = offs_k < k_rem
                a = tl.load(a_ptrs, mask=mask_m & mask_k[None, :], other=0.0)
                wg = tl.load(g_ptrs, mask=mask_k[:, None] & mask_n, other=0.0)
                wu = tl.load(u_ptrs, mask=mask_k[:, None] & mask_n, other=0.0)
            acc_g = tl.dot(a, wg, acc_g)
            acc_u = tl.dot(a, wu, acc_u)
            a_ptrs += tl.cast(BK_TILE, tl.int64) * AK
            g_ptrs += tl.cast(BK_TILE, tl.int64) * GK
            u_ptrs += tl.cast(BK_TILE, tl.int64) * UK

    # Fused SwiGLU epilogue in FP32 registers via MUFU.EX2 (zero f64)
    one = tl.cast(1.0, tl.float32)
    neg_log2e = tl.cast(-1.4426950408889634, tl.float32)
    sig = one / (one + tl.math.exp2(acc_g * neg_log2e))
    out_val = (acc_g * sig) * acc_u

    out_ptrs = Out + tl.cast(offs_m[:, None], tl.int64) * N + tl.cast(offs_n[None, :], tl.int64)
    if EVEN_MN:
        tl.store(out_ptrs, out_val)
    else:
        tl.store(out_ptrs, out_val, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def _default_gemm_swiglu_cfg(m, n, k, *, has_large_smem=False):
    # Large-SMEM datacenter GPUs (>=140 KB opt-in SMEM, e.g. A100/H100): BM=64, BN=128, BK=32 (4 stages).
    if has_large_smem and m >= 128 and n >= 1024 and k >= 256:
        return {"bm": 64, "bn": 128, "bk": 32, "warps": 4, "stages": 4, "group": 8}
    # L4 / consumer 99 KB SMEM: BM=128, BN=64, BK=32 (4 warps, 3 stages) doubles A-reuse and
    # cuts B-weight traffic 2x vs BM=64 while fitting dual FP32 accumulators with 0 spills.
    if m >= 128 and n >= 1024 and k >= 256:
        return {"bm": 128, "bn": 64, "bk": 32, "warps": 4, "stages": 3, "group": 8}
    if min(m, n) >= 64 and k >= 64:
        return {"bm": 64, "bn": 64, "bk": 32, "warps": 4, "stages": 3, "group": 8}
    return {"bm": 32, "bn": 64, "bk": 32, "warps": 4, "stages": 2, "group": 8}


def matmul_swiglu_prefill(a, w_gate, w_up, *, out=None, config=None):
    """Execute fused Prefill ``silu(a @ w_gate) * (a @ w_up)`` without intermediate HBM traffic."""
    m, k = a.shape
    n = w_gate.shape[1]
    a_c = a if a.is_contiguous() else a.contiguous()
    wg_c = w_gate if w_gate.is_contiguous() else w_gate.contiguous()
    wu_c = w_up if w_up.is_contiguous() else w_up.contiguous()
    out_buf = torch.empty((m, n), device=a_c.device, dtype=a_c.dtype) if out is None else out
    cfg = config or _default_gemm_swiglu_cfg(
        m, n, k, has_large_smem=device_profile(a_c.device).has_large_smem
    )
    even_mn = (m % cfg["bm"] == 0) and (n % cfg["bn"] == 0)
    even_k = (k % cfg["bk"]) == 0
    grid = (triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]),)
    args = (
        a_c,
        wg_c,
        wu_c,
        out_buf,
        m,
        n,
        k,
        *a_c.stride(),
        *wg_c.stride(),
        *wu_c.stride(),
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        cfg.get("group", 8),
        even_mn,
        even_k,
    )
    key = (
        "gemm_swiglu_prefill",
        a_c.dtype,
        wg_c.dtype,
        wu_c.dtype,
        out_buf.dtype,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        cfg.get("group", 8),
        even_mn,
        even_k,
    )
    if not fast_launch_cubin(
        key,
        _gemm_swiglu_prefill,
        grid,
        args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gemm-swiglu-prefill",
    ):
        compiled = _gemm_swiglu_prefill[grid](*args, num_warps=cfg["warps"], num_stages=cfg["stages"])
        capture(compiled, "gemm-swiglu-prefill")
    return out_buf


def bind_matmul_swiglu_fixed_out(a, w_gate, w_up, out, *, config=None):
    """Pre-bind fused Prefill GEMM+SwiGLU writing into fixed ``out`` for C++ CubinSequence."""
    m, k = a.shape
    n = w_gate.shape[1]
    cfg = dict(
        config
        or _default_gemm_swiglu_cfg(m, n, k, has_large_smem=device_profile(a.device).has_large_smem)
    )
    even_mn = (m % cfg["bm"] == 0) and (n % cfg["bn"] == 0)
    even_k = (k % cfg["bk"]) == 0
    grid = (triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]),)
    return bind_compiled_kernel(
        _gemm_swiglu_prefill,
        grid,
        (
            a,
            w_gate,
            w_up,
            out,
            m,
            n,
            k,
            *a.stride(),
            *w_gate.stride(),
            *w_up.stride(),
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
            cfg.get("group", 8),
            even_mn,
            even_k,
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gemm-swiglu-prefill-fixed",
        out_index=None,
    )


def matmul_persistent(a, b, bias=None, activation=None, residual=None, config=None):
    """Execute SM-Persistent GEMM with L2 Swizzle, unmasked EVEN_MN, and C++ CUBIN v3 dispatch."""
    m, k = a.shape
    n = b.shape[1]
    prof = device_profile(a.device)
    cfg = config or _default_persistent_cfg(m, n, k, has_large_smem=prof.has_large_smem)
    fast_gelu = a.dtype in (torch.float16, torch.bfloat16)
    even_k = k % cfg["bk"] == 0
    even_mn = (m % cfg["bm"] == 0) and (n % cfg["bn"] == 0)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    res_ptr = residual if residual is not None else a
    rm, rn = residual.stride() if residual is not None else (n, 1)
    total_tiles = triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"])
    num_sms = min(prof.sm_count, total_tiles)
    has_bias = bias is not None
    is_gelu = activation == "gelu"
    has_res = residual is not None
    group = cfg.get("group", 8)

    grid = (num_sms,)
    args = (
        a,
        b,
        bias if has_bias else a,
        res_ptr,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        rm,
        rn,
        num_sms,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        group,
        has_bias,
        is_gelu,
        fast_gelu,
        has_res,
        even_k,
        even_mn,
    )
    key = (
        "gemm_persistent",
        a.dtype,
        b.dtype,
        bias.dtype if has_bias else None,
        residual.dtype if has_res else None,
        out.dtype,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        group,
        has_bias,
        is_gelu,
        fast_gelu,
        has_res,
        even_k,
        even_mn,
    )
    if not fast_launch_cubin(
        key,
        _gemm_persistent,
        grid,
        args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gemm-persistent",
    ):
        compiled = _gemm_persistent[grid](
            *args, num_warps=cfg["warps"], num_stages=cfg["stages"]
        )
        capture(compiled, "gemm-persistent")
    return out


def _as_fp32_scale_tensor(scale, device):
    if isinstance(scale, (int, float)):
        return torch.tensor([float(scale)], device=device, dtype=torch.float32)
    if scale.dtype == torch.float32 and scale.device == device and scale.is_contiguous() and scale.ndim == 1:
        return scale
    return scale.to(device=device, dtype=torch.float32).contiguous().reshape(-1)


def matmul_fp8(
    a_fp8,
    b_fp8,
    scale_a,
    scale_b,
    *,
    bias=None,
    activation=None,
    residual=None,
    out_dtype=torch.float16,
    config=None,
    persistent=True,
):
    """Execute Ada sm_89 native FP8 (float8_e4m3fn) GEMM with per-tensor/per-row scaling.

    Automatically ensures ``b_fp8`` is column-major (``stride(0) == 1``) for native
    sm_89 FP8 Tensor Core ``tl.dot`` compatibility across Triton 3.4-3.9+, with 0-spill
    ``warps=8`` defaults and C++ CUBIN v3 fast-dispatch.
    """
    m, k = a_fp8.shape
    n = b_fp8.shape[1]
    a_in = a_fp8 if a_fp8.is_contiguous() else a_fp8.contiguous()
    b_in = b_fp8 if b_fp8.stride(0) == 1 else b_fp8.t().contiguous().t()

    cfg = config or _default_fp8_cfg(m, n, k)
    sa = _as_fp32_scale_tensor(scale_a, a_in.device)
    sb = _as_fp32_scale_tensor(scale_b, a_in.device)
    per_row_a = sa.numel() == m and m > 1
    per_col_b = sb.numel() == n and n > 1

    out = torch.empty((m, n), device=a_in.device, dtype=out_dtype)
    has_bias = bias is not None
    is_gelu = activation == "gelu"
    has_res = residual is not None
    bias_ptr = bias if has_bias else out
    res_ptr = residual if has_res else out
    rm, rn = residual.stride() if has_res else (n, 1)
    even_k = k % cfg["bk"] == 0
    even_mn = (m % cfg["bm"] == 0) and (n % cfg["bn"] == 0)
    use_persistent = cfg.get("persistent", persistent)
    use_int64_offs = max(m * a_in.stride(0), n * b_in.stride(1), m * n) >= (1 << 30)
    total_tiles = triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"])
    num_sms = min(_device_sm_count(a_in.device), total_tiles) if use_persistent else total_tiles
    group = cfg.get("group", 8)
    maxnreg = cfg.get("maxnreg")

    grid = (num_sms,)
    args = (
        a_in,
        b_in,
        sa,
        sb,
        bias_ptr,
        res_ptr,
        out,
        m,
        n,
        k,
        *a_in.stride(),
        *b_in.stride(),
        rm,
        rn,
        num_sms,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        group,
        per_row_a,
        per_col_b,
        has_bias,
        is_gelu,
        has_res,
        even_k,
        use_persistent,
        even_mn,
        use_int64_offs,
    )
    key = (
        "gemm_fp8",
        a_in.dtype,
        b_in.dtype,
        bias.dtype if has_bias else None,
        residual.dtype if has_res else None,
        out_dtype,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        group,
        per_row_a,
        per_col_b,
        has_bias,
        is_gelu,
        has_res,
        even_k,
        use_persistent,
        even_mn,
        use_int64_offs,
    )
    if not fast_launch_cubin(
        key,
        _gemm_fp8,
        grid,
        args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        maxnreg=maxnreg,
        label="gemm-fp8",
    ):
        launch_kw = dict(num_warps=cfg["warps"], num_stages=cfg["stages"])
        if maxnreg is not None:
            launch_kw["maxnreg"] = int(maxnreg)
        compiled = _gemm_fp8[grid](*args, **launch_kw)
        capture(compiled, "gemm-fp8")
    return out


def matmul_fp8_blockwise(
    a_fp8,
    b_fp8,
    scale_a,
    scale_b,
    *,
    bias=None,
    activation=None,
    residual=None,
    out_dtype=torch.float16,
    config=None,
    persistent=True,
):
    """Execute DeepSeek-V3 style Blockwise Scaled FP8 GEMM (1x128 A-scale x 128x128 B-scale)."""
    m, k = a_fp8.shape
    n = b_fp8.shape[1]
    a_in = a_fp8 if a_fp8.is_contiguous() else a_fp8.contiguous()
    b_in = b_fp8 if b_fp8.stride(0) == 1 else b_fp8.t().contiguous().t()
    sa = scale_a if (scale_a.dtype == torch.float32 and scale_a.is_contiguous()) else scale_a.to(torch.float32).contiguous()
    sb = scale_b if (scale_b.dtype == torch.float32 and scale_b.is_contiguous()) else scale_b.to(torch.float32).contiguous()

    if config is not None:
        cfg = dict(config)
    elif m >= 128:
        cfg = {"bm": 128, "bn": 128, "bk": 128, "warps": 8, "stages": 3, "group": 8}
    else:
        cfg = {"bm": 64, "bn": 128, "bk": 128, "warps": 4, "stages": 3, "group": 8}

    out = torch.empty((m, n), device=a_in.device, dtype=out_dtype)
    has_bias = bias is not None
    is_gelu = activation == "gelu"
    has_res = residual is not None
    bias_ptr = bias if has_bias else out
    res_ptr = residual if has_res else out
    rm, rn = residual.stride() if has_res else (n, 1)
    even_k = k % cfg["bk"] == 0
    even_mn = (m % cfg["bm"] == 0) and (n % cfg["bn"] == 0)
    use_persistent = cfg.get("persistent", persistent)
    use_int64_offs = max(m * a_in.stride(0), n * b_in.stride(1), m * n) >= (1 << 30)
    total_tiles = triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"])
    num_sms = min(_device_sm_count(a_in.device), total_tiles) if use_persistent else total_tiles
    group = cfg.get("group", 8)
    maxnreg = cfg.get("maxnreg")

    grid = (num_sms,)
    args = (
        a_in,
        b_in,
        sa,
        sb,
        bias_ptr,
        res_ptr,
        out,
        m,
        n,
        k,
        *a_in.stride(),
        *b_in.stride(),
        *sa.stride(),
        *sb.stride(),
        rm,
        rn,
        num_sms,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        group,
        has_bias,
        is_gelu,
        has_res,
        even_k,
        use_persistent,
        even_mn,
        use_int64_offs,
    )
    key = (
        "gemm_fp8_blk",
        a_in.dtype,
        b_in.dtype,
        bias.dtype if has_bias else None,
        residual.dtype if has_res else None,
        out_dtype,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        group,
        has_bias,
        is_gelu,
        has_res,
        even_k,
        use_persistent,
        even_mn,
        use_int64_offs,
    )
    if not fast_launch_cubin(
        key,
        _gemm_fp8_blockwise,
        grid,
        args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        maxnreg=maxnreg,
        label="gemm-fp8-blockwise",
    ):
        launch_kw = dict(num_warps=cfg["warps"], num_stages=cfg["stages"])
        if maxnreg is not None:
            launch_kw["maxnreg"] = int(maxnreg)
        compiled = _gemm_fp8_blockwise[grid](*args, **launch_kw)
        capture(compiled, "gemm-fp8-blockwise")
    return out


def matmul(
    a,
    b,
    bias=None,
    activation=None,
    variant="grouped",
    config=None,
    *,
    split_k="auto",
    residual=None,
):
    if variant == "persistent":
        return matmul_persistent(
            a, b, bias=bias, activation=activation, residual=residual, config=config
        )
    m, k = a.shape
    n = b.shape[1]
    if variant == "gemv" or (
        variant == "fused"
        and config is None
        and m <= 8
        and k >= 128
        and a.dtype in (torch.float16, torch.bfloat16)
    ):
        from .gemv import gemv

        return gemv(
            a,
            b,
            bias=bias,
            activation=activation,
            residual=residual,
            split_k=split_k,
        )
    if config is None and variant == "fused" and min(m, n, k) >= 256:
        if device_profile(a.device).has_large_smem:
            # Large-SMEM datacenter GPUs (>=140 KB opt-in SMEM, e.g. A100/H100): deep 4-5 stage cp.async.
            if m >= 4096 and n >= 8192 and k >= 1024:
                cfg = {"bm": 128, "bn": 128, "bk": 64, "warps": 8, "stages": 4, "group": 8}
            elif (m >= 4096 and n >= 4096) or (m >= 256 and n >= 8192 and k >= 1024):
                cfg = {"bm": 64, "bn": 128, "bk": 32, "warps": 4, "stages": 5, "group": 8}
            elif min(m, n) >= 1024 and k >= 512 and n % 128 == 0:
                cfg = {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 4, "group": 8}
            elif min(m, n) >= 512 and k >= 512 and n % 128 == 0:
                cfg = {"bm": 64, "bn": 128, "bk": 32, "warps": 4, "stages": 4, "group": 8}
            else:
                cfg = {"bm": 64, "bn": 64, "bk": 32, "warps": 4, "stages": 4, "group": 8}
        elif m >= 256 and n >= 8192 and k >= 1024:
            cfg = {"bm": 128, "bn": 128, "bk": 64, "warps": 8, "stages": 3, "group": 8}
        elif m >= 512 and n >= 2048 and k >= 512:
            cfg = {"bm": 128, "bn": 128, "bk": 64, "warps": 8, "stages": 3, "group": 8}
        elif m >= 256 and n >= 2048 and k >= 1024:
            cfg = {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 3, "group": 8}
        elif m >= 512 and n >= 2048 and k >= 256:
            cfg = {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 3, "group": 8}
        elif min(m, n) >= 512 and k >= 512 and n % 128 == 0:
            cfg = {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 3, "group": 8}
        elif min(m, n) >= 512 and k >= 512:
            cfg = {"bm": 64, "bn": 64, "bk": 64, "warps": 4, "stages": 3, "group": 8}
        else:
            cfg = {"bm": 64, "bn": 64, "bk": 32, "warps": 4, "stages": 3, "group": 8}
    else:
        cfg = config or {"bm": 32, "bn": 64, "bk": 32, "warps": 4, "stages": 2}
    fused = variant in {"fused", "splitk"}
    epilogue = bias is not None or activation is not None or residual is not None
    fast_gelu = a.dtype in (torch.float16, torch.bfloat16)
    even_k = k % cfg["bk"] == 0
    even_mn = (m % cfg["bm"] == 0) and (n % cfg["bn"] == 0)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    res_ptr = residual if residual is not None else a
    rm, rn = residual.stride() if residual is not None else (n, 1)

    use_splitk_policy = (
        1 if variant == "basic" or (variant == "grouped" and split_k == "auto") else split_k
    )
    k_splits = choose_split_k(
        m, n, k, cfg["bm"], cfg["bn"], cfg["bk"], _device_sm_count(a.device), use_splitk_policy
    )
    if k_splits > 1:
        partial = torch.empty((k_splits, m, n), device=a.device, dtype=torch.float32)
        group = cfg.get("group", 8)
        grid_s1 = (triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]), k_splits)
        args_s1 = (
            a,
            b,
            partial,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
            group,
            k_splits,
            even_k,
        )
        key_s1 = ("gemm_sk_s1", a.dtype, b.dtype, cfg["bm"], cfg["bn"], cfg["bk"], group, k_splits, even_k)
        if not fast_launch_cubin(
            key_s1,
            _gemm_splitk,
            grid_s1,
            args_s1,
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
            label="gemm-splitk-s1",
        ):
            compiled_s1 = _gemm_splitk[grid_s1](
                *args_s1, num_warps=cfg["warps"], num_stages=cfg["stages"]
            )
            capture(compiled_s1, "gemm-splitk-s1")

        grid_s2 = (triton.cdiv(m * n, 256),)
        args_s2 = (
            partial,
            bias if bias is not None else a,
            res_ptr,
            out,
            m * n,
            n,
            k_splits,
            bias is not None,
            activation == "gelu",
            fast_gelu,
            residual is not None,
            256,
        )
        key_s2 = (
            "gemm_sk_s2",
            bias.dtype if bias is not None else None,
            residual.dtype if residual is not None else None,
            out.dtype,
            k_splits,
            bias is not None,
            activation == "gelu",
            fast_gelu,
            residual is not None,
        )
        if not fast_launch_cubin(
            key_s2, _gemm_splitk_reduce, grid_s2, args_s2, num_warps=4, num_stages=2, label="gemm-splitk-s2"
        ):
            compiled_s2 = _gemm_splitk_reduce[grid_s2](*args_s2, num_warps=4, num_stages=2)
            capture(compiled_s2, "gemm-splitk-s2")
        return out

    # Unfused variant stores FP32 intermediate, preserving identical epilogue precision.
    intermediate = (
        torch.empty((m, n), device=a.device, dtype=torch.float32) if epilogue and not fused else out
    )
    group = 1 if variant == "basic" else cfg.get("group", 8)
    grid = (triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]),)
    use_even = even_mn and even_k
    if use_even:
        kern = _gemm_even
        args = (
            a,
            b,
            bias if bias is not None else a,
            res_ptr,
            intermediate,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            rm,
            rn,
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
            group,
            fused and bias is not None,
            fused and activation == "gelu",
            fast_gelu,
            fused and residual is not None,
        )
        key = (
            "gemm_even",
            a.dtype,
            b.dtype,
            bias.dtype if (fused and bias is not None) else None,
            residual.dtype if (fused and residual is not None) else None,
            intermediate.dtype,
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
            group,
            fused and bias is not None,
            fused and activation == "gelu",
            fast_gelu,
            fused and residual is not None,
        )
    else:
        kern = _gemm
        args = (
            a,
            b,
            bias if bias is not None else a,
            res_ptr,
            intermediate,
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            rm,
            rn,
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
            group,
            fused and bias is not None,
            fused and activation == "gelu",
            fast_gelu,
            fused and residual is not None,
            even_k,
        )
        key = (
            "gemm_std",
            a.dtype,
            b.dtype,
            bias.dtype if (fused and bias is not None) else None,
            residual.dtype if (fused and residual is not None) else None,
            intermediate.dtype,
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
            group,
            fused and bias is not None,
            fused and activation == "gelu",
            fast_gelu,
            fused and residual is not None,
            even_k,
        )
    if not fast_launch_cubin(
        key,
        kern,
        grid,
        args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gemm-" + variant,
    ):
        compiled = kern[grid](*args, num_warps=cfg["warps"], num_stages=cfg["stages"])
        capture(compiled, "gemm-" + variant)
    if epilogue and not fused:
        compiled_epilogue = _epilogue[(triton.cdiv(m * n, 256),)](
            intermediate,
            bias if bias is not None else a,
            res_ptr,
            out,
            m * n,
            n,
            bias is not None,
            activation == "gelu",
            fast_gelu,
            residual is not None,
            256,
        )
        capture(compiled_epilogue, "gemm-epilogue")
    return out


def bind_matmul_fixed_out(
    a,
    b,
    out,
    bias=None,
    activation=None,
    config=None,
    *,
    split_k="auto",
    residual=None,
):
    """Pre-bind fused GEMM writing directly into a fixed pre-allocated output tensor."""
    cfg = dict(config or {"bm": 32, "bn": 64, "bk": 32, "warps": 4, "stages": 2})
    m, k = a.shape
    n = b.shape[1]
    fast_gelu = a.dtype in (torch.float16, torch.bfloat16)
    even_k = k % cfg["bk"] == 0
    even_mn = (m % cfg["bm"] == 0) and (n % cfg["bn"] == 0)
    bias_pointer = bias if bias is not None else a
    res_pointer = residual if residual is not None else a
    rm, rn = residual.stride() if residual is not None else (n, 1)
    k_splits = choose_split_k(
        m, n, k, cfg["bm"], cfg["bn"], cfg["bk"], _device_sm_count(a.device), split_k
    )
    if k_splits > 1:
        partial = torch.empty((k_splits, m, n), device=a.device, dtype=torch.float32)
        launch_s1 = bind_compiled_kernel(
            _gemm_splitk,
            (triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]), k_splits),
            (
                a,
                b,
                partial,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                cfg["bm"],
                cfg["bn"],
                cfg["bk"],
                cfg.get("group", 8),
                k_splits,
                even_k,
            ),
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
            label="gemm-splitk-s1-fixed",
            out_index=None,
        )
        launch_s2 = bind_compiled_kernel(
            _gemm_splitk_reduce,
            (triton.cdiv(m * n, 256),),
            (
                partial,
                bias_pointer,
                res_pointer,
                out,
                m * n,
                n,
                k_splits,
                bias is not None,
                activation == "gelu",
                fast_gelu,
                residual is not None,
                256,
            ),
            num_warps=4,
            num_stages=2,
            label="gemm-splitk-s2-fixed",
            out_index=None,
        )

        def run_splitk():
            launch_s1()
            launch_s2()

        run_splitk.compiled = launch_s1.compiled
        run_splitk.compiled_reduce = launch_s2.compiled
        run_splitk.split_k = k_splits
        run_splitk.kernel_count = 2
        return run_splitk

    use_even = even_mn and even_k
    bind_kern = _gemm_even if use_even else _gemm
    bind_args = (
        a,
        b,
        bias_pointer,
        res_pointer,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        rm,
        rn,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        cfg.get("group", 8),
        bias is not None,
        activation == "gelu",
        fast_gelu,
        residual is not None,
    ) + (() if use_even else (even_k,))
    launch = bind_compiled_kernel(
        bind_kern,
        (triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]),),
        bind_args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gemm-fixed",
        out_index=None,
    )
    launch.split_k = 1
    launch.kernel_count = 1
    return launch


def prepare_matmul(
    a, b, bias=None, activation=None, config=None, *, split_k="auto", residual=None
):
    """Called after ops.prepare_matmul validates the complete public contract."""
    cfg = dict(config or {"bm": 32, "bn": 64, "bk": 32, "warps": 4, "stages": 2})
    m, k = a.shape
    n = b.shape[1]
    bound = [a, b]
    if bias is not None:
        bound.append(bias)
    if residual is not None:
        bound.append(residual)
    guard = BoundTensorGuard(tuple(bound))
    fast_gelu = a.dtype in (torch.float16, torch.bfloat16)
    even_k = k % cfg["bk"] == 0
    even_mn = (m % cfg["bm"] == 0) and (n % cfg["bn"] == 0)
    bias_pointer = bias if bias is not None else a
    res_pointer = residual if residual is not None else a
    rm, rn = residual.stride() if residual is not None else (n, 1)
    shape = (m, n)
    device = a.device
    dtype = a.dtype
    dummy_out = torch.empty(shape, device=device, dtype=dtype)

    k_splits = choose_split_k(
        m, n, k, cfg["bm"], cfg["bn"], cfg["bk"], _device_sm_count(device), split_k
    )
    if k_splits > 1:
        partial = torch.empty((k_splits, m, n), device=device, dtype=torch.float32)
        launch_s1 = bind_compiled_kernel(
            _gemm_splitk,
            (triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]), k_splits),
            (
                a,
                b,
                partial,
                m,
                n,
                k,
                *a.stride(),
                *b.stride(),
                cfg["bm"],
                cfg["bn"],
                cfg["bk"],
                cfg.get("group", 8),
                k_splits,
                even_k,
            ),
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
            label="gemm-splitk-s1-prepared",
            out_index=None,
        )
        launch_s2 = bind_compiled_kernel(
            _gemm_splitk_reduce,
            (triton.cdiv(m * n, 256),),
            (
                partial,
                bias_pointer,
                res_pointer,
                dummy_out,
                m * n,
                n,
                k_splits,
                bias is not None,
                activation == "gelu",
                fast_gelu,
                residual is not None,
                256,
            ),
            num_warps=4,
            num_stages=2,
            label="gemm-splitk-s2-prepared",
            out_index=3,
        )

        def invoke_splitk():
            guard.check()
            launch_s1()
            return launch_s2(torch.empty(shape, device=device, dtype=dtype))

        invoke_splitk.compiled = launch_s1.compiled
        invoke_splitk.compiled_reduce = launch_s2.compiled
        invoke_splitk.split_k = k_splits
        return invoke_splitk

    grid = (triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]),)
    use_even = even_mn and even_k
    prep_kern = _gemm_even if use_even else _gemm
    prep_args = (
        a,
        b,
        bias_pointer,
        res_pointer,
        dummy_out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        rm,
        rn,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        cfg.get("group", 8),
        bias is not None,
        activation == "gelu",
        fast_gelu,
        residual is not None,
    ) + (() if use_even else (even_k,))
    launch = bind_compiled_kernel(
        prep_kern,
        grid,
        prep_args,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gemm-prepared",
        out_index=4,
    )

    def invoke():
        guard.check()
        return launch(torch.empty(shape, device=device, dtype=dtype))

    invoke.compiled = launch.compiled
    invoke.split_k = 1
    return invoke
