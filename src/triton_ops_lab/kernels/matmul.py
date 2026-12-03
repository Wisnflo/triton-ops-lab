"""Tiled GEMM with pointer-increment K-loop, in-place MMA, MUFU.TANH GELU, Residual epilogue, and Split-K."""

import torch
import triton
import triton.language as tl

from ..contracts import BoundTensorGuard
from .capture import capture
from .launch import bind_compiled_kernel

MAX_SPLIT_K = 8


def _device_sm_count(device):
    if isinstance(device, torch.device) and device.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.get_device_properties(device).multi_processor_count)
    return 72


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

    a_ptrs = A + (offs_m[:, None] * AM + offs_k[None, :] * AK)
    b_ptrs = B + (offs_k[:, None] * BK + offs_n[None, :] * BN)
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
        a_ptrs += BK_TILE * AK
        b_ptrs += BK_TILE * BK

    if HAS_BIAS:
        acc += tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)[None, :].to(tl.float32)
    if GELU:
        acc = _gelu_act(acc, FAST_GELU)
    if HAS_RESIDUAL:
        res = tl.load(
            Residual + offs_m[:, None] * RM + offs_n[None, :] * RN,
            mask=mask_m & mask_n,
            other=0.0,
        ).to(tl.float32)
        acc += res
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask_m & mask_n)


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

    k_base = k_start * BK_TILE
    a_ptrs = A + (offs_m[:, None] * AM + (k_base + offs_k[None, :]) * AK)
    b_ptrs = B + ((k_base + offs_k[:, None]) * BK + offs_n[None, :] * BN)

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
        a_ptrs += BK_TILE * AK
        b_ptrs += BK_TILE * BK

    split_offset = tl.cast(pid_k, tl.int64) * M * N
    tl.store(
        Partial + split_offset + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask_m & mask_n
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

    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < SIZE
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(Partial + tl.cast(s, tl.int64) * SIZE + i, mask=mask, other=0.0)
    if HAS_BIAS:
        acc += tl.load(Bias + i % N, mask=mask, other=0.0).to(tl.float32)
    if GELU:
        acc = _gelu_act(acc, FAST_GELU)
    if HAS_RESIDUAL:
        acc += tl.load(Residual + i, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + i, acc, mask=mask)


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
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < SIZE
    z = tl.load(X + i, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        z += tl.load(Bias + i % N, mask=mask, other=0.0).to(tl.float32)
    if GELU:
        z = _gelu_act(z, FAST_GELU)
    if HAS_RESIDUAL:
        z += tl.load(Residual + i, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + i, z, mask=mask)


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
):
    """SM-Persistent GEMM with L2 Swizzle, pointer-increment K-loop, and fused epilogue."""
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
):
    """Ada sm_89 native FP8 (float8_e4m3fn) GEMM with per-tensor/per-row scaling and L2 Swizzle."""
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
    offs_k = tl.arange(0, BK_TILE)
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
        mask_m = offs_m[:, None] < M
        mask_n = offs_n[None, :] < N

        a_ptrs = A + (tl.cast(offs_m[:, None], tl.int64) * AM + tl.cast(offs_k[None, :], tl.int64) * AK)
        b_ptrs = B + (tl.cast(offs_k[:, None], tl.int64) * BK + tl.cast(offs_n[None, :], tl.int64) * BN)

        acc = tl.zeros((BM, BN_TILE), dtype=tl.float32)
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
            sa = tl.load(ScaleA + offs_m, mask=offs_m < M, other=1.0).to(tl.float32)[:, None]
        else:
            sa = tl.load(ScaleA).to(tl.float32)
        if PER_COL_B:
            sb = tl.load(ScaleB + offs_n, mask=offs_n < N, other=1.0).to(tl.float32)[None, :]
        else:
            sb = tl.load(ScaleB).to(tl.float32)
        acc = acc * sa * sb

        if HAS_BIAS:
            acc += tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)[None, :].to(tl.float32)
        if GELU:
            acc = _gelu_act(acc, True)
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


def matmul_persistent(a, b, bias=None, activation=None, residual=None, config=None):
    """Execute SM-Persistent GEMM with L2 Swizzle and fused epilogue."""
    m, k = a.shape
    n = b.shape[1]
    default_cfg = (
        {"bm": 128, "bn": 128, "bk": 32, "warps": 8, "stages": 3, "group": 8}
        if min(m, n, k) >= 512
        else {"bm": 64, "bn": 64, "bk": 32, "warps": 4, "stages": 3, "group": 8}
    )
    cfg = config or default_cfg
    fast_gelu = a.dtype in (torch.float16, torch.bfloat16)
    even_k = k % cfg["bk"] == 0
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    res_ptr = residual if residual is not None else a
    rm, rn = residual.stride() if residual is not None else (n, 1)
    total_tiles = triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"])
    num_sms = min(_device_sm_count(a.device), total_tiles)

    compiled = _gemm_persistent[(num_sms,)](
        a,
        b,
        bias if bias is not None else a,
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
        cfg.get("group", 8),
        bias is not None,
        activation == "gelu",
        fast_gelu,
        residual is not None,
        even_k,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
    )
    capture(compiled, "gemm-persistent")
    return out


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
    sm_89 FP8 Tensor Core ``tl.dot`` compatibility across Triton 3.4-3.9+.
    """
    m, k = a_fp8.shape
    n = b_fp8.shape[1]
    a_in = a_fp8.contiguous()
    b_in = b_fp8 if b_fp8.stride(0) == 1 else b_fp8.t().contiguous().t()

    default_cfg = (
        {"bm": 128, "bn": 128, "bk": 64, "warps": 4, "stages": 3, "group": 8}
        if min(m, n) >= 512 and k >= 64
        else {"bm": 64, "bn": 64, "bk": 64, "warps": 4, "stages": 3, "group": 8}
    )
    cfg = config or default_cfg

    sa = (
        torch.tensor([float(scale_a)], device=a_in.device, dtype=torch.float32)
        if isinstance(scale_a, (int, float))
        else scale_a.to(device=a_in.device, dtype=torch.float32).contiguous().reshape(-1)
    )
    sb = (
        torch.tensor([float(scale_b)], device=a_in.device, dtype=torch.float32)
        if isinstance(scale_b, (int, float))
        else scale_b.to(device=a_in.device, dtype=torch.float32).contiguous().reshape(-1)
    )
    per_row_a = sa.numel() == m and m > 1
    per_col_b = sb.numel() == n and n > 1

    out = torch.empty((m, n), device=a_in.device, dtype=out_dtype)
    bias_ptr = bias if bias is not None else out
    res_ptr = residual if residual is not None else out
    rm, rn = residual.stride() if residual is not None else (n, 1)
    even_k = k % cfg["bk"] == 0
    total_tiles = triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"])
    num_sms = min(_device_sm_count(a_in.device), total_tiles) if persistent else total_tiles

    compiled = _gemm_fp8[(num_sms,)](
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
        cfg.get("group", 8),
        per_row_a,
        per_col_b,
        bias is not None,
        activation == "gelu",
        residual is not None,
        even_k,
        persistent,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
    )
    capture(compiled, "gemm-fp8")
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
    cfg = config or {"bm": 32, "bn": 64, "bk": 32, "warps": 4, "stages": 2}
    m, k = a.shape
    n = b.shape[1]
    fused = variant in {"fused", "splitk"}
    epilogue = bias is not None or activation is not None or residual is not None
    fast_gelu = a.dtype in (torch.float16, torch.bfloat16)
    even_k = k % cfg["bk"] == 0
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
        compiled_s1 = _gemm_splitk[(triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]), k_splits)](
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
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
        )
        capture(compiled_s1, "gemm-splitk-s1")
        compiled_s2 = _gemm_splitk_reduce[(triton.cdiv(m * n, 256),)](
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
            num_warps=4,
            num_stages=2,
        )
        capture(compiled_s2, "gemm-splitk-s2")
        return out

    # Unfused variant stores FP32 intermediate, preserving identical epilogue precision.
    intermediate = (
        torch.empty((m, n), device=a.device, dtype=torch.float32) if epilogue and not fused else out
    )
    compiled = _gemm[(triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]),)](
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
        1 if variant == "basic" else cfg.get("group", 8),
        fused and bias is not None,
        fused and activation == "gelu",
        fast_gelu,
        fused and residual is not None,
        even_k,
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
    )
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

    launch = bind_compiled_kernel(
        _gemm,
        (triton.cdiv(m, cfg["bm"]) * triton.cdiv(n, cfg["bn"]),),
        (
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
            even_k,
        ),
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
    launch = bind_compiled_kernel(
        _gemm,
        grid,
        (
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
            even_k,
        ),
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
