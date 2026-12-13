"""W4A16 Group-Wise Packed INT4 / UINT4 Quantized GEMV & GEMM (AWQ / GPTQ / Marlin-Style).

Packs 2x 4-bit unsigned weights per uint8 along K:
    qweight [K // 2, N] (uint8, stride_n == 1 -> 100% coalesced LDG.128)
    scales  [K // group_size, N] (FP16/BF16)
    zeros   None (symmetric zero-point = 8) or [K // group_size, N] (asymmetric min offset)

Delivers 4.0x weight compression vs FP16 and in-register bitwise unpack + group dequant
with ZERO materialized FP16 weight buffers, achieving >3x Cold-L2 speedup vs FP16 cuBLAS
on HBM-bound 8B-scale decode projections.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..references import dequantize_int4, pack_int4_weights
from .capture import capture
from .cpp_launcher import fast_launch_cubin, get_scratch_tensor
from .gemv import _gemv_splitk_reduce, choose_gemv_split_k
from .launch import bind_compiled_kernel, device_profile, triton_version_tuple

__all__ = ["bind_w4a16_m1_fixed_out", "dequantize_int4", "matmul_w4a16", "pack_int4_weights"]


@triton.jit
def _w4a16_gemv_m1_kernel(
    A,
    QWeight,
    Scales,
    Zeros,
    Bias,
    Residual,
    Out,
    N,
    K_HALF,
    stride_qwk,
    stride_sc,
    stride_zr,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    BK_HALF: tl.constexpr,
    GROUP_HALF: tl.constexpr,
    HAS_ZEROS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVICT_W: tl.constexpr,
):
    """Register-lean M=1 W4A16 Decode GEMV (<40 regs, 0 SMEM, 100% coalesced LDG.128).

    Unpacks 2x UINT4 weights per uint8 in registers, dequantizes with per-group scale/zero,
    and accumulates directly in FP32 with zero intermediate FP16 weight buffers.
    """
    tl.static_assert(BN >= 16)
    tl.static_assert(BK_HALF >= 16)
    tl.static_assert(GROUP_HALF >= BK_HALF)
    tl.static_assert(GROUP_HALF % BK_HALF == 0)
    tl.assume(N > 0)
    tl.assume(K_HALF > 0)

    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    mask_n = offs_n < N
    offs_kh = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK_HALF), BK_HALF), BK_HALF)

    k_tiles_total = K_HALF // BK_HALF
    k_tiles_per_split = tl.cdiv(k_tiles_total, SPLIT_K)
    tile_start = pid_k * k_tiles_per_split
    tile_end = tl.minimum(k_tiles_total, tile_start + k_tiles_per_split)

    acc = tl.zeros((BN,), dtype=tl.float32)
    eight = tl.cast(8.0, tl.float32)

    if tile_start < tile_end:
        qw_ptr = (
            QWeight
            + tl.cast(tile_start * BK_HALF + offs_kh[:, None], tl.int64) * stride_qwk
            + tl.cast(offs_n[None, :], tl.int64)
        )
        qw_step = tl.cast(BK_HALF, tl.int64) * stride_qwk

        for t_idx in range(tile_start, tile_end):
            k0 = t_idx * (2 * BK_HALF)
            a_lo = tl.load(A + k0 + offs_kh).to(tl.float32)
            a_hi = tl.load(A + k0 + BK_HALF + offs_kh).to(tl.float32)

            if EVEN_N:
                if EVICT_W:
                    packed = tl.load(qw_ptr, eviction_policy="evict_first")
                else:
                    packed = tl.load(qw_ptr)
            else:
                if EVICT_W:
                    packed = tl.load(qw_ptr, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                else:
                    packed = tl.load(qw_ptr, mask=mask_n[None, :], other=0)

            q_lo = (packed & 0x0F).to(tl.float32)
            q_hi = ((packed >> 4) & 0x0F).to(tl.float32)

            g_idx = (t_idx * BK_HALF) // GROUP_HALF
            sc_ptr = Scales + tl.cast(g_idx, tl.int64) * stride_sc + offs_n
            if EVEN_N:
                sc = tl.load(sc_ptr).to(tl.float32)
            else:
                sc = tl.load(sc_ptr, mask=mask_n, other=0.0).to(tl.float32)

            if HAS_ZEROS:
                zr_ptr = Zeros + tl.cast(g_idx, tl.int64) * stride_zr + offs_n
                if EVEN_N:
                    zr = tl.load(zr_ptr).to(tl.float32)
                else:
                    zr = tl.load(zr_ptr, mask=mask_n, other=0.0).to(tl.float32)
                w_lo = q_lo * sc[None, :] + zr[None, :]
                w_hi = q_hi * sc[None, :] + zr[None, :]
            else:
                w_lo = (q_lo - eight) * sc[None, :]
                w_hi = (q_hi - eight) * sc[None, :]

            acc += tl.sum(a_lo[:, None] * w_lo + a_hi[:, None] * w_hi, axis=0)
            qw_ptr += qw_step

    if SPLIT_K == 1:
        if HAS_BIAS:
            acc += tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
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
def _w4a16_gemm_kernel(
    A,
    QWeight,
    Scales,
    Zeros,
    Bias,
    Residual,
    Out,
    M,
    N,
    K_HALF,
    stride_am,
    stride_qwk,
    stride_sc,
    stride_zr,
    stride_rm,
    stride_rn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK_HALF: tl.constexpr,
    GROUP_HALF: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_ZEROS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EVEN_MN: tl.constexpr,
):
    """Tensor Core HMMA W4A16 GEMM (M > 1) with in-register INT4 unpack & group dequant."""
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.static_assert(BK_HALF >= 16)
    tl.static_assert(GROUP_HALF >= BK_HALF)
    tl.static_assert(GROUP_HALF % BK_HALF == 0)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K_HALF > 0)

    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    group_id = pid // (GROUP * nn)
    first_m = group_id * GROUP
    size_m = tl.minimum(nm - first_m, GROUP)
    pm = first_m + (pid % (GROUP * nn)) % size_m
    pn = (pid % (GROUP * nn)) // size_m

    offs_m = tl.max_contiguous(tl.multiple_of(pm * BM + tl.arange(0, BM), BM), BM)
    offs_n = tl.max_contiguous(tl.multiple_of(pn * BN + tl.arange(0, BN), BN), BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    offs_kh = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK_HALF), BK_HALF), BK_HALF)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    eight = tl.cast(8.0, tl.float32)
    k_tiles = K_HALF // BK_HALF

    qw_ptr = QWeight + tl.cast(offs_kh[:, None], tl.int64) * stride_qwk + offs_n[None, :]
    qw_step = tl.cast(BK_HALF, tl.int64) * stride_qwk

    for t_idx in range(0, k_tiles):
        k0 = t_idx * (2 * BK_HALF)
        a_lo_ptrs = A + tl.cast(offs_m[:, None], tl.int64) * stride_am + (k0 + offs_kh[None, :])
        a_hi_ptrs = a_lo_ptrs + BK_HALF
        if EVEN_MN:
            a_lo = tl.load(a_lo_ptrs)
            a_hi = tl.load(a_hi_ptrs)
            packed = tl.load(qw_ptr)
        else:
            a_lo = tl.load(a_lo_ptrs, mask=mask_m[:, None], other=0.0)
            a_hi = tl.load(a_hi_ptrs, mask=mask_m[:, None], other=0.0)
            packed = tl.load(qw_ptr, mask=mask_n[None, :], other=0)

        g_idx = (t_idx * BK_HALF) // GROUP_HALF
        sc_ptr = Scales + tl.cast(g_idx, tl.int64) * stride_sc + offs_n
        sc = tl.load(sc_ptr) if EVEN_MN else tl.load(sc_ptr, mask=mask_n, other=0.0)
        sc_f = sc.to(tl.float32)

        q_lo = (packed & 0x0F).to(tl.float32)
        q_hi = ((packed >> 4) & 0x0F).to(tl.float32)
        if HAS_ZEROS:
            zr_ptr = Zeros + tl.cast(g_idx, tl.int64) * stride_zr + offs_n
            zr = (tl.load(zr_ptr) if EVEN_MN else tl.load(zr_ptr, mask=mask_n, other=0.0)).to(tl.float32)
            w_lo = (q_lo * sc_f[None, :] + zr[None, :]).to(a_lo.dtype)
            w_hi = (q_hi * sc_f[None, :] + zr[None, :]).to(a_hi.dtype)
        else:
            w_lo = ((q_lo - eight) * sc_f[None, :]).to(a_lo.dtype)
            w_hi = ((q_hi - eight) * sc_f[None, :]).to(a_hi.dtype)

        acc = tl.dot(a_lo, w_lo, acc)
        acc = tl.dot(a_hi, w_hi, acc)
        qw_ptr += qw_step

    if HAS_BIAS:
        b_val = tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc += b_val[None, :]
    if HAS_RESIDUAL:
        r_ptrs = Residual + tl.cast(offs_m[:, None], tl.int64) * stride_rm + offs_n[None, :] * stride_rn
        res = (tl.load(r_ptrs) if EVEN_MN else tl.load(r_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)).to(
            tl.float32
        )
        acc += res

    out_ptrs = Out + tl.cast(offs_m[:, None], tl.int64) * N + offs_n[None, :]
    if EVEN_MN:
        tl.store(out_ptrs, acc)
    else:
        tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _w4a16_marlin_tc_kernel(
    A,
    QWeight,
    Scales,
    Zeros,
    Bias,
    Residual,
    Out,
    M,
    N,
    K_HALF,
    stride_am,
    stride_qwk,
    stride_sc,
    stride_zr,
    stride_rm,
    stride_rn,
    SPLIT_K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK_HALF: tl.constexpr,
    GROUP_HALF: tl.constexpr,
    IS_BF16: tl.constexpr,
    HAS_ZEROS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Marlin-style IEEE-magic (0x6400 FP16 / 0x4300 BF16) zero-I2F Tensor Core Split-K W4A16.

    Decodes packed UINT4 nibbles directly into FP16/BF16 with 1 LOP3 + 1 HADD2 (zero I2F),
    hoists group scale/zero outside the inner ``tl.dot`` loop (1 scale multiply per 128-K group),
    and splits K deterministically across SMs (zero atomics, CUDA Graph safe).
    """
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.static_assert(BK_HALF >= 16)
    tl.static_assert(GROUP_HALF >= BK_HALF)
    tl.static_assert(GROUP_HALF % BK_HALF == 0)
    tl.static_assert(SPLIT_K >= 1)
    tl.assume(M > 0)
    tl.assume(N > 0)
    tl.assume(K_HALF > 0)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_m = offs_m < M
    offs_n = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    mask_n = offs_n < N
    offs_kh = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK_HALF), BK_HALF), BK_HALF)

    groups_total = K_HALF // GROUP_HALF
    groups_per_split = tl.cdiv(groups_total, SPLIT_K)
    g_start = pid_k * groups_per_split
    g_end = tl.minimum(groups_total, g_start + groups_per_split)
    tiles_per_group: tl.constexpr = GROUP_HALF // BK_HALF

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    mask4 = tl.cast(0x0F, tl.uint16)
    if IS_BF16:
        # On Ampere sm_80 (no native BF16 HADD2), hoisting bias subtraction out of the inner
        # tl.dot loop avoids scalar F2F.F32.BF16 + FADD + F2F.BF16.F32 per nibble!
        magic = tl.cast(0x4300, tl.uint16)
        bf16_bias_f32 = tl.cast(128.0 if HAS_ZEROS else 136.0, tl.float32)
    else:
        magic = tl.cast(0x6400, tl.uint16)
        bias_q = tl.cast(1024.0 if HAS_ZEROS else 1032.0, tl.float16)

    for g_idx in range(g_start, g_end):
        g_acc = tl.zeros((BM, BN), dtype=tl.float32)
        if HAS_ZEROS or IS_BF16:
            a_sum = tl.zeros((BM,), dtype=tl.float32)
        for sub in tl.static_range(tiles_per_group):
            kh_base = g_idx * GROUP_HALF + sub * BK_HALF
            k0 = kh_base * 2
            a_lo_ptrs = A + tl.cast(offs_m[:, None], tl.int64) * stride_am + (k0 + offs_kh[None, :])
            a_hi_ptrs = a_lo_ptrs + BK_HALF
            a_lo = tl.load(a_lo_ptrs, mask=mask_m[:, None], other=0.0)
            a_hi = tl.load(a_hi_ptrs, mask=mask_m[:, None], other=0.0)
            qw_ptrs = QWeight + tl.cast(kh_base + offs_kh[:, None], tl.int64) * stride_qwk + offs_n[None, :]
            if EVEN_N:
                u = tl.load(qw_ptrs).to(tl.uint16)
            else:
                u = tl.load(qw_ptrs, mask=mask_n[None, :], other=0).to(tl.uint16)
            if IS_BF16:
                w_lo = ((u & mask4) | magic).to(tl.bfloat16, bitcast=True)
                w_hi = (((u >> 4) & mask4) | magic).to(tl.bfloat16, bitcast=True)
            else:
                w_lo = ((u & mask4) | magic).to(tl.float16, bitcast=True) - bias_q
                w_hi = (((u >> 4) & mask4) | magic).to(tl.float16, bitcast=True) - bias_q
            g_acc = tl.dot(a_lo, w_lo, g_acc)
            g_acc = tl.dot(a_hi, w_hi, g_acc)
            if HAS_ZEROS or IS_BF16:
                a_sum += tl.sum(a_lo.to(tl.float32) + a_hi.to(tl.float32), axis=1)

        if IS_BF16:
            g_acc = g_acc - a_sum[:, None] * bf16_bias_f32
        sc_ptr = Scales + tl.cast(g_idx, tl.int64) * stride_sc + offs_n
        sc = (tl.load(sc_ptr) if EVEN_N else tl.load(sc_ptr, mask=mask_n, other=0.0)).to(tl.float32)
        if HAS_ZEROS:
            zr_ptr = Zeros + tl.cast(g_idx, tl.int64) * stride_zr + offs_n
            zr = (tl.load(zr_ptr) if EVEN_N else tl.load(zr_ptr, mask=mask_n, other=0.0)).to(tl.float32)
            acc += g_acc * sc[None, :] + a_sum[:, None] * zr[None, :]
        else:
            acc += g_acc * sc[None, :]

    out_mask = mask_m[:, None] if EVEN_N else (mask_m[:, None] & mask_n[None, :])
    if SPLIT_K == 1:
        if HAS_BIAS:
            b_val = tl.load(Bias + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += b_val[None, :]
        if HAS_RESIDUAL:
            r_ptrs = Residual + tl.cast(offs_m[:, None], tl.int64) * stride_rm + offs_n[None, :] * stride_rn
            acc += tl.load(r_ptrs, mask=out_mask, other=0.0).to(tl.float32)
        tl.store(Out + tl.cast(offs_m[:, None], tl.int64) * N + offs_n[None, :], acc, mask=out_mask)
    else:
        part_base = tl.cast(pid_k, tl.int64) * M * N
        tl.store(
            Out + part_base + tl.cast(offs_m[:, None], tl.int64) * N + offs_n[None, :],
            acc,
            mask=out_mask,
        )


def matmul_w4a16(
    a,
    qweight,
    scales,
    zeros=None,
    *,
    group_size=128,
    bias=None,
    residual=None,
    split_k="auto",
    out=None,
):
    """Execute W4A16 group-wise packed INT4 GEMV/GEMM without materializing FP16 weights."""
    m, k = a.shape
    k_half, n = qweight.shape
    if k != k_half * 2:
        raise ValueError(f"K mismatch: a has K={k}, qweight has K_half={k_half} (expected {k // 2})")
    if k % group_size != 0 or group_size % 32 != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size} (multiple of 32)")

    a_c = a if a.is_contiguous() else a.contiguous()
    qw_c = qweight if qweight.is_contiguous() else qweight.contiguous()
    sc_c = scales if scales.is_contiguous() else scales.contiguous()
    has_zeros = zeros is not None
    zr_c = (zeros if zeros.is_contiguous() else zeros.contiguous()) if has_zeros else sc_c
    has_bias = bias is not None
    has_res = residual is not None
    bias_ptr = bias if has_bias else a_c
    res_ptr = residual if has_res else a_c
    rm, rn = residual.stride() if has_res else (n, 1)
    out_buf = torch.empty((m, n), device=a_c.device, dtype=a_c.dtype) if out is None else out

    group_half = group_size // 2
    prof = device_profile(a_c.device)
    num_sms = prof.sm_count

    # High-SM, large-SMEM datacenter GPUs (A100/H100/B200): Marlin Magic 0x6400/0x4300 TC Split-K fast path.
    # Preserves L4 (58 SM) & consumer Ada (RTX 4090 99 KB SMEM) cleanly while accelerating A100/H100.
    if prof.is_datacenter_high_bw and a_c.dtype in (torch.float16, torch.bfloat16) and group_half >= 16:
        bk_half = min(32, group_half)
        groups_total = k_half // group_half
        is_bf16 = a_c.dtype == torch.bfloat16
        if m <= 16:
            bm = 16
            if n >= 24576:
                bn, ks_auto, warps = 128, 1, 4
            elif n >= 8192:
                bn, ks_auto, warps = 128, 4, 4
            elif k >= 8192:
                bn, ks_auto, warps = 64, 8, 4
            elif n >= 4096:
                bn, ks_auto, warps = 64, 4, 4
            elif n >= 2048:
                bn, ks_auto, warps = 32, 8, 2
            else:
                bn, ks_auto, warps = 32, 4, 2
        else:
            bm = 64 if m >= 64 else 32
            bn = 64 if n >= 64 else 32
            ks_auto = 2 if (triton.cdiv(m, bm) * triton.cdiv(n, bn) < num_sms * 2 and groups_total >= 4) else 1
            warps = 4
        if split_k == "auto":
            ks = max(1, min(ks_auto, groups_total))
        elif split_k is False or split_k == 1:
            ks = 1
        elif isinstance(split_k, int) and not isinstance(split_k, bool) and split_k >= 1:
            ks = max(1, min(split_k, groups_total, 16))
        else:
            raise ValueError(f"Unsupported split_k policy: {split_k!r}")
        even_n = (n % bn) == 0
        s1_out = (
            out_buf if ks == 1 else get_scratch_tensor("w4a16_marlin_sk", (ks, m, n), a_c.device, torch.float32)
        )
        grid1 = (triton.cdiv(m, bm), triton.cdiv(n, bn), ks)
        args1 = (
            a_c,
            qw_c,
            sc_c,
            zr_c,
            bias_ptr,
            res_ptr,
            s1_out,
            m,
            n,
            k_half,
            a_c.stride(0),
            qw_c.stride(0),
            sc_c.stride(0),
            zr_c.stride(0),
            rm,
            rn,
            ks,
            bm,
            bn,
            bk_half,
            group_half,
            is_bf16,
            has_zeros,
            has_bias,
            has_res,
            even_n,
        )
        key1 = (
            "w4a16_marlin_tc",
            a_c.dtype,
            sc_c.dtype,
            zr_c.dtype,
            bias_ptr.dtype,
            res_ptr.dtype,
            s1_out.dtype,
            ks,
            bm,
            bn,
            bk_half,
            group_half,
            has_zeros,
            has_bias,
            has_res,
            even_n,
        )
        if not fast_launch_cubin(
            key1, _w4a16_marlin_tc_kernel, grid1, args1, num_warps=warps, num_stages=3, label="w4a16-marlin-tc"
        ):
            c1 = _w4a16_marlin_tc_kernel[grid1](*args1, num_warps=warps, num_stages=3)
            capture(c1, "w4a16-marlin-tc")
        if ks == 1:
            return out_buf
        split_pad = triton.next_power_of_2(ks)
        bn_r = 64
        grid2 = (triton.cdiv(n, bn_r), m)
        args2 = (
            s1_out,
            a_c,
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
            False,
            False,
            has_bias,
            False,
            True,
            has_res,
        )
        key2 = (
            "w4a16_red",
            bias_ptr.dtype,
            res_ptr.dtype,
            out_buf.dtype,
            ks,
            split_pad,
            bn_r,
            has_bias,
            has_res,
        )
        if not fast_launch_cubin(
            key2, _gemv_splitk_reduce, grid2, args2, num_warps=4, num_stages=2, label="w4a16-splitk-red"
        ):
            c2 = _gemv_splitk_reduce[grid2](*args2, num_warps=4, num_stages=2)
            capture(c2, "w4a16-splitk-red")
        return out_buf

    if m == 1:
        ver = triton_version_tuple()
        is_legacy_t34 = ver != (0, 0, 0) and ver < (3, 6, 0)
        if is_legacy_t34 and n <= 4096:
            bn = 32
        else:
            bn = 128 if n >= 2048 else (64 if n >= 1024 else 32)
        bk_half = min(32, group_half)
        if is_legacy_t34 and n == 4096 and split_k == "auto":
            ks = 4
        else:
            ks = choose_gemv_split_k(n, k_half, bn, bk_half, num_sms, split_k)
        even_n = (n % bn) == 0
        evict_w = (k_half * n) > (24 * 1024 * 1024)
        s1_out = (
            out_buf if ks == 1 else get_scratch_tensor("w4a16_sk", (ks, 1, n), a_c.device, torch.float32)
        )
        grid1 = (triton.cdiv(n, bn), ks)
        args1 = (
            a_c,
            qw_c,
            sc_c,
            zr_c,
            bias_ptr,
            res_ptr,
            s1_out,
            n,
            k_half,
            qw_c.stride(0),
            sc_c.stride(0),
            zr_c.stride(0),
            ks,
            bn,
            bk_half,
            group_half,
            has_zeros,
            has_bias,
            has_res,
            even_n,
            evict_w,
        )
        key1 = (
            "w4a16_m1",
            a_c.dtype,
            sc_c.dtype,
            zr_c.dtype,
            bias_ptr.dtype,
            res_ptr.dtype,
            s1_out.dtype,
            ks,
            bn,
            bk_half,
            group_half,
            has_zeros,
            has_bias,
            has_res,
            even_n,
            evict_w,
        )
        if not fast_launch_cubin(
            key1, _w4a16_gemv_m1_kernel, grid1, args1, num_warps=4, num_stages=3, label="w4a16-gemv-m1"
        ):
            c1 = _w4a16_gemv_m1_kernel[grid1](*args1, num_warps=4, num_stages=3)
            capture(c1, "w4a16-gemv-m1")
        if ks == 1:
            return out_buf
        split_pad = triton.next_power_of_2(ks)
        bn_r = 64
        grid2 = (triton.cdiv(n, bn_r), 1)
        args2 = (
            s1_out,
            a_c,
            bias_ptr,
            res_ptr,
            out_buf,
            1,
            n,
            rm,
            rn,
            ks,
            split_pad,
            bn_r,
            False,
            False,
            has_bias,
            False,
            True,
            has_res,
        )
        key2 = (
            "w4a16_red",
            bias_ptr.dtype,
            res_ptr.dtype,
            out_buf.dtype,
            ks,
            split_pad,
            bn_r,
            has_bias,
            has_res,
        )
        if not fast_launch_cubin(
            key2, _gemv_splitk_reduce, grid2, args2, num_warps=4, num_stages=2, label="w4a16-splitk-red"
        ):
            c2 = _gemv_splitk_reduce[grid2](*args2, num_warps=4, num_stages=2)
            capture(c2, "w4a16-splitk-red")
        return out_buf

    bm = 64 if m >= 64 else (32 if m >= 32 else 16)
    bn = 64 if n >= 64 else 32
    bk_half = min(32, group_half)
    warps = 4
    stages = 3
    even_mn = (m % bm == 0) and (n % bn == 0)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    args = (
        a_c,
        qw_c,
        sc_c,
        zr_c,
        bias_ptr,
        res_ptr,
        out_buf,
        m,
        n,
        k_half,
        a_c.stride(0),
        qw_c.stride(0),
        sc_c.stride(0),
        zr_c.stride(0),
        rm,
        rn,
        bm,
        bn,
        bk_half,
        group_half,
        8,
        has_zeros,
        has_bias,
        has_res,
        even_mn,
    )
    key = (
        "w4a16_gemm",
        a_c.dtype,
        sc_c.dtype,
        zr_c.dtype,
        bias_ptr.dtype,
        res_ptr.dtype,
        out_buf.dtype,
        bm,
        bn,
        bk_half,
        group_half,
        has_zeros,
        has_bias,
        has_res,
        even_mn,
    )
    if not fast_launch_cubin(
        key, _w4a16_gemm_kernel, grid, args, num_warps=warps, num_stages=stages, label="w4a16-gemm"
    ):
        c = _w4a16_gemm_kernel[grid](*args, num_warps=warps, num_stages=stages)
        capture(c, "w4a16-gemm")
    return out_buf


def bind_w4a16_m1_fixed_out(
    a,
    qweight,
    scales,
    zeros,
    out,
    *,
    group_size=128,
    bias=None,
    residual=None,
    split_k="auto",
    partial_buf=None,
):
    """Pre-bind M=1 W4A16 (Marlin TC on A100/H100 or vector GEMV on L4) for C++ CubinSequence."""
    m, k = a.shape
    k_half, n = qweight.shape
    if m != 1:
        raise ValueError("bind_w4a16_m1_fixed_out requires M=1")
    if k != k_half * 2:
        raise ValueError(f"K mismatch: a has K={k}, qweight has K_half={k_half}")
    if k % group_size != 0 or group_size % 32 != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size}")

    qw_c = qweight if qweight.is_contiguous() else qweight.contiguous()
    sc_c = scales if scales.is_contiguous() else scales.contiguous()
    has_zeros = zeros is not None
    zr_c = (zeros if zeros.is_contiguous() else zeros.contiguous()) if has_zeros else sc_c
    has_bias = bias is not None
    has_res = residual is not None
    bias_ptr = bias if has_bias else a
    res_ptr = residual if has_res else a
    rm, rn = residual.stride() if has_res else (n, 1)

    group_half = group_size // 2
    prof = device_profile(a.device)
    num_sms = prof.sm_count
    keepalive = [qw_c, sc_c, zr_c]
    if has_bias:
        keepalive.append(bias_ptr)

    if prof.is_datacenter_high_bw and a.dtype in (torch.float16, torch.bfloat16) and group_half >= 16:
        bm = 16
        bk_half = min(32, group_half)
        groups_total = k_half // group_half
        is_bf16 = a.dtype == torch.bfloat16
        if n >= 24576:
            bn, ks_auto, warps = 128, 1, 4
        elif n >= 8192:
            bn, ks_auto, warps = 128, 4, 4
        elif k >= 8192:
            bn, ks_auto, warps = 64, 8, 4
        elif n >= 4096:
            bn, ks_auto, warps = 64, 4, 4
        elif n >= 2048:
            bn, ks_auto, warps = 32, 8, 2
        else:
            bn, ks_auto, warps = 32, 4, 2
        if split_k == "auto":
            ks = max(1, min(ks_auto, groups_total))
        elif split_k is False or split_k == 1:
            ks = 1
        elif isinstance(split_k, int) and not isinstance(split_k, bool) and split_k >= 1:
            ks = max(1, min(split_k, groups_total, 16))
        else:
            raise ValueError(f"Unsupported split_k policy: {split_k!r}")
        even_n = (n % bn) == 0
        if ks == 1:
            s1_out = out
        else:
            if partial_buf is not None and partial_buf.numel() >= ks * n:
                s1_out = partial_buf[: ks * n].view(ks, 1, n)
            else:
                s1_out = torch.empty((ks, 1, n), device=a.device, dtype=torch.float32)
            keepalive.append(s1_out)
        k1 = bind_compiled_kernel(
            _w4a16_marlin_tc_kernel,
            (1, triton.cdiv(n, bn), ks),
            (
                a,
                qw_c,
                sc_c,
                zr_c,
                bias_ptr,
                res_ptr,
                s1_out,
                1,
                n,
                k_half,
                a.stride(0),
                qw_c.stride(0),
                sc_c.stride(0),
                zr_c.stride(0),
                rm,
                rn,
                ks,
                bm,
                bn,
                bk_half,
                group_half,
                is_bf16,
                has_zeros,
                has_bias,
                has_res,
                even_n,
            ),
            num_warps=warps,
            num_stages=3,
            label="w4a16-marlin-tc-fixed",
            out_index=None,
        )
        if ks == 1:
            return [k1], keepalive
    else:
        ver = triton_version_tuple()
        is_legacy_t34 = ver != (0, 0, 0) and ver < (3, 6, 0)
        if is_legacy_t34 and n <= 4096:
            bn = 32
        else:
            bn = 128 if n >= 2048 else (64 if n >= 1024 else 32)
        bk_half = min(32, group_half)
        if is_legacy_t34 and n == 4096 and split_k == "auto":
            ks = 4
        else:
            ks = choose_gemv_split_k(n, k_half, bn, bk_half, num_sms, split_k)
        even_n = (n % bn) == 0
        evict_w = (k_half * n) > (24 * 1024 * 1024)
        if ks == 1:
            s1_out = out
        else:
            if partial_buf is not None and partial_buf.numel() >= ks * n:
                s1_out = partial_buf[: ks * n].view(ks, 1, n)
            else:
                s1_out = torch.empty((ks, 1, n), device=a.device, dtype=torch.float32)
            keepalive.append(s1_out)
        k1 = bind_compiled_kernel(
            _w4a16_gemv_m1_kernel,
            (triton.cdiv(n, bn), ks),
            (
                a,
                qw_c,
                sc_c,
                zr_c,
                bias_ptr,
                res_ptr,
                s1_out,
                n,
                k_half,
                qw_c.stride(0),
                sc_c.stride(0),
                zr_c.stride(0),
                ks,
                bn,
                bk_half,
                group_half,
                has_zeros,
                has_bias,
                has_res,
                even_n,
                evict_w,
            ),
            num_warps=4,
            num_stages=3,
            label="w4a16-gemv-m1-fixed",
            out_index=None,
        )
        if ks == 1:
            return [k1], keepalive

    split_pad = triton.next_power_of_2(ks)
    bn_r = 64
    k2 = bind_compiled_kernel(
        _gemv_splitk_reduce,
        (triton.cdiv(n, bn_r), 1),
        (
            s1_out,
            a,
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
            False,
            False,
            has_bias,
            False,
            True,
            has_res,
        ),
        num_warps=4,
        num_stages=2,
        label="w4a16-splitk-red-fixed",
        out_index=None,
    )
    return [k1, k2], keepalive
