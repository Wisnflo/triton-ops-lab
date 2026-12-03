"""Implicit GEMM Conv2D: 1x1 strided GEMM, div-free pipelined 3x3 (cp.async/LDGSTS.128), NHWC 16B & ReLU."""

import torch
import triton
import triton.language as tl

from ..contracts import BoundTensorGuard
from .capture import capture
from .launch import bind_compiled_kernel


@triton.jit
def _conv1x1(
    X,
    W,
    Out,
    C: tl.constexpr,
    H: tl.constexpr,
    WI: tl.constexpr,
    OC: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    RELU: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    DIRECT_GEMM: tl.constexpr,
):
    """1x1 NCHW Conv2D as strided GEMM W[OC, C] @ X[b, C, OH*OW] with zero im2col coord math."""
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.static_assert(BK >= 16)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch = tl.program_id(2)

    pos = tl.max_contiguous(tl.multiple_of(pid_m * BM + tl.arange(0, BM), BM), BM)
    oc = pid_n * BN + tl.arange(0, BN)
    rr = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

    hw_out = OH * OW
    hw_in = H * WI
    pos_in_range = pos < hw_out
    oc_valid = oc < OC

    if DIRECT_GEMM:
        spatial_off = pos
        xy_valid = pos_in_range
    else:
        oy = pos // OW
        ox = pos % OW
        iy = oy * STRIDE - PAD
        ix = ox * STRIDE - PAD
        xy_valid = pos_in_range & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < WI)
        spatial_off = tl.where(xy_valid, iy * WI + ix, 0)

    batch_in = tl.cast(batch, tl.int64) * C * hw_in
    w_ptrs = W + oc[:, None] * C + rr[None, :]
    x_ptrs = X + batch_in + rr[:, None] * hw_in + spatial_off[None, :]

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    even_c = (C % BK) == 0
    for c_blk in range(0, tl.cdiv(C, BK)):
        if even_c:
            w = tl.load(w_ptrs, mask=oc_valid[:, None], other=0.0)
            x = tl.load(x_ptrs, mask=xy_valid[None, :], other=0.0)
        else:
            c_rem = C - c_blk * BK
            c_valid = rr < c_rem
            w = tl.load(w_ptrs, mask=oc_valid[:, None] & c_valid[None, :], other=0.0)
            x = tl.load(x_ptrs, mask=c_valid[:, None] & xy_valid[None, :], other=0.0)
        acc = tl.dot(w, x, acc)
        w_ptrs += BK
        x_ptrs += BK * hw_in

    if RELU:
        acc = tl.maximum(acc, 0.0)

    batch_out = tl.cast(batch, tl.int64) * OC * hw_out
    out_ptrs = Out + batch_out + oc[:, None] * hw_out + pos[None, :]
    tl.store(out_ptrs, acc, mask=oc_valid[:, None] & pos_in_range[None, :])


@triton.jit
def _conv(
    X,
    W,
    Out,
    C: tl.constexpr,
    H: tl.constexpr,
    WI: tl.constexpr,
    OC: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    RELU: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """3x3 NCHW Conv2D with single dynamic packed-K loop (cp.async/LDGSTS.128) and zero K-loop divisions.

    Packs K = C * 9 into a single dynamic loop of length cdiv(C * 9, BK) so Triton's
    software pipeliner issues cp.async / LDGSTS.128 on W[OC, C*9] (16B-aligned when
    C % 8 == 0) while tracking (ch, rem, ky, kx) via addition + comparisons (zero div/rem).
    """
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.static_assert(BK >= 16)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch = tl.program_id(2)

    pos = tl.max_contiguous(tl.multiple_of(pid_m * BM + tl.arange(0, BM), BM), BM)
    oc = pid_n * BN + tl.arange(0, BN)
    rr = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

    hw_out = OH * OW
    hw_in = H * WI
    k_total = C * 9
    pos_valid = pos < hw_out
    oc_valid = oc < OC

    oy = pos // OW
    ox = pos % OW
    base_iy = oy * STRIDE - PAD
    base_ix = ox * STRIDE - PAD
    batch_in = tl.cast(batch, tl.int64) * C * hw_in

    # Initial (ch, rem, ky, kx) for r = rr (constant-folded outside K-loop).
    ch = rr // 9
    rem = rr % 9
    ky = tl.where(rem >= 6, 2, tl.where(rem >= 3, 1, 0))
    kx = rem - ky * 3

    dc = BK // 9
    drem = BK % 9
    even_k = (k_total % BK) == 0

    w_ptrs = W + oc[:, None] * k_total + rr[None, :]
    acc = tl.zeros((BN, BM), dtype=tl.float32)

    for block in range(0, tl.cdiv(k_total, BK)):
        iy = base_iy[None, :] + ky[:, None]
        ix = base_ix[None, :] + kx[:, None]
        xy_valid = pos_valid[None, :] & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < WI)
        x_addr = batch_in + ch[:, None] * hw_in + iy * WI + ix
        if even_k:
            w = tl.load(w_ptrs, mask=oc_valid[:, None], other=0.0)
            x = tl.load(X + x_addr, mask=xy_valid, other=0.0)
        else:
            k_rem = k_total - block * BK
            k_valid = rr < k_rem
            w = tl.load(w_ptrs, mask=oc_valid[:, None] & k_valid[None, :], other=0.0)
            x = tl.load(X + x_addr, mask=k_valid[:, None] & xy_valid, other=0.0)
        acc = tl.dot(w, x, acc)
        w_ptrs += BK

        # Zero-division recurrence for r += BK (rem in [0, 8], drem in [0, 8]).
        rem_next = rem + drem
        carry_c = rem_next >= 9
        rem = tl.where(carry_c, rem_next - 9, rem_next)
        ch = ch + dc + tl.where(carry_c, 1, 0)
        ky = tl.where(rem >= 6, 2, tl.where(rem >= 3, 1, 0))
        kx = rem - ky * 3

    if RELU:
        acc = tl.maximum(acc, 0.0)

    batch_out = tl.cast(batch, tl.int64) * OC * hw_out
    out_ptrs = Out + batch_out + oc[:, None] * hw_out + pos[None, :]
    tl.store(out_ptrs, acc, mask=oc_valid[:, None] & pos_valid[None, :])


@triton.jit
def _conv_nhwc(
    X,
    W,
    Out,
    C: tl.constexpr,
    H: tl.constexpr,
    WI: tl.constexpr,
    OC: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    RELU: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """16B-aligned NHWC implicit GEMM with single dynamic loop for cp.async / LDGSTS.128.

    Flattens (ky, kx, c_blk) into one dynamic loop of length KH * KW * cdiv(C, BK)
    with a zero-division recurrence so Triton pipelines cp.async / LDGSTS.128 on
    both X[B,H,W,C] and W[KH,KW,C,OC] whenever C and OC are multiples of 8.
    """
    tl.static_assert(BM >= 16)
    tl.static_assert(BN >= 16)
    tl.static_assert(BK >= 16)

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    batch = tl.program_id(2)

    pos = pid_m * BM + tl.arange(0, BM)
    oc = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
    rr = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

    hw_out = OH * OW
    pos_valid = pos < hw_out
    oc_valid = oc < OC
    oy = pos // OW
    ox = pos % OW
    base_iy = oy * STRIDE - PAD
    base_ix = ox * STRIDE - PAD
    batch_in = tl.cast(batch, tl.int64) * H * WI * C

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    c_tiles = tl.cdiv(C, BK)
    even_c = (C % BK) == 0

    if KH == 1 and KW == 1:
        xy_valid = pos_valid & (base_iy >= 0) & (base_iy < H) & (base_ix >= 0) & (base_ix < WI)
        pix_off = tl.where(xy_valid, (base_iy * WI + base_ix) * C, 0)
        x_ptrs = X + batch_in + pix_off[:, None] + rr[None, :]
        w_ptrs = W + rr[:, None] * OC + oc[None, :]
        for c_blk in range(0, c_tiles):
            if even_c:
                x = tl.load(x_ptrs, mask=xy_valid[:, None], other=0.0)
                w = tl.load(w_ptrs, mask=oc_valid[None, :], other=0.0)
            else:
                c_rem = C - c_blk * BK
                c_valid = rr < c_rem
                x = tl.load(x_ptrs, mask=xy_valid[:, None] & c_valid[None, :], other=0.0)
                w = tl.load(w_ptrs, mask=c_valid[:, None] & oc_valid[None, :], other=0.0)
            acc = tl.dot(x, w, acc)
            x_ptrs += BK
            w_ptrs += BK * OC
    else:
        total_steps = KH * KW * c_tiles
        zero = pid_m * 0
        ky = zero
        kx = zero
        c_blk = zero
        k_sub = zero
        for _step in range(0, total_steps):
            iy = base_iy + ky
            ix = base_ix + kx
            xy_valid = pos_valid & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < WI)
            pix_off = tl.where(xy_valid, (iy * WI + ix) * C, 0)
            c_base = c_blk * BK
            x_ptrs = X + batch_in + pix_off[:, None] + (c_base + rr[None, :])
            w_ptrs = W + (k_sub * C + c_base + rr[:, None]) * OC + oc[None, :]
            if even_c:
                x = tl.load(x_ptrs, mask=xy_valid[:, None], other=0.0)
                w = tl.load(w_ptrs, mask=oc_valid[None, :], other=0.0)
            else:
                c_rem = C - c_base
                c_valid = rr < c_rem
                x = tl.load(x_ptrs, mask=xy_valid[:, None] & c_valid[None, :], other=0.0)
                w = tl.load(w_ptrs, mask=c_valid[:, None] & oc_valid[None, :], other=0.0)
            acc = tl.dot(x, w, acc)

            if c_tiles == 1:
                k_sub = k_sub + 1
                kx_next = kx + 1
                wrap_x = kx_next == KW
                kx = tl.where(wrap_x, 0, kx_next)
                ky = ky + tl.where(wrap_x, 1, 0)
            else:
                c_next = c_blk + 1
                wrap_c = c_next == c_tiles
                c_blk = tl.where(wrap_c, 0, c_next)
                k_sub = k_sub + tl.where(wrap_c, 1, 0)
                kx_inc = kx + tl.where(wrap_c, 1, 0)
                wrap_x = kx_inc == KW
                kx = tl.where(wrap_x, 0, kx_inc)
                ky = ky + tl.where(wrap_x, 1, 0)

    if RELU:
        acc = tl.maximum(acc, 0.0)

    batch_out = tl.cast(batch, tl.int64) * hw_out * OC
    out_ptrs = Out + batch_out + pos[:, None] * OC + oc[None, :]
    tl.store(out_ptrs, acc, mask=pos_valid[:, None] & oc_valid[None, :])


def conv2d(x, weight, stride=1, padding=0, config=None, *, activation=None):
    cfg = config or {"bm": 32, "bn": 32, "bk": 32, "warps": 4, "stages": 2}
    b, c, h, w = x.shape
    oc, _, kh, kw = weight.shape
    oh, ow = (h + 2 * padding - kh) // stride + 1, (w + 2 * padding - kw) // stride + 1
    out = torch.empty((b, oc, oh, ow), device=x.device, dtype=x.dtype)
    relu = activation == "relu"
    grid = (triton.cdiv(oh * ow, cfg["bm"]), triton.cdiv(oc, cfg["bn"]), b)
    if kh == 1 and kw == 1:
        direct_gemm = stride == 1 and padding == 0
        compiled = _conv1x1[grid](
            x,
            weight,
            out,
            c,
            h,
            w,
            oc,
            oh,
            ow,
            stride,
            padding,
            relu,
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
            direct_gemm,
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
        )
        capture(compiled, "conv2d-1x1")
        return out

    compiled = _conv[grid](
        x,
        weight,
        out,
        c,
        h,
        w,
        oc,
        oh,
        ow,
        stride,
        padding,
        relu,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
    )
    capture(compiled, "conv2d")
    return out


def prepare_conv2d(x, weight, stride=1, padding=0, config=None, *, activation=None):
    """Pre-bind CUDA conv2d inputs and compiled kernel after public validation."""
    cfg = dict(config or {"bm": 32, "bn": 32, "bk": 32, "warps": 4, "stages": 2})
    b, c, h, w = x.shape
    oc, _, kh, kw = weight.shape
    oh, ow = (h + 2 * padding - kh) // stride + 1, (w + 2 * padding - kw) // stride + 1
    guard = BoundTensorGuard((x, weight))
    grid = (triton.cdiv(oh * ow, cfg["bm"]), triton.cdiv(oc, cfg["bn"]), b)
    shape = (b, oc, oh, ow)
    device = x.device
    dtype = x.dtype
    dummy_out = torch.empty(shape, device=device, dtype=dtype)
    relu = activation == "relu"

    if kh == 1 and kw == 1:
        direct_gemm = stride == 1 and padding == 0
        launch = bind_compiled_kernel(
            _conv1x1,
            grid,
            (
                x,
                weight,
                dummy_out,
                c,
                h,
                w,
                oc,
                oh,
                ow,
                stride,
                padding,
                relu,
                cfg["bm"],
                cfg["bn"],
                cfg["bk"],
                direct_gemm,
            ),
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
            label="conv2d-1x1-prepared",
            out_index=2,
        )
    else:
        launch = bind_compiled_kernel(
            _conv,
            grid,
            (
                x,
                weight,
                dummy_out,
                c,
                h,
                w,
                oc,
                oh,
                ow,
                stride,
                padding,
                relu,
                cfg["bm"],
                cfg["bn"],
                cfg["bk"],
            ),
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
            label="conv2d-prepared",
            out_index=2,
        )

    def invoke():
        guard.check()
        return launch(torch.empty(shape, device=device, dtype=dtype))

    invoke.compiled = launch.compiled
    return invoke


def pack_weight_khwc(weight_oihw):
    """Convert OIHW weight [OC, C, KH, KW] into contiguous [KH, KW, C, OC] for NHWC kernel."""
    return weight_oihw.permute(2, 3, 1, 0).contiguous()


def conv2d_nhwc(x_nhwc, weight_khwc, stride=1, padding=0, config=None, *, activation=None):
    """16B-aligned NHWC Conv2D operating on [B, H, W, C] and [KH, KW, C, OC]."""
    cfg = config or {"bm": 32, "bn": 32, "bk": 32, "warps": 4, "stages": 2}
    b, h, w, c = x_nhwc.shape
    kh, kw, _, oc = weight_khwc.shape
    oh, ow = (h + 2 * padding - kh) // stride + 1, (w + 2 * padding - kw) // stride + 1
    out = torch.empty((b, oh, ow, oc), device=x_nhwc.device, dtype=x_nhwc.dtype)
    relu = activation == "relu"
    grid = (triton.cdiv(oh * ow, cfg["bm"]), triton.cdiv(oc, cfg["bn"]), b)
    compiled = _conv_nhwc[grid](
        x_nhwc,
        weight_khwc,
        out,
        c,
        h,
        w,
        oc,
        kh,
        kw,
        oh,
        ow,
        stride,
        padding,
        relu,
        cfg["bm"],
        cfg["bn"],
        cfg["bk"],
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
    )
    capture(compiled, "conv2d-nhwc")
    return out


def prepare_conv2d_nhwc(x_nhwc, weight_khwc, stride=1, padding=0, config=None, *, activation=None):
    """Pre-bind 16B-aligned NHWC Conv2D inputs and compiled kernel."""
    cfg = dict(config or {"bm": 32, "bn": 32, "bk": 32, "warps": 4, "stages": 2})
    b, h, w, c = x_nhwc.shape
    kh, kw, _, oc = weight_khwc.shape
    oh, ow = (h + 2 * padding - kh) // stride + 1, (w + 2 * padding - kw) // stride + 1
    guard = BoundTensorGuard((x_nhwc, weight_khwc))
    grid = (triton.cdiv(oh * ow, cfg["bm"]), triton.cdiv(oc, cfg["bn"]), b)
    shape = (b, oh, ow, oc)
    device = x_nhwc.device
    dtype = x_nhwc.dtype
    dummy_out = torch.empty(shape, device=device, dtype=dtype)
    relu = activation == "relu"
    launch = bind_compiled_kernel(
        _conv_nhwc,
        grid,
        (
            x_nhwc,
            weight_khwc,
            dummy_out,
            c,
            h,
            w,
            oc,
            kh,
            kw,
            oh,
            ow,
            stride,
            padding,
            relu,
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="conv2d-nhwc-prepared",
        out_index=2,
    )

    def invoke():
        guard.check()
        return launch(torch.empty(shape, device=device, dtype=dtype))

    invoke.compiled = launch.compiled
    return invoke


def bind_conv2d_fixed_out(x, weight, out, stride=1, padding=0, config=None, *, activation=None):
    """Pre-bind NCHW Conv2D writing directly into a fixed pre-allocated scratch tensor."""
    cfg = dict(config or {"bm": 32, "bn": 32, "bk": 32, "warps": 4, "stages": 2})
    b, c, h, w = x.shape
    oc, _, kh, kw = weight.shape
    oh, ow = (h + 2 * padding - kh) // stride + 1, (w + 2 * padding - kw) // stride + 1
    grid = (triton.cdiv(oh * ow, cfg["bm"]), triton.cdiv(oc, cfg["bn"]), b)
    relu = activation == "relu"
    if kh == 1 and kw == 1:
        direct_gemm = stride == 1 and padding == 0
        return bind_compiled_kernel(
            _conv1x1,
            grid,
            (
                x,
                weight,
                out,
                c,
                h,
                w,
                oc,
                oh,
                ow,
                stride,
                padding,
                relu,
                cfg["bm"],
                cfg["bn"],
                cfg["bk"],
                direct_gemm,
            ),
            num_warps=cfg["warps"],
            num_stages=cfg["stages"],
            label="conv2d-1x1-fixed",
            out_index=None,
        )
    return bind_compiled_kernel(
        _conv,
        grid,
        (
            x,
            weight,
            out,
            c,
            h,
            w,
            oc,
            oh,
            ow,
            stride,
            padding,
            relu,
            cfg["bm"],
            cfg["bn"],
            cfg["bk"],
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="conv2d-fixed",
        out_index=None,
    )
