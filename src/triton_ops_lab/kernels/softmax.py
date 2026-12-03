"""Row softmax with exp2 fast math and multi-row packing for small column counts."""

import torch
import triton
import triton.language as tl

from ..contracts import BoundTensorGuard
from .capture import capture
from .launch import bind_compiled_kernel

LOG2E = 1.4426950408889634


@triton.jit
def _softmax(
    X,
    Out,
    M,
    N,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    LOG2E_VAL: tl.constexpr,
):
    tl.static_assert(BLOCK_R >= 1)
    tl.static_assert(BLOCK_C >= 1)
    tl.assume(M > 0)
    tl.assume(N > 0)

    log2e = tl.cast(LOG2E_VAL, tl.float32)
    if BLOCK_R == 1:
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK_C)
        mask = col < N
        offset = tl.cast(row, tl.int64) * N + col
        x = tl.load(X + offset, mask=mask, other=-float("inf")).to(tl.float32)
        row_max = tl.max(x, axis=0)
        ref_max = tl.where(row_max == -float("inf"), 0.0, row_max)
        p = tl.math.exp2((x - ref_max) * log2e)
        denom = tl.sum(p, axis=0)
        inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        tl.store(Out + offset, p * inv_denom, mask=mask)
    else:
        rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = tl.arange(0, BLOCK_C)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        offset = tl.cast(rows[:, None], tl.int64) * N + cols[None, :]
        x = tl.load(X + offset, mask=mask, other=-float("inf")).to(tl.float32)
        row_max = tl.max(x, axis=1)
        ref_max = tl.where(row_max == -float("inf"), 0.0, row_max)
        p = tl.math.exp2((x - ref_max[:, None]) * log2e)
        denom = tl.sum(p, axis=1)
        inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        tl.store(Out + offset, p * inv_denom[:, None], mask=mask)


def _softmax_launch_params(m, n):
    block_c = triton.next_power_of_2(n)
    if block_c > 16384:
        raise ValueError("Draft row softmax supports at most 16384 columns")
    if m == 1 or block_c > 512:
        block_r = 1
    elif block_c <= 64:
        block_r = 8
    elif block_c <= 256:
        block_r = 4
    else:
        block_r = 2
    num_warps = 4 if block_c * block_r <= 2048 else 8
    grid = (triton.cdiv(m, block_r),)
    return grid, block_r, block_c, num_warps


def softmax(x):
    m, n = x.shape
    grid, block_r, block_c, num_warps = _softmax_launch_params(m, n)
    out = torch.empty_like(x)
    compiled = _softmax[grid](
        x,
        out,
        m,
        n,
        block_r,
        block_c,
        LOG2E,
        num_warps=num_warps,
    )
    capture(compiled, "softmax")
    return out


def prepare_softmax(x):
    """Pre-bind CUDA softmax input and compiled kernel after public validation."""
    m, n = x.shape
    guard = BoundTensorGuard((x,))
    grid, block_r, block_c, num_warps = _softmax_launch_params(m, n)
    dummy_out = torch.empty_like(x)
    launch = bind_compiled_kernel(
        _softmax,
        grid,
        (x, dummy_out, m, n, block_r, block_c, LOG2E),
        num_warps=num_warps,
        num_stages=2,
        label="softmax-prepared",
        out_index=1,
    )
    shape = x.shape
    device = x.device
    dtype = x.dtype

    def invoke():
        guard.check()
        return launch(torch.empty(shape, device=device, dtype=dtype))

    invoke.compiled = launch.compiled
    return invoke
