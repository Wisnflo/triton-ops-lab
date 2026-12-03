"""Chunked Fused Linear + CrossEntropy (Liger-Kernel parity) avoiding [B*N, V] logits VRAM explosion.

Computes exact CrossEntropy loss and gradients (dX, dWeight, dBias) by processing
hidden states in token chunks of size ``chunk_size`` and running a single-CTA
online tiled LogSumExp + in-place dLogits Triton kernel over the vocabulary
dimension ``V``. Peak logits memory is reduced from O(M * V) to O(chunk_size * V).
"""

import torch
import triton
import triton.language as tl

from .capture import capture

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


@triton.jit
def _online_ce_chunk_kernel(
    Logits,
    Targets,
    Losses,
    C,
    V,
    stride_lc,
    stride_lv,
    IGNORE_INDEX,
    GRAD_SCALE,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Online tiled LogSumExp CrossEntropy over [C, V] chunk with optional in-place dLogits.

    Pass 1 streams over ``V`` in ``BLOCK_V`` tiles to compute exact FP32 online
    LogSumExp and per-row NLL loss. If ``COMPUTE_GRAD`` is True, Pass 2 writes
    ``(softmax(z) - 1_{j==target}) * GRAD_SCALE`` in-place back into ``Logits``
    so no separate ``dLogits`` buffer is ever allocated.
    """
    tl.static_assert(BLOCK_V >= 64)
    tl.assume(C > 0)
    tl.assume(V > 0)
    tl.assume(stride_lv == 1)

    row = tl.program_id(0)
    target = tl.load(Targets + row)
    row_base = tl.cast(row, tl.int64) * stride_lc
    log2e = tl.cast(1.4426950408889634, tl.float32)
    ln2 = tl.cast(0.6931471805599453, tl.float32)
    grad_scale = tl.cast(GRAD_SCALE, tl.float32)
    v_tiles = tl.cdiv(V, BLOCK_V)

    if target == IGNORE_INDEX:
        tl.store(Losses + row, tl.cast(0.0, tl.float32))
        if COMPUTE_GRAD:
            zeros = tl.zeros((BLOCK_V,), dtype=tl.float32)
            for t in range(0, v_tiles):
                cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                tl.store(Logits + row_base + cols, zeros, mask=mask)
    else:
        m = tl.cast(-float("inf"), tl.float32)
        d = tl.cast(0.0, tl.float32)
        target_logit = tl.cast(0.0, tl.float32)

        for t in range(0, v_tiles):
            cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
            mask = cols < V
            z = tl.load(Logits + row_base + cols, mask=mask, other=-float("inf")).to(tl.float32)
            z_masked = tl.where(mask, z, -float("inf"))
            tile_max = tl.max(z_masked, axis=0)
            new_m = tl.maximum(m, tile_max)
            ref_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            alpha = tl.math.exp2((m - ref_m) * log2e)
            p = tl.where(mask, tl.math.exp2((z_masked - ref_m) * log2e), 0.0)
            d = d * alpha + tl.sum(p, axis=0)
            m = new_m
            is_tgt = mask & (cols == target)
            target_logit += tl.sum(tl.where(is_tgt, z, 0.0), axis=0)

        one = tl.cast(1.0, tl.float32)
        lse = m + tl.math.log2(tl.where(d > 0.0, d, one)) * ln2
        loss_val = lse - target_logit
        tl.store(Losses + row, loss_val)

        if COMPUTE_GRAD:
            for t in range(0, v_tiles):
                cols = t * BLOCK_V + tl.arange(0, BLOCK_V)
                mask = cols < V
                z = tl.load(Logits + row_base + cols, mask=mask, other=0.0).to(tl.float32)
                prob = tl.math.exp2((z - lse) * log2e)
                is_tgt = cols == target
                dz = (prob - tl.where(is_tgt, one, 0.0)) * grad_scale
                tl.store(Logits + row_base + cols, dz, mask=mask)


def fused_linear_cross_entropy_fwd_bwd(
    x,
    weight,
    targets,
    *,
    bias=None,
    ignore_index=-100,
    chunk_size=256,
    compute_grad=True,
):
    """Chunked Fused Linear + CrossEntropy forward (and optional backward gradients).

    Args:
        x: ``[M, H]`` FP16/BF16/FP32 hidden states.
        weight: ``[V, H]`` LM head weight matrix.
        targets: ``[M]`` int64/int32 target token IDs.
        bias: Optional ``[V]`` LM head bias.
        ignore_index: Target index excluded from loss and gradient.
        chunk_size: Number of tokens materialized per chunk (bounds logits VRAM to ``[chunk_size, V]``).
        compute_grad: When True, also computes ``(grad_x, grad_weight, grad_bias)`` in the same chunk pass.

    Returns:
        ``(loss_scalar_fp32, grad_x, grad_weight, grad_bias)``
    """
    m, h = x.shape
    v = weight.shape[0]
    x_2d = x.contiguous()
    w_2d = weight.contiguous()
    tgt = targets.contiguous().view(-1)
    valid_count = int((tgt != ignore_index).sum().item())
    grad_scale = (1.0 / valid_count) if valid_count > 0 else 0.0

    chunk = max(1, min(int(chunk_size), m))
    block_v = 1024 if v >= 1024 else max(64, triton.next_power_of_2(v))
    warps = 8 if block_v >= 1024 else 4

    total_loss = torch.zeros((), device=x.device, dtype=torch.float32)
    grad_x = torch.empty_like(x_2d) if compute_grad else None
    grad_w_acc = torch.zeros((v, h), device=w_2d.device, dtype=torch.float32) if compute_grad else None
    grad_b_acc = (
        torch.zeros((v,), device=bias.device, dtype=torch.float32)
        if (compute_grad and bias is not None)
        else None
    )

    for start in range(0, m, chunk):
        end = min(m, start + chunk)
        c = end - start
        x_chunk = x_2d[start:end]
        tgt_chunk = tgt[start:end]

        logits_chunk = torch.mm(x_chunk, w_2d.t())
        if bias is not None:
            logits_chunk = logits_chunk + bias
        logits_chunk = logits_chunk.contiguous()

        losses_chunk = torch.empty((c,), device=x.device, dtype=torch.float32)
        compiled = _online_ce_chunk_kernel[(c,)](
            logits_chunk,
            tgt_chunk,
            losses_chunk,
            c,
            v,
            logits_chunk.stride(0),
            logits_chunk.stride(1),
            int(ignore_index),
            float(grad_scale),
            compute_grad,
            block_v,
            num_warps=warps,
            num_stages=2,
        )
        if start == 0:
            capture(compiled, "fused-linear-ce-chunk")
        total_loss = total_loss + losses_chunk.sum()

        if compute_grad:
            # logits_chunk now holds d_logits in-place!
            grad_x[start:end] = torch.mm(logits_chunk, w_2d)
            grad_w_acc = grad_w_acc + torch.mm(logits_chunk.t(), x_chunk).float()
            if grad_b_acc is not None:
                grad_b_acc = grad_b_acc + logits_chunk.float().sum(dim=0)

    loss = total_loss / float(valid_count) if valid_count > 0 else total_loss
    grad_w = grad_w_acc.to(weight.dtype) if grad_w_acc is not None else None
    grad_b = grad_b_acc.to(bias.dtype) if grad_b_acc is not None else None
    return loss, grad_x, grad_w, grad_b
