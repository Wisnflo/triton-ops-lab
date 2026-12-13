"""Readable forward algorithms; float64 inputs remain float64 for oracle checks."""

import math

import torch
import torch.nn.functional as F


def accumulator(x):
    return x if x.dtype == torch.float64 else x.float()


def vector_add(x, y):
    return (accumulator(x) + accumulator(y)).to(x.dtype)


def softmax(x):
    z = accumulator(x)
    z = torch.exp(z - z.amax(dim=-1, keepdim=True))
    return (z / z.sum(dim=-1, keepdim=True)).to(x.dtype)


def layernorm(x, weight=None, bias=None, eps=1e-5):
    z = accumulator(x)
    mean = z.mean(dim=-1, keepdim=True)
    var = (z - mean).square().mean(dim=-1, keepdim=True)
    y = (z - mean) * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * accumulator(weight)
    if bias is not None:
        y = y + accumulator(bias)
    return y.to(x.dtype)


def residual_layernorm(x, residual, weight=None, bias=None, eps=1e-5):
    h = (accumulator(x) + accumulator(residual)).to(x.dtype)
    return layernorm(h, weight=weight, bias=bias, eps=eps), h


def matmul(a, b, bias=None, activation=None, block=32, residual=None):
    aa, bb = accumulator(a), accumulator(b)
    m, k = a.shape
    n = b.shape[1]
    out = torch.zeros((m, n), device=a.device, dtype=aa.dtype)
    for i in range(0, m, block):
        for j in range(0, n, block):
            for p in range(0, k, block):
                out[i : i + block, j : j + block] += (
                    aa[i : i + block, p : p + block] @ bb[p : p + block, j : j + block]
                )
    if bias is not None:
        out += accumulator(bias)
    if activation == "gelu":
        out = F.gelu(out, approximate="tanh")
    if residual is not None:
        out += accumulator(residual)
    return out.to(a.dtype)


def attention_explicit(q, k, v, causal=False):
    qq, kk, vv = map(accumulator, (q, k, v))
    scores = (qq @ kk.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if causal:
        n = q.shape[-2]
        mask = torch.ones((n, n), device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, -torch.inf)
    return (torch.softmax(scores, dim=-1) @ vv).to(q.dtype)


def attention(q, k, v, causal=False, block=32):
    """Online softmax: carry max, denominator and *unnormalized* numerator."""
    qq, kk, vv = map(accumulator, (q, k, v))
    n, d = q.shape[-2:]
    out = torch.empty_like(qq)
    for i in range(0, n, block):
        qi = qq[..., i : i + block, :]
        shape = qi.shape[:-1] + (1,)
        m = torch.full(shape, -torch.inf, device=q.device, dtype=qq.dtype)
        denom = torch.zeros(shape, device=q.device, dtype=qq.dtype)
        numerator = torch.zeros_like(qi)
        # Causal future tiles are skipped so no tile has entirely masked valid rows.
        stop = min(n, i + block) if causal else n
        for j in range(0, stop, block):
            scores = qi @ kk[..., j : j + block, :].transpose(-1, -2) / math.sqrt(d)
            if causal:
                rows = torch.arange(i, min(i + block, n), device=q.device)[:, None]
                cols = torch.arange(j, min(j + block, n), device=q.device)[None, :]
                scores = scores.masked_fill(cols > rows, -torch.inf)
            new_m = torch.maximum(m, scores.amax(-1, keepdim=True))
            correction = torch.exp(m - new_m)
            p = torch.exp(scores - new_m)
            numerator = numerator * correction + p @ vv[..., j : j + block, :]
            denom = denom * correction + p.sum(-1, keepdim=True)
            m = new_m
        out[..., i : i + block, :] = numerator / denom
    return out.to(q.dtype)


def conv2d(x, weight, stride=1, padding=0, activation=None):
    """Direct cross-correlation, without im2col; small CPU reference only."""
    xx, ww = accumulator(x), accumulator(weight)
    b, _, h, w = x.shape
    oc, _, kh, kw = weight.shape
    oh, ow = (h + 2 * padding - kh) // stride + 1, (w + 2 * padding - kw) // stride + 1
    padded = F.pad(xx, (padding, padding, padding, padding))
    out = torch.empty((b, oc, oh, ow), dtype=xx.dtype, device=x.device)
    for i in range(oh):
        for j in range(ow):
            patch = padded[:, :, i * stride : i * stride + kh, j * stride : j * stride + kw]
            out[:, :, i, j] = torch.einsum("bchw,ochw->bo", patch, ww)
    if activation == "relu":
        out = F.relu(out)
    return out.to(x.dtype)


def matmul_backward(grad_out, a, b, bias=None, activation=None):
    """FP32/FP64 oracle backward for Y = act(A @ B + bias) matching forward semantics."""
    dy, aa, bb = accumulator(grad_out), accumulator(a), accumulator(b)
    if activation == "gelu":
        z = aa @ bb
        if bias is not None:
            z = z + accumulator(bias)
        c0 = 0.7978845608028654
        c1 = 0.035677408136300125
        z2 = z * z
        t = torch.tanh(z * (c0 + c1 * z2))
        gelu_grad = 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * (c0 + 3.0 * c1 * z2)
        dz = dy * gelu_grad
    else:
        dz = dy
    grad_a = (dz @ bb.transpose(0, 1)).to(a.dtype)
    grad_b = (aa.transpose(0, 1) @ dz).to(b.dtype)
    grad_bias = dz.sum(dim=0).to(bias.dtype) if bias is not None else None
    return grad_a, grad_b, grad_bias


def attention_backward(grad_out, q, k, v, causal=False):
    """FP32/FP64 oracle backward for scaled dot-product attention."""
    do, qq, kk, vv = map(accumulator, (grad_out, q, k, v))
    d = q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    scores = (qq @ kk.transpose(-1, -2)) * scale
    if causal:
        n = q.shape[-2]
        mask = torch.ones((n, n), device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, -torch.inf)
    p = torch.softmax(scores, dim=-1)
    dv = p.transpose(-1, -2) @ do
    dp = do @ vv.transpose(-1, -2)
    delta = (p * dp).sum(dim=-1, keepdim=True)
    ds = p * (dp - delta) * scale
    dq = ds @ kk
    dk = ds.transpose(-1, -2) @ qq
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


def gqa_attention(q, k, v, causal=False, *, window_size=None):
    """FP32/FP64 reference for Grouped-Query Attention (H_q % H_kv == 0, N_q <= N_kv, optional window)."""
    qq, kk, vv = map(accumulator, (q, k, v))
    b, h_q, n_q, d = qq.shape
    h_kv, n_kv = kk.shape[1], kk.shape[2]
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    group = h_q // h_kv
    k_rep = kk.repeat_interleave(group, dim=1)
    v_rep = vv.repeat_interleave(group, dim=1)
    scores = (qq @ k_rep.transpose(-1, -2)) / math.sqrt(d)
    offset = n_kv - n_q
    if causal or (window_size is not None and window_size > 0):
        rows = torch.arange(n_q, device=q.device)[:, None] + offset
        cols = torch.arange(n_kv, device=q.device)[None, :]
        if causal:
            scores = scores.masked_fill(cols > rows, -torch.inf)
        if window_size is not None and window_size > 0:
            scores = scores.masked_fill(cols <= (rows - int(window_size)), -torch.inf)
    return (torch.softmax(scores, dim=-1) @ v_rep).to(q.dtype)


def mla_attention(q_nope, q_rope, kv_latent, k_rope, causal=False, scale=None):
    """FP32/FP64 reference for DeepSeek absorbed MLA (compressed KV + decoupled RoPE)."""
    qn, qr, kv, kr = map(accumulator, (q_nope, q_rope, kv_latent, k_rope))
    b, h, n_q, d_c = qn.shape
    d_r = qr.shape[-1]
    n_kv = kv.shape[1]
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale is None else float(scale)
    scores = (
        qn @ kv.unsqueeze(1).transpose(-1, -2) + qr @ kr.unsqueeze(1).transpose(-1, -2)
    ) * sm_scale
    if causal:
        offset = n_kv - n_q
        rows = torch.arange(n_q, device=q_nope.device)[:, None] + offset
        cols = torch.arange(n_kv, device=q_nope.device)[None, :]
        scores = scores.masked_fill(cols > rows, -torch.inf)
    p = torch.softmax(scores, dim=-1)
    return (p @ kv.unsqueeze(1)).to(q_nope.dtype)


def gqa_paged_decode(
    q,
    k_cache,
    v_cache,
    block_table,
    seq_lens,
    *,
    k_scale=None,
    v_scale=None,
    scale=None,
    window_size=None,
):
    """FP32/FP64 reference for Paged GQA Decode (supports FP16/BF16, FP8 KV cache & sliding window)."""
    squeeze_q = q.ndim == 4
    q_3d = q.squeeze(2) if squeeze_q else q
    b, h_q, d = q_3d.shape
    _, block_size, h_kv, _ = k_cache.shape
    group = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)

    qf = accumulator(q_3d)
    kf = k_cache.to(qf.dtype)
    vf = v_cache.to(qf.dtype)
    if k_scale is not None:
        ks = (
            torch.tensor(float(k_scale), device=q.device, dtype=qf.dtype)
            if isinstance(k_scale, (int, float))
            else k_scale.to(device=q.device, dtype=qf.dtype).reshape(-1)
        )
        kf = kf * (ks.view(1, 1, -1, 1) if ks.numel() == h_kv else ks.reshape(1))
    if v_scale is not None:
        vs = (
            torch.tensor(float(v_scale), device=q.device, dtype=qf.dtype)
            if isinstance(v_scale, (int, float))
            else v_scale.to(device=q.device, dtype=qf.dtype).reshape(-1)
        )
        vf = vf * (vs.view(1, 1, -1, 1) if vs.numel() == h_kv else vs.reshape(1))

    outs = []
    for bi in range(b):
        sl = int(seq_lens[bi].item())
        nb = (sl + block_size - 1) // block_size
        phys = block_table[bi, :nb].long()
        k_seq = kf[phys].reshape(nb * block_size, h_kv, d)[:sl].transpose(0, 1)
        v_seq = vf[phys].reshape(nb * block_size, h_kv, d)[:sl].transpose(0, 1)
        if window_size is not None and int(window_size) > 0 and sl > int(window_size):
            k_seq = k_seq[:, -int(window_size) :]
            v_seq = v_seq[:, -int(window_size) :]
        k_rep = k_seq.repeat_interleave(group, dim=0)
        v_rep = v_seq.repeat_interleave(group, dim=0)
        scores = torch.einsum("hd,hsd->hs", qf[bi], k_rep) * sm_scale
        p = torch.softmax(scores, dim=-1)
        outs.append(torch.einsum("hs,hsd->hd", p, v_rep))
    out_3d = torch.stack(outs, dim=0).to(q.dtype)
    return out_3d.unsqueeze(2) if squeeze_q else out_3d


def mla_paged_decode(
    q_nope,
    q_rope,
    kv_latent_cache,
    k_rope_cache,
    block_table,
    seq_lens,
    *,
    kv_scale=None,
    k_rope_scale=None,
    scale=None,
):
    """FP32/FP64 reference for Paged DeepSeek-MLA Decode (supports FP16/BF16 and FP8 cache)."""
    squeeze_q = q_nope.ndim == 4
    qn_3d = q_nope.squeeze(2) if squeeze_q else q_nope
    qr_3d = q_rope.squeeze(2) if q_rope.ndim == 4 else q_rope
    b, _, d_c = qn_3d.shape
    d_r = qr_3d.shape[-1]
    _, block_size, _ = kv_latent_cache.shape
    sm_scale = (1.0 / math.sqrt(d_c + d_r)) if scale is None else float(scale)

    qnf = accumulator(qn_3d)
    qrf = accumulator(qr_3d)
    kvf = kv_latent_cache.to(qnf.dtype)
    krf = k_rope_cache.to(qnf.dtype)
    if kv_scale is not None:
        kvs = (
            float(kv_scale)
            if isinstance(kv_scale, (int, float))
            else float(kv_scale.reshape(-1)[0].item())
        )
        kvf = kvf * kvs
    if k_rope_scale is not None:
        krs = (
            float(k_rope_scale)
            if isinstance(k_rope_scale, (int, float))
            else float(k_rope_scale.reshape(-1)[0].item())
        )
        krf = krf * krs

    outs = []
    for bi in range(b):
        sl = int(seq_lens[bi].item())
        nb = (sl + block_size - 1) // block_size
        phys = block_table[bi, :nb].long()
        c_seq = kvf[phys].reshape(nb * block_size, d_c)[:sl]
        kr_seq = krf[phys].reshape(nb * block_size, d_r)[:sl]
        scores = (qnf[bi] @ c_seq.t() + qrf[bi] @ kr_seq.t()) * sm_scale
        p = torch.softmax(scores, dim=-1)
        outs.append(p @ c_seq)
    out_3d = torch.stack(outs, dim=0).to(q_nope.dtype)
    return out_3d.unsqueeze(2) if squeeze_q else out_3d


def gqa_ragged_prefill(q, k, v, cu_seqlens_q, cu_seqlens_k=None, *, causal=True, window_size=None):
    """FP32/FP64 reference for variable-length ragged GQA prefill over [total_tokens, H, D]."""
    cu_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    b = cu_seqlens_q.numel() - 1
    out = torch.empty_like(q)
    for bi in range(b):
        qs, qe = int(cu_seqlens_q[bi].item()), int(cu_seqlens_q[bi + 1].item())
        ks, ke = int(cu_k[bi].item()), int(cu_k[bi + 1].item())
        if qe == qs:
            continue
        qi = q[qs:qe].transpose(0, 1).unsqueeze(0)
        ki = k[ks:ke].transpose(0, 1).unsqueeze(0)
        vi = v[ks:ke].transpose(0, 1).unsqueeze(0)
        oi = gqa_attention(qi, ki, vi, causal=causal, window_size=window_size)
        out[qs:qe] = oi.squeeze(0).transpose(0, 1)
    return out


def mla_ragged_prefill(
    q_nope, q_rope, kv_latent, k_rope, cu_seqlens_q, cu_seqlens_k=None, *, causal=True, scale=None
):
    """FP32/FP64 reference for variable-length ragged DeepSeek-MLA prefill."""
    cu_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
    b = cu_seqlens_q.numel() - 1
    out = torch.empty_like(q_nope)
    for bi in range(b):
        qs, qe = int(cu_seqlens_q[bi].item()), int(cu_seqlens_q[bi + 1].item())
        ks, ke = int(cu_k[bi].item()), int(cu_k[bi + 1].item())
        if qe == qs:
            continue
        qni = q_nope[qs:qe].transpose(0, 1).unsqueeze(0)
        qri = q_rope[qs:qe].transpose(0, 1).unsqueeze(0)
        kvi = kv_latent[ks:ke].unsqueeze(0)
        kri = k_rope[ks:ke].unsqueeze(0)
        oi = mla_attention(qni, qri, kvi, kri, causal=causal, scale=scale)
        out[qs:qe] = oi.squeeze(0).transpose(0, 1)
    return out


def matmul_fp8(
    a_fp8, b_fp8, scale_a, scale_b, *, bias=None, activation=None, residual=None, out_dtype=torch.float16
):
    """FP32 reference for scaled FP8 GEMM with per-tensor or per-row/col scales."""
    af = a_fp8.float()
    bf = b_fp8.float()
    sa = (
        torch.tensor(float(scale_a), device=a_fp8.device, dtype=torch.float32)
        if isinstance(scale_a, (int, float))
        else scale_a.float().reshape(-1)
    )
    sb = (
        torch.tensor(float(scale_b), device=b_fp8.device, dtype=torch.float32)
        if isinstance(scale_b, (int, float))
        else scale_b.float().reshape(-1)
    )
    out = af @ bf
    out = out * (sa[:, None] if sa.numel() == a_fp8.shape[0] and a_fp8.shape[0] > 1 else sa.reshape(1))
    out = out * (sb[None, :] if sb.numel() == b_fp8.shape[1] and b_fp8.shape[1] > 1 else sb.reshape(1))
    if bias is not None:
        out = out + bias.float()
    if activation == "gelu":
        out = F.gelu(out, approximate="tanh")
    if residual is not None:
        out = out + residual.float()
    return out.to(out_dtype)


def quantize_fp8(x, *, per_row=False):
    """Pure-PyTorch FP8 (float8_e4m3fn) quantization with per-tensor or per-row FP32 scale."""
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


def quantize_fp8_blockwise(a, b, *, block_size=128):
    """Pure-PyTorch DeepSeek-V3 blockwise FP8 quantization (1x128 A-scale x 128x128 B-scale)."""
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
        af = F.pad(af, (0, k_pad - k))
    af_blk = af.view(m, k_blocks, block_size)
    sa = (af_blk.abs().amax(dim=-1).clamp_min(1e-6) / fp8_max).to(torch.float32).contiguous()
    qa = (af_blk / sa[:, :, None]).clamp(-fp8_max, fp8_max).view(m, k_pad)[:, :k].to(torch.float8_e4m3fn)

    bf = b.float()
    if k_pad != k or n_pad != n:
        bf = F.pad(bf, (0, n_pad - n, 0, k_pad - k))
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
    qb_col = qb_row.t().contiguous().t()
    return qa.contiguous(), sa, qb_col, sb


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
    block_size=128,
):
    """FP32 reference for DeepSeek-V3 blockwise scaled FP8 GEMM (1x128 A-scale x 128x128 B-scale)."""
    m, k = a_fp8.shape
    _, n = b_fp8.shape
    k_blocks = (k + block_size - 1) // block_size
    n_blocks = (n + block_size - 1) // block_size
    k_pad = k_blocks * block_size
    n_pad = n_blocks * block_size

    af = a_fp8.float()
    if k_pad != k:
        af = F.pad(af, (0, k_pad - k))
    af = (af.view(m, k_blocks, block_size) * scale_a.float()[:, :, None]).view(m, k_pad)[:, :k]

    bf = b_fp8.float()
    if k_pad != k or n_pad != n:
        bf = F.pad(bf, (0, n_pad - n, 0, k_pad - k))
    bf = (
        bf.view(k_blocks, block_size, n_blocks, block_size) * scale_b.float()[:, None, :, None]
    ).view(k_pad, n_pad)[:k, :n]

    out = af @ bf
    if bias is not None:
        out = out + bias.float()
    if activation == "gelu":
        out = F.gelu(out, approximate="tanh")
    if residual is not None:
        out = out + residual.float()
    return out.to(out_dtype)


def rmsnorm(x, weight=None, eps=1e-6):
    """FP32/FP64 oracle RMSNorm."""
    z = accumulator(x)
    rstd = torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)
    y = z * rstd
    if weight is not None:
        y = y * accumulator(weight)
    return y.to(x.dtype)


def rmsnorm_backward(grad_out, x, weight=None, eps=1e-6):
    """FP32/FP64 oracle RMSNorm backward."""
    z = accumulator(x)
    dy = accumulator(grad_out)
    rstd = torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)
    x_hat = z * rstd
    w = accumulator(weight) if weight is not None else torch.ones_like(z[..., :1])
    m = dy * w
    c = (m * x_hat).mean(dim=-1, keepdim=True)
    dx = ((m - x_hat * c) * rstd).to(x.dtype)
    dw = (dy * x_hat).reshape(-1, x.shape[-1]).sum(dim=0).to(weight.dtype) if weight is not None else None
    return dx, dw


def swiglu(gate, up):
    """FP32/FP64 oracle SwiGLU: silu(gate) * up."""
    g, u = accumulator(gate), accumulator(up)
    return (F.silu(g) * u).to(gate.dtype)


def swiglu_backward(grad_out, gate, up):
    """FP32/FP64 oracle SwiGLU backward."""
    dy, g, u = accumulator(grad_out), accumulator(gate), accumulator(up)
    sig = torch.sigmoid(g)
    du = (dy * g * sig).to(up.dtype)
    dg = (dy * u * sig * (1.0 + g * (1.0 - sig))).to(gate.dtype)
    return dg, du


def rope(x, cos, sin):
    """FP32/FP64 oracle half-split RoPE for [B, H, N, D]."""
    xf = accumulator(x)
    half = xf.shape[-1] // 2
    n = xf.shape[-2]
    c = accumulator(cos[:n, :half]).view(1, 1, n, half)
    s = accumulator(sin[:n, :half]).view(1, 1, n, half)
    x1, x2 = xf[..., :half], xf[..., half:]
    y1 = x1 * c - x2 * s
    y2 = x2 * c + x1 * s
    return torch.cat([y1, y2], dim=-1).to(x.dtype)


def rope_backward(grad_out, cos, sin):
    """FP32/FP64 oracle inverse half-split RoPE."""
    dy = accumulator(grad_out)
    half = dy.shape[-1] // 2
    n = dy.shape[-2]
    c = accumulator(cos[:n, :half]).view(1, 1, n, half)
    s = accumulator(sin[:n, :half]).view(1, 1, n, half)
    dy1, dy2 = dy[..., :half], dy[..., half:]
    dx1 = dy1 * c + dy2 * s
    dx2 = dy2 * c - dy1 * s
    return torch.cat([dx1, dx2], dim=-1).to(grad_out.dtype)


def fused_linear_cross_entropy(x, weight, targets, *, bias=None, ignore_index=-100):
    """FP32/FP64 oracle Fused Linear + CrossEntropy loss."""
    xf = accumulator(x)
    wf = accumulator(weight)
    bf = accumulator(bias) if bias is not None else None
    logits = F.linear(xf, wf, bf)
    return F.cross_entropy(logits, targets.long(), ignore_index=ignore_index)


def fused_linear_cross_entropy_backward(x, weight, targets, *, bias=None, ignore_index=-100):
    """FP32/FP64 oracle Fused Linear + CrossEntropy loss and (dX, dWeight, dBias)."""
    xf = accumulator(x).detach().requires_grad_(True)
    wf = accumulator(weight).detach().requires_grad_(True)
    bf = accumulator(bias).detach().requires_grad_(True) if bias is not None else None
    logits = F.linear(xf, wf, bf)
    loss = F.cross_entropy(logits, targets.long(), ignore_index=ignore_index)
    params = (xf, wf, bf) if bf is not None else (xf, wf)
    grads = torch.autograd.grad(loss, params)
    dx = grads[0].to(x.dtype)
    dw = grads[1].to(weight.dtype)
    db = grads[2].to(bias.dtype) if bf is not None else None
    return loss.detach().to(torch.float32), dx, dw, db


def residual_rmsnorm(x, residual, weight=None, eps=1e-6):
    """FP32/FP64 oracle for fused Residual + RMSNorm returning (y_normed, h_residual)."""
    h = accumulator(x) + accumulator(residual)
    rstd = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps)
    y = h * rstd
    if weight is not None:
        y = y * accumulator(weight)
    return y.to(x.dtype), h.to(x.dtype)


def swiglu_packed(gate_up):
    """FP32/FP64 oracle for packed SwiGLU over [..., 2*D]."""
    d = gate_up.shape[-1] // 2
    return swiglu(gate_up[..., :d], gate_up[..., d:])


def gemv(a, b, bias=None, *, activation=None, residual=None, scale_b=None):
    """FP32/FP64 oracle for Decode GEMV / Small-M GEMM (supports FP16/BF16 & W8A16 FP8 weights)."""
    af = accumulator(a)
    bf = b.to(af.dtype)
    if scale_b is not None:
        sb = (
            torch.tensor(float(scale_b), device=a.device, dtype=af.dtype)
            if isinstance(scale_b, (int, float))
            else scale_b.to(device=a.device, dtype=af.dtype).reshape(-1)
        )
        bf = bf * (sb[None, :] if sb.numel() == b.shape[1] and b.shape[1] > 1 else sb.reshape(1))
    out = af @ bf
    if bias is not None:
        out = out + accumulator(bias)
    if activation == "gelu":
        out = F.gelu(out, approximate="tanh")
    if residual is not None:
        out = out + accumulator(residual)
    return out.to(a.dtype)


def gemv_swiglu(a, w_gate_up, *, scale_gu=None):
    """FP32/FP64 oracle for Fused Gate+Up+SwiGLU GEMV over packed W_gate_up [K, 2*N]."""
    gu = gemv(a, w_gate_up, scale_b=scale_gu)
    return swiglu_packed(gu)


def quantize_kv_fp8(k, v, *, per_head=True, layout="paged"):
    """Quantize K/V tensors to float8_e4m3fn with FP32 per-head or per-tensor scale.

    Works on both CPU and CUDA. Supports:
    - ``layout="paged"`` (default): 4D ``[num_blocks, block_size, H_kv, D]``
    - ``layout="bhnd"``: 4D ``[B, H_kv, N, D]``
    - ``layout="thd"``: 3D ``[T, H_kv, D]``
    For ``per_head=True``, returns scale of shape ``[H_kv]``; for ``per_head=False``, ``[1]``.
    """
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PyTorch float8_e4m3fn dtype is unavailable in this installation")
    if layout not in {"paged", "bhnd", "thd"}:
        raise ValueError(f"Unsupported layout {layout!r}; expected 'paged', 'bhnd', or 'thd'")
    expected_ndim = 3 if layout == "thd" else 4
    if k.ndim != expected_ndim or v.ndim != expected_ndim:
        raise ValueError(
            f"layout={layout!r} requires {expected_ndim}D K/V tensors, got {k.ndim}D and {v.ndim}D"
        )
    fp8_max = 448.0

    def _quant(t):
        tf = t.float()
        if per_head:
            if layout == "bhnd":
                reduce_dims = (0, 2, 3)
                view_shape = (1, -1, 1, 1)
            elif layout == "paged":
                reduce_dims = (0, 1, 3)
                view_shape = (1, 1, -1, 1)
            else:
                reduce_dims = (0, 2)
                view_shape = (1, -1, 1)
            amax = tf.abs().amax(dim=reduce_dims).clamp_min(1e-6)
            scale = (amax / fp8_max).to(torch.float32)
            q_t = (tf / scale.view(view_shape)).clamp(-fp8_max, fp8_max)
        else:
            amax = tf.abs().amax().clamp_min(1e-6)
            scale = (amax / fp8_max).reshape(1).to(torch.float32)
            q_t = (tf / scale).clamp(-fp8_max, fp8_max)
        return q_t.to(torch.float8_e4m3fn), scale

    k_fp8, k_scale = _quant(k)
    v_fp8, v_scale = _quant(v)
    return k_fp8, v_fp8, k_scale, v_scale


def reshape_and_cache_paged(k, v, k_cache, v_cache, slot_mapping, *, k_scale=None, v_scale=None):
    """Reference writer scattering [T, H_kv, D] K/V tokens into paged KV caches."""
    t, h_kv, _ = k.shape
    block_size = k_cache.shape[1]
    quant_fp8 = hasattr(torch, "float8_e4m3fn") and k_cache.dtype == torch.float8_e4m3fn
    for i in range(t):
        slot = int(slot_mapping[i].item())
        if slot < 0:
            continue
        blk = slot // block_size
        off = slot % block_size
        if quant_fp8:
            ks = (
                torch.tensor(float(k_scale or 1.0), device=k.device, dtype=torch.float32)
                if k_scale is None or isinstance(k_scale, (int, float))
                else k_scale.float().reshape(-1)
            )
            vs = (
                torch.tensor(float(v_scale or 1.0), device=v.device, dtype=torch.float32)
                if v_scale is None or isinstance(v_scale, (int, float))
                else v_scale.float().reshape(-1)
            )
            k_q = (k[i].float() / (ks[:, None] if ks.numel() == h_kv else ks)).clamp(-448.0, 448.0)
            v_q = (v[i].float() / (vs[:, None] if vs.numel() == h_kv else vs)).clamp(-448.0, 448.0)
            k_cache[blk, off].copy_(k_q.to(torch.float8_e4m3fn))
            v_cache[blk, off].copy_(v_q.to(torch.float8_e4m3fn))
        else:
            k_cache[blk, off].copy_(k[i])
            v_cache[blk, off].copy_(v[i])


def rope_and_cache_update(q, k, v, k_cache, v_cache, cos, sin, pos, *, apply_rope=True):
    """Reference fused Q/K RoPE + static KV cache append."""
    n = q.shape[2]
    if apply_rope:
        c = cos[pos : pos + n]
        s = sin[pos : pos + n]
        q_out = rope(q, c, s)
        k_rot = rope(k, c, s)
    else:
        q_out = q.clone()
        k_rot = k
    k_cache[:, :, pos : pos + n, :].copy_(k_rot)
    v_cache[:, :, pos : pos + n, :].copy_(v)
    return q_out


def matmul_swiglu_prefill(a, w_gate, w_up):
    """FP32/FP64 oracle for fused Prefill Dual-GEMM + SwiGLU: silu(A @ W_gate) * (A @ W_up)."""
    af = accumulator(a)
    gate = af @ accumulator(w_gate)
    up = af @ accumulator(w_up)
    return (F.silu(gate) * up).to(a.dtype)


def moe_topk_gating(router_logits, top_k, *, use_sigmoid=False, renormalize=True):
    """FP32 oracle for MoE router Softmax/Sigmoid + Top-K + Renormalization."""
    xf = router_logits.float()
    probs = torch.sigmoid(xf) if use_sigmoid else torch.softmax(xf, dim=-1)
    vals, ids = torch.topk(probs, k=top_k, dim=-1, largest=True, sorted=True)
    if renormalize:
        vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return vals.to(torch.float32), ids.to(torch.int32)


def fused_moe_gemm(x, w_experts, topk_ids, topk_weights=None, *, scale_w=None, apply_weights=False):
    """FP32/FP64 oracle for Grouped Token-Routed MoE GEMM: [M, K] x [E, K, N] -> [M, top_k, N]."""
    xf = accumulator(x)
    m = xf.shape[0]
    top_k = topk_ids.shape[-1]
    n = w_experts.shape[2]
    out = torch.empty((m, top_k, n), device=x.device, dtype=xf.dtype)
    wf = w_experts.to(xf.dtype)
    if scale_w is not None:
        sw = scale_w.to(device=x.device, dtype=xf.dtype)
        wf = wf * (sw[:, None, :] if sw.ndim == 2 and sw.shape[1] == n else sw.reshape(-1, 1, 1))
    ids_flat = topk_ids.long()
    for i in range(m):
        for k_i in range(top_k):
            e_id = int(ids_flat[i, k_i].item())
            y = xf[i] @ wf[e_id]
            if apply_weights and topk_weights is not None:
                y = y * topk_weights[i, k_i].to(xf.dtype)
            out[i, k_i] = y
    return out.to(x.dtype)


def fused_moe_ffn(
    x,
    w_gate_up,
    w_down,
    router_logits,
    top_k,
    *,
    use_sigmoid=False,
    renormalize=True,
    scale_gu=None,
    scale_down=None,
):
    """FP32/FP64 oracle for end-to-end MoE SwiGLU FFN layer."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    num_experts = w_gate_up.shape[0]
    topk_weights, topk_ids = moe_topk_gating(
        router_logits.reshape(-1, num_experts),
        top_k,
        use_sigmoid=use_sigmoid,
        renormalize=renormalize,
    )
    gu = fused_moe_gemm(x_2d, w_gate_up, topk_ids, scale_w=scale_gu, apply_weights=False)
    act = swiglu_packed(gu).reshape(-1, w_down.shape[1])
    flat_ids = topk_ids.reshape(-1, 1)
    flat_w = topk_weights.reshape(-1, 1)
    routed = fused_moe_gemm(
        act, w_down, flat_ids, flat_w, scale_w=scale_down, apply_weights=True
    ).reshape(x_2d.shape[0], top_k, orig_shape[-1])
    return accumulator(routed).sum(dim=1).to(x.dtype).reshape(orig_shape)


def pack_int4_weights(weight, *, group_size=128, symmetric=True):
    """Pure-PyTorch AWQ/GPTQ-style INT4/UINT4 group-wise weight packer (4x compression).

    Packs contiguous half-blocks ``pack_k = min(32, group_size // 2)`` into low/high nibbles
    of ``uint8 [K // 2, N]`` so both ``M=1`` GEMV and ``M>1`` Tensor Core GEMM achieve
    100% coalesced ``LDG.128`` loads on activations and weights.
    """
    if weight.ndim != 2:
        raise ValueError("pack_int4_weights expects a 2D [K, N] tensor")
    k, n = weight.shape
    if k % group_size != 0 or group_size % 32 != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size} (multiple of 32)")
    wf = weight.float().view(k // group_size, group_size, n)
    if symmetric:
        amax = wf.abs().amax(dim=1).clamp_min(1e-6)
        scales = (amax / 7.0).to(weight.dtype).contiguous()
        q = torch.round(wf / scales.float()[:, None, :]).clamp(-8, 7).to(torch.int32) + 8
        zeros = None
    else:
        w_min = wf.amin(dim=1)
        w_max = wf.amax(dim=1)
        scales = ((w_max - w_min).clamp_min(1e-6) / 15.0).to(weight.dtype).contiguous()
        zeros = w_min.to(weight.dtype).contiguous()
        q = (
            torch.round((wf - zeros.float()[:, None, :]) / scales.float()[:, None, :])
            .clamp(0, 15)
            .to(torch.int32)
        )
    pack_k = min(32, group_size // 2)
    q_blk = q.reshape(k // (2 * pack_k), 2, pack_k, n)
    qweight = (q_blk[:, 0, :, :] | (q_blk[:, 1, :, :] << 4)).reshape(k // 2, n).to(torch.uint8).contiguous()
    return qweight, scales, zeros


def dequantize_int4(qweight, scales, zeros=None, *, group_size=128):
    """Exact pure-PyTorch dequantizer for ``qweight [K // 2, N]`` -> ``[K, N]``."""
    k_half, n = qweight.shape
    k = k_half * 2
    pack_k = min(32, group_size // 2)
    q_lo = (qweight & 0x0F).to(torch.float32).reshape(k // (2 * pack_k), pack_k, n)
    q_hi = ((qweight >> 4) & 0x0F).to(torch.float32).reshape(k // (2 * pack_k), pack_k, n)
    q = torch.stack([q_lo, q_hi], dim=1).reshape(k // group_size, group_size, n)
    s = scales.float()[:, None, :]
    if zeros is None:
        w = (q - 8.0) * s
    else:
        w = q * s + zeros.float()[:, None, :]
    return w.reshape(k, n).to(scales.dtype)


def matmul_w4a16(a, qweight, scales, zeros=None, *, group_size=128, bias=None, residual=None):
    """FP32/FP64 oracle for W4A16 group-wise quantized GEMV/GEMM."""
    w = dequantize_int4(qweight, scales, zeros, group_size=group_size)
    out = accumulator(a) @ accumulator(w)
    if bias is not None:
        out = out + accumulator(bias)
    if residual is not None:
        out = out + accumulator(residual)
    return out.to(a.dtype)


def ssd_chunk_scan(x, dt, a, b_mat, c_mat, *, d_skip=None, chunk_size=64):
    """Exact FP32 sequential-recurrence oracle for Mamba-2 SSD Selective Scan."""
    _ = chunk_size
    bsz, seq_len, n_heads, head_dim = x.shape
    n_groups = b_mat.shape[2]
    d_state = b_mat.shape[3]
    repeat = n_heads // n_groups

    xf = x.float()
    dtf = dt.float()
    af = a.float()
    bf = b_mat.float().repeat_interleave(repeat, dim=2)  # [B, L, H, N]
    cf = c_mat.float().repeat_interleave(repeat, dim=2)  # [B, L, H, N]

    h = torch.zeros((bsz, n_heads, head_dim, d_state), device=x.device, dtype=torch.float32)
    ys = []
    for t in range(seq_len):
        decay = torch.exp(dtf[:, t, :] * af[None, :])[:, :, None, None]  # [B, H, 1, 1]
        inp = (xf[:, t, :, :] * dtf[:, t, :, None])[:, :, :, None] * bf[:, t, :, None, :]
        h = h * decay + inp
        y_t = (h * cf[:, t, :, None, :]).sum(dim=-1)
        if d_skip is not None:
            y_t = y_t + d_skip.float()[None, :, None] * xf[:, t, :, :]
        ys.append(y_t)
    return torch.stack(ys, dim=1).to(x.dtype)


def fused_argmax_logits(logits):
    """Exact FP32 reference argmax over [B, V] logits (NaN-sanitized)."""
    xf = logits.float()
    xf = torch.where(torch.isnan(xf), torch.full_like(xf, float("-inf")), xf)
    return torch.argmax(xf, dim=-1).to(torch.int64)


def top_k_top_p_probs(logits, *, top_k=50, top_p=0.95, temperature=1.0):
    """Exact FP32 reference Top-K + Temperature + Top-P nucleus probabilities & indices."""
    if temperature < 0.0:
        raise ValueError("temperature must be non-negative")
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1]")
    xf = logits.float()
    xf = torch.where(torch.isnan(xf), torch.full_like(xf, float("-inf")), xf)
    v = xf.shape[-1]
    if top_k is None or int(top_k) <= 0 or int(top_k) >= v:
        top_vals, top_ids = torch.sort(xf, dim=-1, descending=True, stable=True)
    else:
        top_vals, top_ids = torch.topk(xf, k=int(top_k), dim=-1, largest=True, sorted=True)

    if temperature == 0.0:
        probs = torch.zeros_like(top_vals)
        probs[..., 0] = 1.0
        in_nucleus = torch.zeros_like(top_vals, dtype=torch.bool)
        in_nucleus[..., 0] = True
        return probs, top_ids, in_nucleus

    scaled = top_vals / float(temperature)
    m_val = scaled.max(dim=-1, keepdim=True).values
    is_pos_inf = torch.isposinf(m_val)
    is_finite = torch.isfinite(m_val)
    safe_m = torch.where(is_finite, m_val, torch.zeros_like(m_val))
    exps_finite = torch.exp(scaled - safe_m)
    exps_pos_inf = torch.isposinf(scaled).to(torch.float32)
    exps_all_neg = torch.ones_like(scaled)
    exps = torch.where(is_finite, exps_finite, torch.where(is_pos_inf, exps_pos_inf, exps_all_neg))
    probs = exps / exps.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    cdf_prev = torch.cumsum(probs, dim=-1) - probs
    in_nucleus = cdf_prev < float(top_p)
    in_nucleus[..., 0] = True
    nuc_probs = torch.where(in_nucleus, probs, torch.zeros_like(probs))
    nuc_probs = nuc_probs / nuc_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return nuc_probs, top_ids, in_nucleus


def fused_top_k_top_p_sample(logits, *, top_k=50, top_p=0.95, temperature=1.0, seed=42):
    """Pure-PyTorch reference Top-K + Top-P sampling using CPU/CUDA Generator seeded by ``seed``."""
    if temperature < 0.0:
        raise ValueError("temperature must be non-negative")
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be in (0, 1]")
    if temperature == 0.0 or logits.shape[-1] == 1 or (top_k is not None and int(top_k) == 1):
        return fused_argmax_logits(logits)
    nuc_probs, top_ids, _ = top_k_top_p_probs(
        logits, top_k=top_k, top_p=top_p, temperature=temperature
    )
    gen = torch.Generator(device=logits.device)
    gen.manual_seed(int(seed))
    choice = torch.multinomial(nuc_probs, num_samples=1, generator=gen)
    return top_ids.gather(-1, choice).squeeze(-1).to(torch.int64)


def qk_norm_rope_and_cache(
    q,
    k,
    v,
    q_norm_weight,
    k_norm_weight,
    k_cache,
    v_cache,
    cos,
    sin,
    pos,
    *,
    eps=1e-6,
    weight_offset=0.0,
):
    """Exact FP32 reference for Qwen3 / Gemma-3 QK-RMSNorm + RoPE + KV Cache append."""
    if float(weight_offset) != 0.0:
        off = float(weight_offset)
        qw = accumulator(q_norm_weight) + off
        kw = accumulator(k_norm_weight) + off
    else:
        qw = q_norm_weight
        kw = k_norm_weight
    qn = rmsnorm(q, weight=qw, eps=eps)
    kn = rmsnorm(k, weight=kw, eps=eps)
    return rope_and_cache_update(qn, kn, v, k_cache, v_cache, cos, sin, pos, apply_rope=True)


def fused_adamw_step(
    param,
    grad,
    exp_avg,
    exp_avg_sq,
    *,
    step,
    lr=1e-3,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    weight_decay=0.01,
):
    """Exact FP32 reference for single-step decoupled AdamW update (in-place)."""
    p = param.float()
    g = grad.float()
    m = exp_avg.float()
    v = exp_avg_sq.float()
    p = p * (1.0 - float(lr) * float(weight_decay))
    m = float(beta1) * m + (1.0 - float(beta1)) * g
    v = float(beta2) * v + (1.0 - float(beta2)) * (g * g)
    bc1 = 1.0 - (float(beta1) ** int(step))
    bc2 = 1.0 - (float(beta2) ** int(step))
    denom = (v.sqrt() / (bc2**0.5)) + float(eps)
    p = p - (float(lr) / bc1) * (m / denom)
    param.copy_(p.to(param.dtype))
    exp_avg.copy_(m.to(exp_avg.dtype))
    exp_avg_sq.copy_(v.to(exp_avg_sq.dtype))
    return param
