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


def gqa_attention(q, k, v, causal=False):
    """FP32/FP64 reference for Grouped-Query Attention (H_q % H_kv == 0, N_q <= N_kv)."""
    qq, kk, vv = map(accumulator, (q, k, v))
    b, h_q, n_q, d = qq.shape
    h_kv, n_kv = kk.shape[1], kk.shape[2]
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")
    group = h_q // h_kv
    k_rep = kk.repeat_interleave(group, dim=1)
    v_rep = vv.repeat_interleave(group, dim=1)
    scores = (qq @ k_rep.transpose(-1, -2)) / math.sqrt(d)
    if causal:
        offset = n_kv - n_q
        rows = torch.arange(n_q, device=q.device)[:, None] + offset
        cols = torch.arange(n_kv, device=q.device)[None, :]
        scores = scores.masked_fill(cols > rows, -torch.inf)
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
):
    """FP32/FP64 reference for Paged GQA Decode (supports FP16/BF16 and FP8 e4m3fn KV cache)."""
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
        # [nb, block_size, h_kv, d] -> [sl, h_kv, d] -> [h_kv, sl, d]
        k_seq = kf[phys].reshape(nb * block_size, h_kv, d)[:sl].transpose(0, 1)
        v_seq = vf[phys].reshape(nb * block_size, h_kv, d)[:sl].transpose(0, 1)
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


def gqa_ragged_prefill(q, k, v, cu_seqlens_q, cu_seqlens_k=None, *, causal=True):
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
        oi = gqa_attention(qi, ki, vi, causal=causal)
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
