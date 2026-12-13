"""Fused Rotary Position Embedding (RoPE) & RoPE+KVCache Triton kernels (LDG.128, zero atomic_add, f64_ops=0).

Upgrades:
- 2D tiled [BLOCK_N, BLOCK_HD] RoPE kernel saturating LDG.128/STG.128 across tokens/heads
  (eliminating the 75%-idle-thread single-token 32-element bottleneck)
- Fused Q+K RoPE (rope_qk): loads cos/sin ONCE across both Q and K heads
- Fused RoPE + Static KV Cache Append (rope_and_cache_update): replaces 4 kernels
  (rope(q), rope(k), k_cache.copy_, v_cache.copy_) with 1 single kernel launch
- Transparent C++ CUBIN v3 fast-dispatch cache + fixed-out binding for CubinSequence
"""

import torch
import triton
import triton.language as tl

from .capture import capture
from .cpp_launcher import fast_launch_cubin
from .launch import bind_compiled_kernel


@triton.jit
def _rope_kernel(
    X,
    Cos,
    Sin,
    Out,
    H,
    N,
    stride_xb,
    stride_xh,
    stride_xn,
    stride_xd,
    stride_cn,
    stride_cd,
    stride_sn,
    stride_sd,
    stride_ob,
    stride_oh,
    stride_on,
    stride_od,
    HALF_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    """2D tiled half-split RoPE kernel achieving vectorized LDG.128/STG.128 on [BLOCK_N, HALF_D]."""
    tl.static_assert(BLOCK_HD >= 16)
    tl.static_assert(BLOCK_N >= 1)
    tl.assume(H > 0)
    tl.assume(N > 0)
    tl.assume(stride_xd == 1)
    tl.assume(stride_cd == 1)
    tl.assume(stride_sd == 1)
    tl.assume(stride_od == 1)

    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    b_idx = bh // H
    h_idx = bh % H

    toks = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_HD), BLOCK_HD), BLOCK_HD)
    tok_mask = toks < N
    hd_mask = offs < HALF_D
    mask = tok_mask[:, None] & hd_mask[None, :]

    x_base = tl.cast(b_idx, tl.int64) * stride_xb + tl.cast(h_idx, tl.int64) * stride_xh
    o_base = tl.cast(b_idx, tl.int64) * stride_ob + tl.cast(h_idx, tl.int64) * stride_oh
    tok64 = tl.cast(toks[:, None], tl.int64)

    x1 = tl.load(X + x_base + tok64 * stride_xn + offs[None, :], mask=mask, other=0.0).to(tl.float32)
    x2 = tl.load(X + x_base + tok64 * stride_xn + (offs[None, :] + HALF_D), mask=mask, other=0.0).to(
        tl.float32
    )
    cos = tl.load(Cos + tok64 * stride_cn + offs[None, :], mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(Sin + tok64 * stride_sn + offs[None, :], mask=mask, other=0.0).to(tl.float32)

    if BACKWARD:
        y1 = x1 * cos + x2 * sin
        y2 = x2 * cos - x1 * sin
    else:
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin

    tl.store(Out + o_base + tok64 * stride_on + offs[None, :], y1, mask=mask)
    tl.store(Out + o_base + tok64 * stride_on + (offs[None, :] + HALF_D), y2, mask=mask)


@triton.jit
def _rope_and_cache_kernel(
    Q_in,
    K_in,
    V_in,
    Q_out,
    K_cache,
    V_cache,
    Cos,
    Sin,
    POS,
    H_Q,
    H_KV,
    N,
    stride_qib,
    stride_qih,
    stride_qin,
    stride_kib,
    stride_kih,
    stride_kin,
    stride_vib,
    stride_vih,
    stride_vin,
    stride_qob,
    stride_qoh,
    stride_qon,
    stride_kcb,
    stride_kch,
    stride_kcn,
    stride_vcb,
    stride_vch,
    stride_vcn,
    stride_cn,
    stride_sn,
    HALF_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    CACHE_AT_ZERO: tl.constexpr = False,
):
    """Fused Q-RoPE + K-RoPE + Static KV Cache Update in ONE single kernel launch.

    Grid: ``(cdiv(N, BLOCK_N), B * (H_Q + H_KV))``.
    Heads ``0..H_Q-1`` apply RoPE (when APPLY_ROPE) to Q_in -> Q_out.
    Heads ``H_Q..H_Q+H_KV-1`` apply RoPE (when APPLY_ROPE) to K_in -> K_cache[:, :, POS:POS+N]
    and simultaneously copy V_in -> V_cache[:, :, POS:POS+N].
    """
    tl.static_assert(BLOCK_HD >= 16)
    tl.static_assert(BLOCK_N >= 1)
    tl.assume(H_Q > 0)
    tl.assume(H_KV > 0)
    tl.assume(N > 0)

    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    total_h = H_Q + H_KV
    b_idx = pid_bh // total_h
    h_local = pid_bh % total_h

    toks = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_HD), BLOCK_HD), BLOCK_HD)
    tok_mask = toks < N
    hd_mask = offs < HALF_D
    mask = tok_mask[:, None] & hd_mask[None, :]
    tok64 = tl.cast(toks[:, None], tl.int64)
    pos_tok64 = tl.cast(POS + toks[:, None], tl.int64)
    cache_tok64 = tok64 if CACHE_AT_ZERO else pos_tok64

    if APPLY_ROPE:
        cos = tl.load(Cos + pos_tok64 * stride_cn + offs[None, :], mask=mask, other=1.0).to(tl.float32)
        sin = tl.load(Sin + pos_tok64 * stride_sn + offs[None, :], mask=mask, other=0.0).to(tl.float32)

    if h_local < H_Q:
        qi_base = tl.cast(b_idx, tl.int64) * stride_qib + tl.cast(h_local, tl.int64) * stride_qih
        qo_base = tl.cast(b_idx, tl.int64) * stride_qob + tl.cast(h_local, tl.int64) * stride_qoh
        x1 = tl.load(Q_in + qi_base + tok64 * stride_qin + offs[None, :], mask=mask, other=0.0)
        x2 = tl.load(Q_in + qi_base + tok64 * stride_qin + (offs[None, :] + HALF_D), mask=mask, other=0.0)
        if APPLY_ROPE:
            x1f = x1.to(tl.float32)
            x2f = x2.to(tl.float32)
            tl.store(Q_out + qo_base + tok64 * stride_qon + offs[None, :], x1f * cos - x2f * sin, mask=mask)
            tl.store(
                Q_out + qo_base + tok64 * stride_qon + (offs[None, :] + HALF_D),
                x2f * cos + x1f * sin,
                mask=mask,
            )
        else:
            tl.store(Q_out + qo_base + tok64 * stride_qon + offs[None, :], x1, mask=mask)
            tl.store(Q_out + qo_base + tok64 * stride_qon + (offs[None, :] + HALF_D), x2, mask=mask)
    else:
        hkv = h_local - H_Q
        ki_base = tl.cast(b_idx, tl.int64) * stride_kib + tl.cast(hkv, tl.int64) * stride_kih
        vi_base = tl.cast(b_idx, tl.int64) * stride_vib + tl.cast(hkv, tl.int64) * stride_vih
        kc_base = tl.cast(b_idx, tl.int64) * stride_kcb + tl.cast(hkv, tl.int64) * stride_kch
        vc_base = tl.cast(b_idx, tl.int64) * stride_vcb + tl.cast(hkv, tl.int64) * stride_vch

        k1 = tl.load(K_in + ki_base + tok64 * stride_kin + offs[None, :], mask=mask, other=0.0)
        k2 = tl.load(K_in + ki_base + tok64 * stride_kin + (offs[None, :] + HALF_D), mask=mask, other=0.0)
        v1 = tl.load(V_in + vi_base + tok64 * stride_vin + offs[None, :], mask=mask, other=0.0)
        v2 = tl.load(V_in + vi_base + tok64 * stride_vin + (offs[None, :] + HALF_D), mask=mask, other=0.0)

        if APPLY_ROPE:
            k1f = k1.to(tl.float32)
            k2f = k2.to(tl.float32)
            tl.store(K_cache + kc_base + cache_tok64 * stride_kcn + offs[None, :], k1f * cos - k2f * sin, mask=mask)
            tl.store(
                K_cache + kc_base + cache_tok64 * stride_kcn + (offs[None, :] + HALF_D),
                k2f * cos + k1f * sin,
                mask=mask,
            )
        else:
            tl.store(K_cache + kc_base + cache_tok64 * stride_kcn + offs[None, :], k1, mask=mask)
            tl.store(K_cache + kc_base + cache_tok64 * stride_kcn + (offs[None, :] + HALF_D), k2, mask=mask)

        tl.store(V_cache + vc_base + cache_tok64 * stride_vcn + offs[None, :], v1, mask=mask)
        tl.store(V_cache + vc_base + cache_tok64 * stride_vcn + (offs[None, :] + HALF_D), v2, mask=mask)


def build_rope_cache(seq_len, head_dim, *, base=10000.0, device="cpu", dtype=torch.float32):
    """Build ``(cos, sin)`` tables of shape ``[seq_len, head_dim // 2]`` in FP32/target dtype."""
    if head_dim % 2 != 0:
        raise ValueError("RoPE requires even head_dim")
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def _choose_rope_block_n(n, block_hd):
    if n >= 16 and block_hd <= 64:
        return 16
    if n >= 8:
        return 8
    if n >= 4:
        return 4
    return 1


def _run_rope(x, cos, sin, *, backward=False, out=None):
    b, h, n, d = x.shape
    half_d = d // 2
    if cos.ndim == 2 and cos.shape[0] >= n and cos.shape[1] == half_d and cos.is_contiguous():
        cos_2d = cos
    else:
        cos_2d = (
            cos[:n, :half_d].contiguous()
            if cos.ndim == 2
            else cos.reshape(-1, cos.shape[-1])[:n, :half_d].contiguous()
        )
    if sin.ndim == 2 and sin.shape[0] >= n and sin.shape[1] == half_d and sin.is_contiguous():
        sin_2d = sin
    else:
        sin_2d = (
            sin[:n, :half_d].contiguous()
            if sin.ndim == 2
            else sin.reshape(-1, sin.shape[-1])[:n, :half_d].contiguous()
        )
    out_buf = torch.empty((b, h, n, d), device=x.device, dtype=x.dtype) if out is None else out
    block_hd = max(16, triton.next_power_of_2(half_d))
    block_n = _choose_rope_block_n(n, block_hd)
    warps = 2 if (block_n * block_hd <= 512) else 4
    grid = (triton.cdiv(n, block_n), b * h)
    args = (
        x,
        cos_2d,
        sin_2d,
        out_buf,
        h,
        n,
        *x.stride(),
        cos_2d.stride(0),
        cos_2d.stride(1),
        sin_2d.stride(0),
        sin_2d.stride(1),
        *out_buf.stride(),
        half_d,
        block_n,
        block_hd,
        backward,
    )
    key = ("rope_2d", x.dtype, cos_2d.dtype, sin_2d.dtype, out_buf.dtype, half_d, block_n, block_hd, backward)
    label = "rope-bwd" if backward else "rope-fwd"
    if not fast_launch_cubin(key, _rope_kernel, grid, args, num_warps=warps, num_stages=2, label=label):
        compiled = _rope_kernel[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, label)
    return out_buf


def rope(x, cos, sin, *, out=None):
    """Apply fused RoPE to 4D ``[B, H, N, D]`` tensor (supports strided views with stride(-1)==1)."""
    return _run_rope(x, cos, sin, backward=False, out=out)


def rope_backward(grad_out, cos, sin):
    """Apply exact orthogonal inverse RoPE to ``grad_out``."""
    return _run_rope(grad_out, cos, sin, backward=True)


def rope_and_cache_update(
    q,
    k,
    v,
    k_cache,
    v_cache,
    cos,
    sin,
    pos,
    *,
    apply_rope=True,
    q_out=None,
):
    """Fused Q-RoPE + K-RoPE + Static KV Cache append in ONE single kernel launch.

    Accepts strided ``q [B, H_q, N, D]``, ``k [B, H_kv, N, D]``, ``v [B, H_kv, N, D]``
    (e.g., direct views into a fused QKV output tensor with zero transpose copy!) and
    writes rotated K & V directly into ``k_cache[:, :, pos:pos+N]`` / ``v_cache[:, :, pos:pos+N]``.
    """
    b, h_q, n, d = q.shape
    h_kv = k.shape[1]
    half_d = d // 2
    q_dst = torch.empty((b, h_q, n, d), device=q.device, dtype=q.dtype) if q_out is None else q_out
    cos_t = cos if (apply_rope and cos is not None) else q
    sin_t = sin if (apply_rope and sin is not None) else q
    cn_s = cos_t.stride(0) if (apply_rope and cos is not None) else 1
    sn_s = sin_t.stride(0) if (apply_rope and sin is not None) else 1
    block_hd = max(16, triton.next_power_of_2(half_d))
    block_n = _choose_rope_block_n(n, block_hd)
    warps = 2 if (block_n * block_hd <= 512) else 4
    grid = (triton.cdiv(n, block_n), b * (h_q + h_kv))
    args = (
        q,
        k,
        v,
        q_dst,
        k_cache,
        v_cache,
        cos_t,
        sin_t,
        int(pos),
        h_q,
        h_kv,
        n,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        q_dst.stride(0),
        q_dst.stride(1),
        q_dst.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        cn_s,
        sn_s,
        half_d,
        block_n,
        block_hd,
        bool(apply_rope),
    )
    key = (
        "rope_and_cache",
        q.dtype,
        k.dtype,
        v.dtype,
        q_dst.dtype,
        k_cache.dtype,
        v_cache.dtype,
        cos_t.dtype,
        sin_t.dtype,
        half_d,
        block_n,
        block_hd,
        bool(apply_rope),
    )
    if not fast_launch_cubin(
        key, _rope_and_cache_kernel, grid, args, num_warps=warps, num_stages=2, label="rope-and-cache"
    ):
        c = _rope_and_cache_kernel[grid](*args, num_warps=warps, num_stages=2)
        capture(c, "rope-and-cache")
    return q_dst


def bind_rope_and_cache_fixed_out(
    q, k, v, q_out, k_cache, v_cache, cos, sin, pos, *, apply_rope=True, cache_at_zero=False
):
    """Pre-bind fused RoPE + KV Cache Update for C++ CubinSequence (POS updated in-place)."""
    b, h_q, n, d = q.shape
    h_kv = k.shape[1]
    half_d = d // 2
    cos_t = cos if (apply_rope and cos is not None) else q
    sin_t = sin if (apply_rope and sin is not None) else q
    cn_s = cos_t.stride(0) if (apply_rope and cos is not None) else 1
    sn_s = sin_t.stride(0) if (apply_rope and sin is not None) else 1
    block_hd = max(16, triton.next_power_of_2(half_d))
    block_n = _choose_rope_block_n(n, block_hd)
    warps = 2 if (block_n * block_hd <= 512) else 4
    return bind_compiled_kernel(
        _rope_and_cache_kernel,
        (triton.cdiv(n, block_n), b * (h_q + h_kv)),
        (
            q,
            k,
            v,
            q_out,
            k_cache,
            v_cache,
            cos_t,
            sin_t,
            int(pos),
            h_q,
            h_kv,
            n,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            cn_s,
            sn_s,
            half_d,
            block_n,
            block_hd,
            bool(apply_rope),
            bool(cache_at_zero),
        ),
        num_warps=warps,
        num_stages=2,
        label="rope-and-cache-fixed",
        out_index=None,
    )


@triton.jit
def _mla_rope_and_cache_kernel(
    Q_rope,
    C_kv,
    K_rope,
    Q_rope_out,
    KV_latent_cache,
    K_rope_cache,
    Cos,
    Sin,
    POS,
    H,
    stride_qh,
    stride_qoh,
    stride_kvc_n,
    stride_krc_n,
    stride_cn,
    stride_sn,
    D_C: tl.constexpr,
    HALF_DR: tl.constexpr,
    BLOCK_DC: tl.constexpr,
    BLOCK_HDR: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
):
    """Fused B=1, N=1 MLA Q_rope + K_rope RoPE + Compressed KV Cache append (dynamic POS).

    Grid: ``(H + 2,)``:
      - ``pid < H``: copy/rotate ``Q_rope[0, pid, 0, :] -> Q_rope_out[0, pid, 0, :]``
      - ``pid == H``: copy/rotate ``K_rope[0, 0, :] -> K_rope_cache[0, POS, :]``
      - ``pid == H + 1``: copy ``C_kv[0, 0, :] -> KV_latent_cache[0, POS, :]``
    """
    tl.static_assert(BLOCK_DC >= D_C)
    tl.static_assert(BLOCK_HDR >= HALF_DR)
    pid = tl.program_id(0)

    if pid == H + 1:
        offs_c = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_DC), BLOCK_DC), BLOCK_DC)
        mask_c = offs_c < D_C
        val = tl.load(C_kv + offs_c, mask=mask_c, other=0.0)
        tl.store(
            KV_latent_cache + tl.cast(POS, tl.int64) * stride_kvc_n + offs_c, val, mask=mask_c
        )
    else:
        offs_h = tl.arange(0, BLOCK_HDR)
        mask_h = offs_h < HALF_DR
        if pid < H:
            src_base = tl.cast(pid, tl.int64) * stride_qh
            dst_base = tl.cast(pid, tl.int64) * stride_qoh
            x1 = tl.load(Q_rope + src_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            x2 = tl.load(Q_rope + src_base + HALF_DR + offs_h, mask=mask_h, other=0.0).to(
                tl.float32
            )
            if APPLY_ROPE:
                c = tl.load(Cos + tl.cast(POS, tl.int64) * stride_cn + offs_h, mask=mask_h, other=1.0).to(
                    tl.float32
                )
                s = tl.load(Sin + tl.cast(POS, tl.int64) * stride_sn + offs_h, mask=mask_h, other=0.0).to(
                    tl.float32
                )
                y1 = x1 * c - x2 * s
                y2 = x2 * c + x1 * s
            else:
                y1, y2 = x1, x2
            tl.store(Q_rope_out + dst_base + offs_h, y1, mask=mask_h)
            tl.store(Q_rope_out + dst_base + HALF_DR + offs_h, y2, mask=mask_h)
        else:
            x1 = tl.load(K_rope + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            x2 = tl.load(K_rope + HALF_DR + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            if APPLY_ROPE:
                c = tl.load(Cos + tl.cast(POS, tl.int64) * stride_cn + offs_h, mask=mask_h, other=1.0).to(
                    tl.float32
                )
                s = tl.load(Sin + tl.cast(POS, tl.int64) * stride_sn + offs_h, mask=mask_h, other=0.0).to(
                    tl.float32
                )
                y1 = x1 * c - x2 * s
                y2 = x2 * c + x1 * s
            else:
                y1, y2 = x1, x2
            dst_base = tl.cast(POS, tl.int64) * stride_krc_n
            tl.store(K_rope_cache + dst_base + offs_h, y1, mask=mask_h)
            tl.store(K_rope_cache + dst_base + HALF_DR + offs_h, y2, mask=mask_h)


def bind_mla_rope_and_cache_fixed_out(
    q_rope,
    c_kv,
    k_rope,
    q_rope_out,
    kv_latent_cache,
    k_rope_cache,
    cos,
    sin,
    pos,
    *,
    apply_rope=True,
):
    """Pre-bind B=1 MLA fused RoPE + Compressed KV Cache append for C++ CubinSequence."""
    h = q_rope.shape[1]
    d_r = q_rope.shape[-1]
    d_c = c_kv.shape[-1]
    half_dr = d_r // 2
    cos_t = cos if (apply_rope and cos is not None) else q_rope
    sin_t = sin if (apply_rope and sin is not None) else q_rope
    cn_s = cos_t.stride(0) if (apply_rope and cos is not None) else 1
    sn_s = sin_t.stride(0) if (apply_rope and sin is not None) else 1
    block_dc = max(32, triton.next_power_of_2(d_c))
    block_hdr = max(16, triton.next_power_of_2(half_dr))
    return bind_compiled_kernel(
        _mla_rope_and_cache_kernel,
        (h + 2,),
        (
            q_rope,
            c_kv,
            k_rope,
            q_rope_out,
            kv_latent_cache,
            k_rope_cache,
            cos_t,
            sin_t,
            int(pos),
            h,
            q_rope.stride(1),
            q_rope_out.stride(1),
            kv_latent_cache.stride(1),
            k_rope_cache.stride(1),
            cn_s,
            sn_s,
            d_c,
            half_dr,
            block_dc,
            block_hdr,
            bool(apply_rope),
        ),
        num_warps=2,
        num_stages=2,
        label="mla-rope-cache-fixed",
        out_index=None,
    )


@triton.jit
def _kv_cache_write_kernel(
    K_in,
    V_in,
    K_cache,
    V_cache,
    POS,
    H_KV,
    N,
    stride_kib,
    stride_kih,
    stride_kin,
    stride_vib,
    stride_vih,
    stride_vin,
    stride_kcb,
    stride_kch,
    stride_kcn,
    stride_vcb,
    stride_vch,
    stride_vcn,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused strided K+V static cache write in ONE vectorized LDG.128/STG.128 kernel."""
    tl.static_assert(D >= 16)
    tl.static_assert(BLOCK_N >= 1)
    tl.assume(H_KV > 0)
    tl.assume(N > 0)

    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b_idx = pid_bh // H_KV
    h_idx = pid_bh % H_KV

    toks = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
    mask = toks[:, None] < N
    tok64 = tl.cast(toks[:, None], tl.int64)
    pos64 = tl.cast(POS + toks[:, None], tl.int64)

    ki_base = tl.cast(b_idx, tl.int64) * stride_kib + tl.cast(h_idx, tl.int64) * stride_kih
    vi_base = tl.cast(b_idx, tl.int64) * stride_vib + tl.cast(h_idx, tl.int64) * stride_vih
    kc_base = tl.cast(b_idx, tl.int64) * stride_kcb + tl.cast(h_idx, tl.int64) * stride_kch
    vc_base = tl.cast(b_idx, tl.int64) * stride_vcb + tl.cast(h_idx, tl.int64) * stride_vch

    k_val = tl.load(K_in + ki_base + tok64 * stride_kin + offs[None, :], mask=mask, other=0.0)
    v_val = tl.load(V_in + vi_base + tok64 * stride_vin + offs[None, :], mask=mask, other=0.0)
    tl.store(K_cache + kc_base + pos64 * stride_kcn + offs[None, :], k_val, mask=mask)
    tl.store(V_cache + vc_base + pos64 * stride_vcn + offs[None, :], v_val, mask=mask)


def kv_cache_update(k, v, k_cache, v_cache, pos):
    """Write strided K/V [B, H_kv, N, D] into static K/V cache at ``pos`` in 1 kernel."""
    b, h_kv, n, d = k.shape
    block_n = 16 if (n >= 16 and d <= 128) else (8 if n >= 8 else (4 if n >= 4 else 1))
    warps = 4 if (block_n * d >= 1024) else 2
    grid = (triton.cdiv(n, block_n), b * h_kv)
    args = (
        k,
        v,
        k_cache,
        v_cache,
        int(pos),
        h_kv,
        n,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        d,
        block_n,
    )
    key = ("kv_cache_write", k.dtype, v.dtype, k_cache.dtype, v_cache.dtype, d, block_n)
    if not fast_launch_cubin(
        key, _kv_cache_write_kernel, grid, args, num_warps=warps, num_stages=2, label="kv-cache-write"
    ):
        compiled = _kv_cache_write_kernel[grid](*args, num_warps=warps, num_stages=2)
        capture(compiled, "kv-cache-write")


def bind_kv_cache_write_fixed_out(k, v, k_cache, v_cache, pos):
    """Pre-bind fused strided K+V static cache write for C++ CubinSequence."""
    b, h_kv, n, d = k.shape
    block_n = 16 if (n >= 16 and d <= 128) else (8 if n >= 8 else (4 if n >= 4 else 1))
    warps = 4 if (block_n * d >= 1024) else 2
    return bind_compiled_kernel(
        _kv_cache_write_kernel,
        (triton.cdiv(n, block_n), b * h_kv),
        (
            k,
            v,
            k_cache,
            v_cache,
            int(pos),
            h_kv,
            n,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            d,
            block_n,
        ),
        num_warps=warps,
        num_stages=2,
        label="kv-cache-write-fixed",
        out_index=None,
    )


@triton.jit
def _qk_norm_rope_and_cache_kernel(
    Q_in,
    K_in,
    V_in,
    Q_norm_w,
    K_norm_w,
    Q_out,
    K_cache,
    V_cache,
    Cos,
    Sin,
    POS,
    H_Q,
    H_KV,
    N,
    EPS,
    WEIGHT_OFFSET,
    stride_qib,
    stride_qih,
    stride_qin,
    stride_kib,
    stride_kih,
    stride_kin,
    stride_vib,
    stride_vih,
    stride_vin,
    stride_qob,
    stride_qoh,
    stride_qon,
    stride_kcb,
    stride_kch,
    stride_kcn,
    stride_vcb,
    stride_vch,
    stride_vcn,
    stride_cn,
    stride_sn,
    HALF_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    EVEN_N: tl.constexpr = False,
    EVEN_HD: tl.constexpr = False,
    HAS_WEIGHT_OFFSET: tl.constexpr = False,
    CACHE_AT_ZERO: tl.constexpr = False,
):
    """Qwen3 / Gemma-3 / Llama-4 single-kernel Fused QK-RMSNorm + RoPE + KV Cache Update.

    Replaces 6 separate launches (Q-RMSNorm, K-RMSNorm, Q-RoPE, K-RoPE, K-cache copy, V-cache copy)
    with ONE load-balanced vectorized LDG.128/STG.128 kernel (``H_Q + 2 * H_KV`` parallel CTAs)
    and zero intermediate global writes.
    """
    tl.static_assert(BLOCK_HD >= 16)
    tl.static_assert(BLOCK_N >= 1)
    tl.assume(H_Q > 0)
    tl.assume(H_KV > 0)
    tl.assume(N > 0)

    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    total_h = H_Q + 2 * H_KV
    b_idx = pid_bh // total_h
    h_local = pid_bh % total_h

    toks = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_HD), BLOCK_HD), BLOCK_HD)
    tok64 = tl.cast(toks[:, None], tl.int64)
    pos_tok64 = tl.cast(POS + toks[:, None], tl.int64)
    cache_tok64 = tok64 if CACHE_AT_ZERO else pos_tok64

    if not EVEN_N:
        tok_mask = toks < N
    if not EVEN_HD:
        hd_mask = offs < HALF_D

    if h_local >= H_Q + H_KV:
        hkv = h_local - H_Q - H_KV
        vi_base = tl.cast(b_idx, tl.int64) * stride_vib + tl.cast(hkv, tl.int64) * stride_vih
        vc_base = tl.cast(b_idx, tl.int64) * stride_vcb + tl.cast(hkv, tl.int64) * stride_vch
        if EVEN_N and EVEN_HD:
            v1 = tl.load(V_in + vi_base + tok64 * stride_vin + offs[None, :])
            v2 = tl.load(V_in + vi_base + tok64 * stride_vin + (offs[None, :] + HALF_D))
            tl.store(V_cache + vc_base + cache_tok64 * stride_vcn + offs[None, :], v1)
            tl.store(V_cache + vc_base + cache_tok64 * stride_vcn + (offs[None, :] + HALF_D), v2)
        else:
            mask = (
                tok_mask[:, None]
                if EVEN_HD
                else (hd_mask[None, :] if EVEN_N else (tok_mask[:, None] & hd_mask[None, :]))
            )
            v1 = tl.load(V_in + vi_base + tok64 * stride_vin + offs[None, :], mask=mask, other=0.0)
            v2 = tl.load(
                V_in + vi_base + tok64 * stride_vin + (offs[None, :] + HALF_D), mask=mask, other=0.0
            )
            tl.store(V_cache + vc_base + cache_tok64 * stride_vcn + offs[None, :], v1, mask=mask)
            tl.store(V_cache + vc_base + cache_tok64 * stride_vcn + (offs[None, :] + HALF_D), v2, mask=mask)
    else:
        inv_d = tl.cast(1.0 / (2 * HALF_D), tl.float32)
        eps_f = tl.cast(EPS, tl.float32)
        if EVEN_N and EVEN_HD:
            cos = tl.load(Cos + pos_tok64 * stride_cn + offs[None, :]).to(tl.float32)
            sin = tl.load(Sin + pos_tok64 * stride_sn + offs[None, :]).to(tl.float32)
        else:
            mask = (
                tok_mask[:, None]
                if EVEN_HD
                else (hd_mask[None, :] if EVEN_N else (tok_mask[:, None] & hd_mask[None, :]))
            )
            cos = tl.load(Cos + pos_tok64 * stride_cn + offs[None, :], mask=mask, other=1.0).to(
                tl.float32
            )
            sin = tl.load(Sin + pos_tok64 * stride_sn + offs[None, :], mask=mask, other=0.0).to(
                tl.float32
            )

        if h_local < H_Q:
            qi_base = tl.cast(b_idx, tl.int64) * stride_qib + tl.cast(h_local, tl.int64) * stride_qih
            qo_base = tl.cast(b_idx, tl.int64) * stride_qob + tl.cast(h_local, tl.int64) * stride_qoh
            if EVEN_N and EVEN_HD:
                x1 = tl.load(Q_in + qi_base + tok64 * stride_qin + offs[None, :]).to(tl.float32)
                x2 = tl.load(Q_in + qi_base + tok64 * stride_qin + (offs[None, :] + HALF_D)).to(
                    tl.float32
                )
                w1 = tl.load(Q_norm_w + offs).to(tl.float32)
                w2 = tl.load(Q_norm_w + offs + HALF_D).to(tl.float32)
            else:
                x1 = tl.load(
                    Q_in + qi_base + tok64 * stride_qin + offs[None, :], mask=mask, other=0.0
                ).to(tl.float32)
                x2 = tl.load(
                    Q_in + qi_base + tok64 * stride_qin + (offs[None, :] + HALF_D),
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                w1 = (
                    tl.load(Q_norm_w + offs).to(tl.float32)
                    if EVEN_HD
                    else tl.load(Q_norm_w + offs, mask=hd_mask, other=1.0).to(tl.float32)
                )
                w2 = (
                    tl.load(Q_norm_w + offs + HALF_D).to(tl.float32)
                    if EVEN_HD
                    else tl.load(Q_norm_w + offs + HALF_D, mask=hd_mask, other=1.0).to(tl.float32)
                )

            if HAS_WEIGHT_OFFSET:
                w_off = tl.cast(WEIGHT_OFFSET, tl.float32)
                w1 = w1 + w_off
                w2 = w2 + w_off
            ss = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) * inv_d
            rstd = tl.rsqrt(ss + eps_f)
            n1 = x1 * rstd[:, None] * w1[None, :]
            n2 = x2 * rstd[:, None] * w2[None, :]

            if EVEN_N and EVEN_HD:
                tl.store(Q_out + qo_base + tok64 * stride_qon + offs[None, :], n1 * cos - n2 * sin)
                tl.store(
                    Q_out + qo_base + tok64 * stride_qon + (offs[None, :] + HALF_D),
                    n2 * cos + n1 * sin,
                )
            else:
                tl.store(
                    Q_out + qo_base + tok64 * stride_qon + offs[None, :],
                    n1 * cos - n2 * sin,
                    mask=mask,
                )
                tl.store(
                    Q_out + qo_base + tok64 * stride_qon + (offs[None, :] + HALF_D),
                    n2 * cos + n1 * sin,
                    mask=mask,
                )
        else:
            hkv = h_local - H_Q
            ki_base = tl.cast(b_idx, tl.int64) * stride_kib + tl.cast(hkv, tl.int64) * stride_kih
            kc_base = tl.cast(b_idx, tl.int64) * stride_kcb + tl.cast(hkv, tl.int64) * stride_kch
            if EVEN_N and EVEN_HD:
                k1 = tl.load(K_in + ki_base + tok64 * stride_kin + offs[None, :]).to(tl.float32)
                k2 = tl.load(K_in + ki_base + tok64 * stride_kin + (offs[None, :] + HALF_D)).to(
                    tl.float32
                )
                kw1 = tl.load(K_norm_w + offs).to(tl.float32)
                kw2 = tl.load(K_norm_w + offs + HALF_D).to(tl.float32)
            else:
                k1 = tl.load(
                    K_in + ki_base + tok64 * stride_kin + offs[None, :], mask=mask, other=0.0
                ).to(tl.float32)
                k2 = tl.load(
                    K_in + ki_base + tok64 * stride_kin + (offs[None, :] + HALF_D),
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                kw1 = (
                    tl.load(K_norm_w + offs).to(tl.float32)
                    if EVEN_HD
                    else tl.load(K_norm_w + offs, mask=hd_mask, other=1.0).to(tl.float32)
                )
                kw2 = (
                    tl.load(K_norm_w + offs + HALF_D).to(tl.float32)
                    if EVEN_HD
                    else tl.load(K_norm_w + offs + HALF_D, mask=hd_mask, other=1.0).to(tl.float32)
                )

            if HAS_WEIGHT_OFFSET:
                w_off = tl.cast(WEIGHT_OFFSET, tl.float32)
                kw1 = kw1 + w_off
                kw2 = kw2 + w_off
            ss = (tl.sum(k1 * k1, axis=1) + tl.sum(k2 * k2, axis=1)) * inv_d
            rstd = tl.rsqrt(ss + eps_f)
            nk1 = k1 * rstd[:, None] * kw1[None, :]
            nk2 = k2 * rstd[:, None] * kw2[None, :]

            if EVEN_N and EVEN_HD:
                tl.store(K_cache + kc_base + cache_tok64 * stride_kcn + offs[None, :], nk1 * cos - nk2 * sin)
                tl.store(
                    K_cache + kc_base + cache_tok64 * stride_kcn + (offs[None, :] + HALF_D),
                    nk2 * cos + nk1 * sin,
                )
            else:
                tl.store(
                    K_cache + kc_base + cache_tok64 * stride_kcn + offs[None, :],
                    nk1 * cos - nk2 * sin,
                    mask=mask,
                )
                tl.store(
                    K_cache + kc_base + cache_tok64 * stride_kcn + (offs[None, :] + HALF_D),
                    nk2 * cos + nk1 * sin,
                    mask=mask,
                )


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
    q_out=None,
):
    """Fused QK-RMSNorm + RoPE + Static KV Cache append in ONE single kernel launch.

    Set ``weight_offset=0.0`` for Qwen3 / standard RMSNorm weights, or ``weight_offset=1.0``
    for Gemma-3 zero-centered ``(1.0 + weight)`` QK-Norm scaling.
    """
    b, h_q, n, d = q.shape
    h_kv = k.shape[1]
    half_d = d // 2
    q_dst = torch.empty((b, h_q, n, d), device=q.device, dtype=q.dtype) if q_out is None else q_out
    qw = q_norm_weight if q_norm_weight.is_contiguous() else q_norm_weight.contiguous()
    kw = k_norm_weight if k_norm_weight.is_contiguous() else k_norm_weight.contiguous()
    w_off = float(weight_offset)
    has_w_off = w_off != 0.0
    block_hd = max(16, triton.next_power_of_2(half_d))
    block_n = 8 if n >= 8 else (4 if n >= 4 else 1)
    warps = 4 if (block_n * block_hd >= 512) else 2
    even_n = (n % block_n) == 0
    even_hd = half_d == block_hd
    grid = (triton.cdiv(n, block_n), b * (h_q + 2 * h_kv))
    args = (
        q,
        k,
        v,
        qw,
        kw,
        q_dst,
        k_cache,
        v_cache,
        cos,
        sin,
        int(pos),
        h_q,
        h_kv,
        n,
        float(eps),
        w_off,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        q_dst.stride(0),
        q_dst.stride(1),
        q_dst.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        cos.stride(0),
        sin.stride(0),
        half_d,
        block_n,
        block_hd,
        even_n,
        even_hd,
        has_w_off,
    )
    key = (
        "qk_norm_rope_cache",
        q.dtype,
        k.dtype,
        v.dtype,
        qw.dtype,
        kw.dtype,
        q_dst.dtype,
        k_cache.dtype,
        v_cache.dtype,
        cos.dtype,
        sin.dtype,
        half_d,
        block_n,
        block_hd,
        even_n,
        even_hd,
        has_w_off,
    )
    if not fast_launch_cubin(
        key, _qk_norm_rope_and_cache_kernel, grid, args, num_warps=warps, num_stages=2, label="qk-norm-rope-cache"
    ):
        c = _qk_norm_rope_and_cache_kernel[grid](*args, num_warps=warps, num_stages=2)
        capture(c, "qk-norm-rope-cache")
    return q_dst


def bind_qk_norm_rope_and_cache_fixed_out(
    q,
    k,
    v,
    q_norm_weight,
    k_norm_weight,
    q_out,
    k_cache,
    v_cache,
    cos,
    sin,
    pos,
    *,
    eps=1e-6,
    weight_offset=0.0,
    cache_at_zero=False,
):
    """Pre-bind fused QK-RMSNorm + RoPE + KV Cache Update for C++ CubinSequence (POS updated in-place)."""
    b, h_q, n, d = q.shape
    h_kv = k.shape[1]
    half_d = d // 2
    qw = q_norm_weight if q_norm_weight.is_contiguous() else q_norm_weight.contiguous()
    kw = k_norm_weight if k_norm_weight.is_contiguous() else k_norm_weight.contiguous()
    w_off = float(weight_offset)
    has_w_off = w_off != 0.0
    block_hd = max(16, triton.next_power_of_2(half_d))
    block_n = 8 if n >= 8 else (4 if n >= 4 else 1)
    warps = 4 if (block_n * block_hd >= 512) else 2
    even_n = (n % block_n) == 0
    even_hd = half_d == block_hd
    grid = (triton.cdiv(n, block_n), b * (h_q + 2 * h_kv))
    return bind_compiled_kernel(
        _qk_norm_rope_and_cache_kernel,
        grid,
        (
            q,
            k,
            v,
            qw,
            kw,
            q_out,
            k_cache,
            v_cache,
            cos,
            sin,
            int(pos),
            h_q,
            h_kv,
            n,
            float(eps),
            w_off,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            cos.stride(0),
            sin.stride(0),
            half_d,
            block_n,
            block_hd,
            even_n,
            even_hd,
            has_w_off,
            bool(cache_at_zero),
        ),
        num_warps=warps,
        num_stages=2,
        label="qk-norm-rope-cache-fixed",
        out_index=None,
    )
