"""Plugin-style LLM & HuggingFace Llama/Qwen/DeepSeek-MLA integrations (Phase 7 SOTA).

Provides:
1. Self-contained architectural replicas (``GQALM`` matching Qwen2.5-0.5B/1.5B &
   Llama-3-1B/3B; ``DeepSeekMLALM`` matching DeepSeek absorbed compressed-KV MLA)
   with:
   - Fused packed QKV & Gate+Up projections (1 GEMV/GEMM instead of 3/2)
   - Fused Residual + LayerNorm / RMSNorm across sub-layer & layer boundaries
   - Zero-copy ``out_layout="bnhd"`` Strided Attention + Fused RoPE & KV Cache Update
   - Bandwidth-optimal M<=16 Decode GEMV + Fused Gate+Up+SwiGLU GEMV + Head-Grouped
     Tensor Core Split-KV Decode (7x-16x KV reuse)
   - Optional Ada sm_89 W8A16 FP8 weight quantization (``enable_fp8_w8a16``)
   - Full-model single-call C++ CUBIN ``CubinSequence`` dynamic decode runner
     (``prepare_gqa_lm_decode_cpp``)
2. Reversible in-place HuggingFace monkey-patcher (``patch_hf_model`` /
   ``unpatch_hf_model``) swapping GQA attention to ``triton_ops_lab::gqa_attention``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ops import (
    fused_linear_cross_entropy,
    gemv,
    gemv_swiglu,
    gqa_attention,
    layernorm,
    matmul,
    mla_attention,
    residual_layernorm,
    residual_rmsnorm,
    rmsnorm,
    rope,
    rope_and_cache_update,
    swiglu,
    swiglu_packed,
)


def _make_rope_tables(
    max_seq_len: int, head_dim: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _quantize_weight_w8a16(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-column float8_e4m3fn quantization of weight [K, N] -> (w_fp8 [K, N], scale [N])."""
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PyTorch float8_e4m3fn dtype is unavailable")
    wf = w.float()
    amax = wf.abs().amax(dim=0).clamp_min(1e-6)
    scale = (amax / 448.0).to(torch.float32)
    q = (wf / scale[None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, scale.contiguous()


@dataclass(frozen=True)
class GQAConfig:
    name: str
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    num_hidden_layers: int
    max_seq_len: int = 2048
    eps: float = 1e-5
    vocab_size: int = 0

    def __post_init__(self) -> None:
        if self.num_attention_heads * self.head_dim != self.hidden_size:
            raise ValueError("num_attention_heads * head_dim must equal hidden_size")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim not in {32, 64, 128}:
            raise ValueError("triton_ops_lab GQA requires head_dim in {32, 64, 128}")

    def kv_cache_bytes(self, batch_size: int, seq_len: int, dtype_bytes: int = 2) -> int:
        return (
            2
            * self.num_hidden_layers
            * batch_size
            * self.num_key_value_heads
            * seq_len
            * self.head_dim
            * dtype_bytes
        )


@dataclass(frozen=True)
class DeepSeekMLAConfig:
    name: str
    hidden_size: int
    num_attention_heads: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    intermediate_size: int
    num_hidden_layers: int
    max_seq_len: int = 2048
    eps: float = 1e-5
    vocab_size: int = 0

    def __post_init__(self) -> None:
        if self.kv_lora_rank not in {32, 64, 128, 256}:
            raise ValueError("triton_ops_lab MLA requires kv_lora_rank in {32, 64, 128, 256}")
        if self.qk_rope_head_dim not in {32, 64}:
            raise ValueError("triton_ops_lab MLA requires qk_rope_head_dim in {32, 64}")

    def kv_cache_bytes(self, batch_size: int, seq_len: int, dtype_bytes: int = 2) -> int:
        return (
            self.num_hidden_layers
            * batch_size
            * seq_len
            * (self.kv_lora_rank + self.qk_rope_head_dim)
            * dtype_bytes
        )

    def equivalent_mha_kv_cache_bytes(
        self, batch_size: int, seq_len: int, dtype_bytes: int = 2
    ) -> int:
        head_dim = self.hidden_size // self.num_attention_heads
        return (
            2
            * self.num_hidden_layers
            * batch_size
            * self.num_attention_heads
            * seq_len
            * head_dim
            * dtype_bytes
        )


GQA_PRESETS: dict[str, GQAConfig] = {
    "tiny-gqa-smoke": GQAConfig(
        name="tiny-gqa-smoke",
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=256,
        num_hidden_layers=2,
        max_seq_len=512,
    ),
    "qwen2.5-0.5b": GQAConfig(
        name="qwen2.5-0.5b",
        hidden_size=896,
        num_attention_heads=14,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=4864,
        num_hidden_layers=24,
        max_seq_len=2048,
    ),
    "llama3-1b": GQAConfig(
        name="llama3-1b",
        hidden_size=2048,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=64,
        intermediate_size=8192,
        num_hidden_layers=16,
        max_seq_len=2048,
    ),
    "qwen2.5-1.5b": GQAConfig(
        name="qwen2.5-1.5b",
        hidden_size=1536,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=128,
        intermediate_size=8960,
        num_hidden_layers=28,
        max_seq_len=2048,
    ),
    "llama3-3b": GQAConfig(
        name="llama3-3b",
        hidden_size=3072,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=8192,
        num_hidden_layers=28,
        max_seq_len=2048,
    ),
    "llama3-8b": GQAConfig(
        name="llama3-8b",
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=14336,
        num_hidden_layers=32,
        max_seq_len=2048,
    ),
    "llama3-8b-4l": GQAConfig(
        name="llama3-8b-4l",
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=14336,
        num_hidden_layers=4,
        max_seq_len=2048,
    ),
}

DEEPSEEK_MLA_PRESETS: dict[str, DeepSeekMLAConfig] = {
    "tiny-mla-smoke": DeepSeekMLAConfig(
        name="tiny-mla-smoke",
        hidden_size=128,
        num_attention_heads=4,
        kv_lora_rank=64,
        qk_rope_head_dim=32,
        intermediate_size=256,
        num_hidden_layers=2,
        max_seq_len=512,
    ),
    "deepseek-mla-lite": DeepSeekMLAConfig(
        name="deepseek-mla-lite",
        hidden_size=1024,
        num_attention_heads=16,
        kv_lora_rank=128,
        qk_rope_head_dim=64,
        intermediate_size=2816,
        num_hidden_layers=12,
        max_seq_len=2048,
    ),
}


class StaticKVCache:
    """Pre-allocated static [B, H_kv, max_seq_len, D] KV cache (CUDA Graph safe)."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.k = [
            torch.zeros(
                (batch_size, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype
            )
            for _ in range(num_layers)
        ]
        self.v = [
            torch.zeros(
                (batch_size, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype
            )
            for _ in range(num_layers)
        ]

    def update(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor, pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq = k_new.shape[2]
        end = pos + seq
        if end > self.max_seq_len:
            raise ValueError(f"KV cache overflow: {end} > {self.max_seq_len}")
        self.k[layer_idx][:, :, pos:end, :].copy_(k_new)
        self.v[layer_idx][:, :, pos:end, :].copy_(v_new)
        return self.k[layer_idx][:, :, :end, :], self.v[layer_idx][:, :, :end, :]

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k) + sum(
            t.numel() * t.element_size() for t in self.v
        )


class CompressedMLAKVCache:
    """Pre-allocated DeepSeek MLA compressed latent cache: [B, max_seq, D_c] + [B, max_seq, D_r]."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        max_seq_len: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.kv_latent = [
            torch.zeros((batch_size, max_seq_len, kv_lora_rank), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.k_rope = [
            torch.zeros((batch_size, max_seq_len, qk_rope_head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]

    def update(
        self, layer_idx: int, c_kv: torch.Tensor, k_r: torch.Tensor, pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq = c_kv.shape[1]
        end = pos + seq
        if end > self.max_seq_len:
            raise ValueError(f"MLA KV cache overflow: {end} > {self.max_seq_len}")
        self.kv_latent[layer_idx][:, pos:end, :].copy_(c_kv)
        self.k_rope[layer_idx][:, pos:end, :].copy_(k_r)
        return self.kv_latent[layer_idx][:, :end, :], self.k_rope[layer_idx][:, :end, :]

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.kv_latent) + sum(
            t.numel() * t.element_size() for t in self.k_rope
        )


def _linear(
    x_2d: torch.Tensor,
    w_t: torch.Tensor,
    *,
    backend: str,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    residual: torch.Tensor | None = None,
    scale_b: torch.Tensor | None = None,
) -> torch.Tensor:
    if backend == "triton":
        if scale_b is not None and x_2d.shape[0] <= 16:
            return gemv(
                x_2d,
                w_t,
                bias=bias,
                activation=activation,
                residual=residual,
                scale_b=scale_b,
                backend="triton",
            )
        if x_2d.shape[0] <= 16 and x_2d.shape[1] >= 128 and x_2d.dtype in (torch.float16, torch.bfloat16):
            return gemv(
                x_2d,
                w_t,
                bias=bias,
                activation=activation,
                residual=residual,
                backend="triton",
            )
        return matmul(
            x_2d,
            w_t,
            bias=bias,
            activation=activation,
            residual=residual,
            backend="triton",
            variant="fused",
        )
    if backend == "triton_op":
        from .. import triton_ops  # noqa: F401

        return torch.ops.triton_ops_lab.matmul(x_2d, w_t, bias, residual, activation or "")
    out = torch.mm(x_2d, w_t)
    if bias is not None:
        out = out + bias
    if activation == "gelu":
        out = F.gelu(out, approximate="tanh")
    return out + residual if residual is not None else out


def _norm(
    x_2d: torch.Tensor,
    eps: float,
    *,
    backend: str,
    use_rmsnorm: bool = False,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if use_rmsnorm:
        if backend == "triton":
            return rmsnorm(x_2d, weight=weight, eps=eps, backend="triton")
        if backend == "triton_op":
            from .. import triton_ops  # noqa: F401

            out, _ = torch.ops.triton_ops_lab.rmsnorm(x_2d, weight, float(eps))
            return out
        return rmsnorm(x_2d, weight=weight, eps=eps, backend="reference")
    if backend == "triton":
        return layernorm(x_2d, eps=eps, backend="triton")
    if backend == "triton_op":
        from .. import triton_ops  # noqa: F401

        return torch.ops.triton_ops_lab.layernorm(x_2d, None, None, float(eps))
    return F.layer_norm(x_2d, (x_2d.shape[-1],), eps=eps)


def _residual_norm(
    x_2d: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
    *,
    backend: str,
    use_rmsnorm: bool = False,
    weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_rmsnorm:
        if backend == "triton":
            return residual_rmsnorm(x_2d, residual, weight=weight, eps=eps, backend="triton")
        return residual_rmsnorm(x_2d, residual, weight=weight, eps=eps, backend="reference")
    if backend == "triton":
        return residual_layernorm(x_2d, residual, eps=eps, backend="triton")
    h = x_2d + residual
    return F.layer_norm(h, (x_2d.shape[-1],), eps=eps), h


def _apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, backend: str
) -> torch.Tensor:
    if backend == "triton":
        return rope(x, cos, sin, backend="triton")
    if backend == "triton_op":
        from .. import triton_ops  # noqa: F401

        return torch.ops.triton_ops_lab.rope(x, cos, sin)
    return rope(x, cos, sin, backend="reference")


def _apply_swiglu(gate: torch.Tensor, up: torch.Tensor, *, backend: str) -> torch.Tensor:
    if backend == "triton":
        return swiglu(gate, up, backend="triton")
    if backend == "triton_op":
        from .. import triton_ops  # noqa: F401

        return torch.ops.triton_ops_lab.swiglu(gate, up)
    return swiglu(gate, up, backend="torch")


class GQAAttention(nn.Module):
    """Standard Llama/Qwen2.5-style GQA module with packed QKV, zero-copy BNHD, & optional W8A16."""

    def __init__(self, cfg: GQAConfig, *, use_modern_llm_ops: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_modern_llm_ops = use_modern_llm_ops
        d = cfg.hidden_size
        kv_d = cfg.num_key_value_heads * cfg.head_dim
        scale = 1.0 / math.sqrt(d)
        self.register_buffer("w_q", torch.randn(d, d) * scale)
        self.register_buffer("w_k", torch.randn(d, kv_d) * scale)
        self.register_buffer("w_v", torch.randn(d, kv_d) * scale)
        self.register_buffer("w_o", torch.randn(d, d) * scale)
        if use_modern_llm_ops:
            cos, sin = _make_rope_tables(cfg.max_seq_len, cfg.head_dim)
            self.register_buffer("rope_cos", cos)
            self.register_buffer("rope_sin", sin)
        self._packed_qkv_key: tuple | None = None
        self._packed_qkv: torch.Tensor | None = None
        self._fp8_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None

    def _get_packed_qkv(self) -> torch.Tensor:
        key = (
            self.w_q.data_ptr(),
            self.w_k.data_ptr(),
            self.w_v.data_ptr(),
            self.w_q.dtype,
            self.w_q.device,
        )
        if self._packed_qkv is None or self._packed_qkv_key != key:
            self._packed_qkv = torch.cat([self.w_q, self.w_k, self.w_v], dim=1).contiguous()
            self._packed_qkv_key = key
        return self._packed_qkv

    def enable_fp8_w8a16(self) -> None:
        w_qkv = self._get_packed_qkv()
        self._fp8_weights = {
            "qkv": _quantize_weight_w8a16(w_qkv),
            "o": _quantize_weight_w8a16(self.w_o),
        }

    def disable_fp8_w8a16(self) -> None:
        self._fp8_weights = None

    @torch.no_grad()
    def forward(
        self,
        x_2d: torch.Tensor,
        batch_size: int,
        seq_len: int,
        kv_cache: StaticKVCache | None,
        layer_idx: int,
        pos: int,
        *,
        backend: str = "torch",
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_q = self.cfg.num_attention_heads
        h_kv = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        d = self.cfg.hidden_size
        kv_d = h_kv * hd

        if backend == "triton":
            use_fp8 = self._fp8_weights is not None and x_2d.shape[0] <= 16
            if use_fp8:
                w_qkv, s_qkv = self._fp8_weights["qkv"]  # type: ignore[index]
                w_o, s_o = self._fp8_weights["o"]  # type: ignore[index]
            else:
                w_qkv, s_qkv = self._get_packed_qkv(), None
                w_o, s_o = self.w_o, None

            qkv = _linear(x_2d, w_qkv, backend="triton", scale_b=s_qkv)
            q = qkv[:, :d].view(batch_size, seq_len, h_q, hd).transpose(1, 2)
            k = qkv[:, d : d + kv_d].view(batch_size, seq_len, h_kv, hd).transpose(1, 2)
            v = qkv[:, d + kv_d :].view(batch_size, seq_len, h_kv, hd).transpose(1, 2)

            if kv_cache is not None:
                end = pos + seq_len
                if end > kv_cache.max_seq_len:
                    raise ValueError(f"KV cache overflow: {end} > {kv_cache.max_seq_len}")
                if self.use_modern_llm_ops:
                    q = rope_and_cache_update(
                        q,
                        k,
                        v,
                        kv_cache.k[layer_idx],
                        kv_cache.v[layer_idx],
                        self.rope_cos,
                        self.rope_sin,
                        pos,
                        apply_rope=True,
                        backend="triton",
                    )
                else:
                    if k.is_cuda:
                        from ..kernels.rope import kv_cache_update

                        kv_cache_update(k, v, kv_cache.k[layer_idx], kv_cache.v[layer_idx], pos)
                    else:
                        kv_cache.k[layer_idx][:, :, pos:end, :].copy_(k)
                        kv_cache.v[layer_idx][:, :, pos:end, :].copy_(v)
                k_full = kv_cache.k[layer_idx][:, :, :end, :]
                v_full = kv_cache.v[layer_idx][:, :, :end, :]
            else:
                if self.use_modern_llm_ops:
                    cos = self.rope_cos[pos : pos + seq_len]
                    sin = self.rope_sin[pos : pos + seq_len]
                    q = _apply_rope(q, cos, sin, backend="triton")
                    k = _apply_rope(k, cos, sin, backend="triton")
                k_full, v_full = k, v

            attn_out = gqa_attention(
                q, k_full, v_full, causal=(seq_len > 1), backend="triton", out_layout="bnhd"
            )
            # Zero-copy view because out_layout="bnhd" wrote directly in [B, N, H, D].
            attn_2d = attn_out.transpose(1, 2).reshape(batch_size * seq_len, d)
            return _linear(attn_2d, w_o, backend="triton", residual=residual, scale_b=s_o)

        q = _linear(x_2d, self.w_q, backend=backend).view(batch_size, seq_len, h_q, hd).transpose(1, 2)
        k = _linear(x_2d, self.w_k, backend=backend).view(batch_size, seq_len, h_kv, hd).transpose(1, 2)
        v = _linear(x_2d, self.w_v, backend=backend).view(batch_size, seq_len, h_kv, hd).transpose(1, 2)

        if self.use_modern_llm_ops:
            cos = self.rope_cos[pos : pos + seq_len]
            sin = self.rope_sin[pos : pos + seq_len]
            q = _apply_rope(q, cos, sin, backend=backend)
            k = _apply_rope(k, cos, sin, backend=backend)

        if kv_cache is not None:
            k_full, v_full = kv_cache.update(layer_idx, k, v, pos)
        else:
            k_full, v_full = k, v

        causal = seq_len > 1
        if backend == "triton_op":
            from .. import triton_ops  # noqa: F401

            attn_out = torch.ops.triton_ops_lab.gqa_attention(q, k_full, v_full, causal)
        else:
            attn_out = gqa_attention(q, k_full, v_full, causal=causal, backend=backend)
        attn_2d = attn_out.transpose(1, 2).contiguous().view(batch_size * seq_len, d)
        return _linear(attn_2d, self.w_o, backend=backend, residual=residual)


class GQATransformerBlock(nn.Module):
    def __init__(self, cfg: GQAConfig, *, use_modern_llm_ops: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_modern_llm_ops = use_modern_llm_ops
        self.attn = GQAAttention(cfg, use_modern_llm_ops=use_modern_llm_ops)
        d = cfg.hidden_size
        inter = cfg.intermediate_size
        scale = 1.0 / math.sqrt(d)
        self.register_buffer("w_up", torch.randn(d, inter) * scale)
        self.register_buffer("b_up", torch.randn(inter) * 0.01)
        self.register_buffer("w_down", torch.randn(inter, d) * (1.0 / math.sqrt(inter)))
        if use_modern_llm_ops:
            self.register_buffer("w_gate", torch.randn(d, inter) * scale)
            self.register_buffer("norm1_w", torch.ones(d))
            self.register_buffer("norm2_w", torch.ones(d))
        self._packed_gu_key: tuple | None = None
        self._packed_gu: torch.Tensor | None = None
        self._fp8_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None

    def _get_packed_gate_up(self) -> torch.Tensor:
        key = (self.w_gate.data_ptr(), self.w_up.data_ptr(), self.w_up.dtype, self.w_up.device)
        if self._packed_gu is None or self._packed_gu_key != key:
            self._packed_gu = torch.cat([self.w_gate, self.w_up], dim=1).contiguous()
            self._packed_gu_key = key
        return self._packed_gu

    def enable_fp8_w8a16(self) -> None:
        self.attn.enable_fp8_w8a16()
        self._fp8_weights = {"down": _quantize_weight_w8a16(self.w_down)}
        if self.use_modern_llm_ops:
            self._fp8_weights["gate_up"] = _quantize_weight_w8a16(self._get_packed_gate_up())
        else:
            self._fp8_weights["up"] = _quantize_weight_w8a16(self.w_up)

    def disable_fp8_w8a16(self) -> None:
        self.attn.disable_fp8_w8a16()
        self._fp8_weights = None

    @torch.no_grad()
    def forward(
        self,
        x_2d: torch.Tensor,
        batch_size: int,
        seq_len: int,
        kv_cache: StaticKVCache | None,
        layer_idx: int,
        pos: int,
        *,
        backend: str = "torch",
        pre_normed: torch.Tensor | None = None,
        return_split_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        w1 = self.norm1_w if self.use_modern_llm_ops else None
        w2 = self.norm2_w if self.use_modern_llm_ops else None

        if backend == "triton":
            h = (
                pre_normed
                if pre_normed is not None
                else _norm(x_2d, self.cfg.eps, backend="triton", use_rmsnorm=self.use_modern_llm_ops, weight=w1)
            )
            o_out = self.attn(h, batch_size, seq_len, kv_cache, layer_idx, pos, backend="triton", residual=None)
            h2, x1 = _residual_norm(
                o_out, x_2d, self.cfg.eps, backend="triton", use_rmsnorm=self.use_modern_llm_ops, weight=w2
            )
            use_fp8 = self._fp8_weights is not None and h2.shape[0] <= 16
            if self.use_modern_llm_ops:
                if use_fp8:
                    w_gu, s_gu = self._fp8_weights["gate_up"]  # type: ignore[index]
                else:
                    w_gu, s_gu = self._get_packed_gate_up(), None
                if h2.shape[0] == 1:
                    ffn = gemv_swiglu(h2, w_gu, scale_gu=s_gu, backend="triton")
                else:
                    gu = _linear(h2, w_gu, backend="triton", scale_b=s_gu)
                    ffn = swiglu_packed(gu, backend="triton")
            else:
                if use_fp8:
                    w_up, s_up = self._fp8_weights["up"]  # type: ignore[index]
                else:
                    w_up, s_up = self.w_up, None
                ffn = _linear(
                    h2, w_up, bias=self.b_up, activation="gelu", backend="triton", scale_b=s_up
                )
            if use_fp8:
                w_down, s_down = self._fp8_weights["down"]  # type: ignore[index]
            else:
                w_down, s_down = self.w_down, None
            if return_split_residual:
                return _linear(ffn, w_down, backend="triton", residual=None, scale_b=s_down), x1
            return _linear(ffn, w_down, backend="triton", residual=x1, scale_b=s_down)

        h = _norm(x_2d, self.cfg.eps, backend=backend, use_rmsnorm=self.use_modern_llm_ops, weight=w1)
        x1 = self.attn(h, batch_size, seq_len, kv_cache, layer_idx, pos, backend=backend, residual=x_2d)
        h2 = _norm(x1, self.cfg.eps, backend=backend, use_rmsnorm=self.use_modern_llm_ops, weight=w2)
        if self.use_modern_llm_ops:
            gate = _linear(h2, self.w_gate, backend=backend)
            up = _linear(h2, self.w_up, backend=backend)
            ffn = _apply_swiglu(gate, up, backend=backend)
            return _linear(ffn, self.w_down, backend=backend, residual=x1)
        if backend == "triton_op":
            from .. import triton_ops  # noqa: F401

            up = torch.ops.triton_ops_lab.matmul(h2, self.w_up, self.b_up, None, "gelu")
        else:
            up = F.gelu(torch.mm(h2, self.w_up) + self.b_up, approximate="tanh")
        return _linear(up, self.w_down, backend=backend, residual=x1)


class GQALM(nn.Module):
    """Multi-layer GQA Transformer stack for Prefill TTFT, Decode TPOT & Fused LM Head ablation."""

    def __init__(
        self,
        cfg: GQAConfig,
        *,
        use_modern_llm_ops: bool = False,
        vocab_size: int | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_modern_llm_ops = use_modern_llm_ops
        self.layers = nn.ModuleList(
            [
                GQATransformerBlock(cfg, use_modern_llm_ops=use_modern_llm_ops)
                for _ in range(cfg.num_hidden_layers)
            ]
        )
        if use_modern_llm_ops:
            self.register_buffer("final_norm_w", torch.ones(cfg.hidden_size))
        eff_vocab = vocab_size if vocab_size is not None else cfg.vocab_size
        self.vocab_size = eff_vocab
        if eff_vocab > 0:
            self.register_buffer(
                "lm_head_weight",
                torch.randn(eff_vocab, cfg.hidden_size) * (1.0 / math.sqrt(cfg.hidden_size)),
            )
        self._cpp_decode_cache: dict[tuple, Any] = {}
        self._cpp_prefill_cache: dict[tuple, Any] = {}

    def enable_fp8_w8a16(self) -> None:
        """Quantize all linear projection weights to float8_e4m3fn for W8A16 decode."""
        for layer in self.layers:
            layer.enable_fp8_w8a16()  # type: ignore[operator]
        self._cpp_decode_cache.clear()
        self._cpp_prefill_cache.clear()

    def disable_fp8_w8a16(self) -> None:
        """Restore exact FP16/BF16 linear weights."""
        for layer in self.layers:
            layer.disable_fp8_w8a16()  # type: ignore[operator]
        self._cpp_decode_cache.clear()
        self._cpp_prefill_cache.clear()

    def make_cache(
        self, batch_size: int, *, device: torch.device | str, dtype: torch.dtype
    ) -> StaticKVCache:
        return StaticKVCache(
            self.cfg.num_hidden_layers,
            batch_size,
            self.cfg.num_key_value_heads,
            self.cfg.max_seq_len,
            self.cfg.head_dim,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        kv_cache: StaticKVCache | None = None,
        pos: int = 0,
        *,
        backend: str = "torch",
    ) -> torch.Tensor:
        b, n, d = x.shape
        if (
            backend == "triton"
            and b == 1
            and n == 1
            and kv_cache is not None
            and len(self.layers) > 0
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and "TRITON_LAB_CAPTURE_DIR" not in os.environ
            and os.environ.get("TRITON_LAB_DISABLE_CPP_FAST_DISPATCH") != "1"
        ):
            from ..kernels.cpp_launcher import is_available as _cpp_avail

            if _cpp_avail():
                cache_key = (
                    kv_cache.k[0].data_ptr(),
                    kv_cache.v[0].data_ptr(),
                    kv_cache.max_seq_len,
                    x.dtype,
                    self.layers[0].attn._fp8_weights is not None,
                    self.layers[0].attn.w_q.data_ptr(),
                )
                runner = self._cpp_decode_cache.get(cache_key)
                if runner is None:
                    is_cap = (
                        hasattr(torch.cuda, "is_current_stream_capturing")
                        and torch.cuda.is_current_stream_capturing()
                    )
                    if not is_cap:
                        if len(self._cpp_decode_cache) >= 4:
                            self._cpp_decode_cache.clear()
                        runner = prepare_gqa_lm_decode_cpp(self, kv_cache)
                        self._cpp_decode_cache[cache_key] = runner
                if runner is not None:
                    return runner(x, pos).clone()
        if (
            backend == "triton"
            and b == 1
            and n >= 64
            and pos == 0
            and kv_cache is not None
            and len(self.layers) > 0
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and "TRITON_LAB_CAPTURE_DIR" not in os.environ
            and os.environ.get("TRITON_LAB_DISABLE_CPP_FAST_DISPATCH") != "1"
            and os.environ.get("TRITON_LAB_DISABLE_CPP_PREFILL") != "1"
        ):
            from ..kernels.cpp_launcher import is_available as _cpp_avail

            if _cpp_avail():
                pc_key = (
                    n,
                    kv_cache.k[0].data_ptr(),
                    kv_cache.v[0].data_ptr(),
                    kv_cache.max_seq_len,
                    x.dtype,
                    self.layers[0].attn.w_q.data_ptr(),
                )
                p_runner = self._cpp_prefill_cache.get(pc_key)
                if p_runner is None:
                    is_cap = (
                        hasattr(torch.cuda, "is_current_stream_capturing")
                        and torch.cuda.is_current_stream_capturing()
                    )
                    if not is_cap:
                        if len(self._cpp_prefill_cache) >= 2:
                            self._cpp_prefill_cache.clear()
                        p_runner = prepare_gqa_lm_prefill_cpp(self, kv_cache, n)
                        self._cpp_prefill_cache[pc_key] = p_runner
                if p_runner is not None:
                    return p_runner(x).clone()
        h = x.view(b * n, d)
        w_f = self.final_norm_w if self.use_modern_llm_ops else None

        if backend == "triton" and len(self.layers) > 0:
            # Chain Residual+Norm seamlessly across all layer boundaries + final norm.
            down_out: torch.Tensor | None = None
            res: torch.Tensor = h
            pre_normed: torch.Tensor | None = None
            for idx, layer in enumerate(self.layers):
                if down_out is not None:
                    w1 = layer.norm1_w if self.use_modern_llm_ops else None
                    pre_normed, res = _residual_norm(
                        down_out,
                        res,
                        self.cfg.eps,
                        backend="triton",
                        use_rmsnorm=self.use_modern_llm_ops,
                        weight=w1,
                    )
                down_out, res = layer(
                    res,
                    b,
                    n,
                    kv_cache,
                    idx,
                    pos,
                    backend="triton",
                    pre_normed=pre_normed,
                    return_split_residual=True,
                )
            assert down_out is not None
            final_y, _ = _residual_norm(
                down_out,
                res,
                self.cfg.eps,
                backend="triton",
                use_rmsnorm=self.use_modern_llm_ops,
                weight=w_f,
            )
            return final_y.view(b, n, d)

        for idx, layer in enumerate(self.layers):
            h = layer(h, b, n, kv_cache, idx, pos, backend=backend)
        return _norm(h, self.cfg.eps, backend=backend, use_rmsnorm=self.use_modern_llm_ops, weight=w_f).view(
            b, n, d
        )

    @torch.no_grad()
    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        *,
        backend: str = "torch",
        chunk_size: int = 256,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        if self.vocab_size <= 0:
            raise ValueError("compute_loss requires vocab_size > 0 on GQALM")
        hidden = self.forward(x, backend=backend).reshape(-1, self.cfg.hidden_size)
        tgt = targets.reshape(-1)
        if backend == "triton_op":
            from .. import triton_ops  # noqa: F401

            return torch.ops.triton_ops_lab.fused_linear_ce(
                hidden, self.lm_head_weight, tgt, None, ignore_index, chunk_size
            )
        return fused_linear_cross_entropy(
            hidden,
            self.lm_head_weight,
            tgt,
            ignore_index=ignore_index,
            chunk_size=chunk_size,
            backend=backend,
        )


class DeepSeekMLAAttention(nn.Module):
    """Absorbed DeepSeek-style MLA module with packed Q/KV projections, zero-copy BNHD, & optional W8A16."""

    def __init__(self, cfg: DeepSeekMLAConfig, *, use_modern_llm_ops: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_modern_llm_ops = use_modern_llm_ops
        d = cfg.hidden_size
        h = cfg.num_attention_heads
        dc = cfg.kv_lora_rank
        dr = cfg.qk_rope_head_dim
        scale = 1.0 / math.sqrt(d)
        self.register_buffer("w_q_nope", torch.randn(d, h * dc) * scale)
        self.register_buffer("w_q_rope", torch.randn(d, h * dr) * scale)
        self.register_buffer("w_kv_latent", torch.randn(d, dc) * scale)
        self.register_buffer("w_k_rope", torch.randn(d, dr) * scale)
        self.register_buffer("w_o", torch.randn(h * dc, d) * (1.0 / math.sqrt(h * dc)))
        if use_modern_llm_ops:
            cos, sin = _make_rope_tables(cfg.max_seq_len, dr)
            self.register_buffer("rope_cos", cos)
            self.register_buffer("rope_sin", sin)
        self._packed_key: tuple | None = None
        self._packed_q_all: torch.Tensor | None = None
        self._packed_kv_all: torch.Tensor | None = None
        self._fp8_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None

    def _get_packed_proj(self) -> tuple[torch.Tensor, torch.Tensor]:
        key = (
            self.w_q_nope.data_ptr(),
            self.w_q_rope.data_ptr(),
            self.w_kv_latent.data_ptr(),
            self.w_k_rope.data_ptr(),
            self.w_q_nope.dtype,
            self.w_q_nope.device,
        )
        if self._packed_q_all is None or self._packed_kv_all is None or self._packed_key != key:
            self._packed_q_all = torch.cat([self.w_q_nope, self.w_q_rope], dim=1).contiguous()
            self._packed_kv_all = torch.cat([self.w_kv_latent, self.w_k_rope], dim=1).contiguous()
            self._packed_key = key
        return self._packed_q_all, self._packed_kv_all

    def enable_fp8_w8a16(self) -> None:
        w_q_all, w_kv_all = self._get_packed_proj()
        self._fp8_weights = {
            "q_all": _quantize_weight_w8a16(w_q_all),
            "kv_all": _quantize_weight_w8a16(w_kv_all),
            "o": _quantize_weight_w8a16(self.w_o),
        }

    def disable_fp8_w8a16(self) -> None:
        self._fp8_weights = None

    @torch.no_grad()
    def forward(
        self,
        x_2d: torch.Tensor,
        batch_size: int,
        seq_len: int,
        kv_cache: CompressedMLAKVCache | None,
        layer_idx: int,
        pos: int,
        *,
        backend: str = "torch",
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.cfg.num_attention_heads
        dc = self.cfg.kv_lora_rank
        dr = self.cfg.qk_rope_head_dim

        if backend == "triton":
            use_fp8 = self._fp8_weights is not None and x_2d.shape[0] <= 16
            if use_fp8:
                w_qa, s_qa = self._fp8_weights["q_all"]  # type: ignore[index]
                w_kva, s_kva = self._fp8_weights["kv_all"]  # type: ignore[index]
                w_o, s_o = self._fp8_weights["o"]  # type: ignore[index]
            else:
                w_qa, w_kva = self._get_packed_proj()
                s_qa = s_kva = s_o = None
                w_o = self.w_o

            q_all = _linear(x_2d, w_qa, backend="triton", scale_b=s_qa)
            kv_all = _linear(x_2d, w_kva, backend="triton", scale_b=s_kva)
            q_nope = q_all[:, : h * dc].view(batch_size, seq_len, h, dc).transpose(1, 2)
            q_rope = q_all[:, h * dc :].view(batch_size, seq_len, h, dr).transpose(1, 2)
            c_kv = kv_all[:, :dc].view(batch_size, seq_len, dc)
            k_r = kv_all[:, dc:].view(batch_size, seq_len, dr)

            if self.use_modern_llm_ops:
                cos = self.rope_cos[pos : pos + seq_len]
                sin = self.rope_sin[pos : pos + seq_len]
                q_rope = _apply_rope(q_rope, cos, sin, backend="triton")
                k_r = _apply_rope(k_r.unsqueeze(1), cos, sin, backend="triton").squeeze(1)

            if kv_cache is not None:
                c_kv_full, k_r_full = kv_cache.update(layer_idx, c_kv, k_r, pos)
            else:
                c_kv_full, k_r_full = c_kv, k_r

            attn_out = mla_attention(
                q_nope,
                q_rope,
                c_kv_full,
                k_r_full,
                causal=(seq_len > 1),
                backend="triton",
                out_layout="bnhd",
            )
            attn_2d = attn_out.transpose(1, 2).reshape(batch_size * seq_len, h * dc)
            return _linear(attn_2d, w_o, backend="triton", residual=residual, scale_b=s_o)

        q_nope = _linear(x_2d, self.w_q_nope, backend=backend).view(batch_size, seq_len, h, dc).transpose(1, 2)
        q_rope = _linear(x_2d, self.w_q_rope, backend=backend).view(batch_size, seq_len, h, dr).transpose(1, 2)
        c_kv = _linear(x_2d, self.w_kv_latent, backend=backend).view(batch_size, seq_len, dc)
        k_r = _linear(x_2d, self.w_k_rope, backend=backend).view(batch_size, seq_len, dr)

        if self.use_modern_llm_ops:
            cos = self.rope_cos[pos : pos + seq_len]
            sin = self.rope_sin[pos : pos + seq_len]
            q_rope = _apply_rope(q_rope, cos, sin, backend=backend)
            k_r = _apply_rope(k_r.unsqueeze(1), cos, sin, backend=backend).squeeze(1)

        if kv_cache is not None:
            c_kv_full, k_r_full = kv_cache.update(layer_idx, c_kv, k_r, pos)
        else:
            c_kv_full, k_r_full = c_kv, k_r

        causal = seq_len > 1
        if backend == "triton_op":
            from .. import triton_ops  # noqa: F401

            attn_out = torch.ops.triton_ops_lab.mla_attention(
                q_nope, q_rope, c_kv_full, k_r_full, causal
            )
        else:
            attn_out = mla_attention(
                q_nope, q_rope, c_kv_full, k_r_full, causal=causal, backend=backend
            )
        attn_2d = attn_out.transpose(1, 2).contiguous().view(batch_size * seq_len, h * dc)
        return _linear(attn_2d, self.w_o, backend=backend, residual=residual)


class DeepSeekMLABlock(nn.Module):
    def __init__(self, cfg: DeepSeekMLAConfig, *, use_modern_llm_ops: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_modern_llm_ops = use_modern_llm_ops
        self.attn = DeepSeekMLAAttention(cfg, use_modern_llm_ops=use_modern_llm_ops)
        d = cfg.hidden_size
        inter = cfg.intermediate_size
        scale = 1.0 / math.sqrt(d)
        self.register_buffer("w_up", torch.randn(d, inter) * scale)
        self.register_buffer("b_up", torch.randn(inter) * 0.01)
        self.register_buffer("w_down", torch.randn(inter, d) * (1.0 / math.sqrt(inter)))
        if use_modern_llm_ops:
            self.register_buffer("w_gate", torch.randn(d, inter) * scale)
            self.register_buffer("norm1_w", torch.ones(d))
            self.register_buffer("norm2_w", torch.ones(d))
        self._packed_gu_key: tuple | None = None
        self._packed_gu: torch.Tensor | None = None
        self._fp8_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None

    def _get_packed_gate_up(self) -> torch.Tensor:
        key = (self.w_gate.data_ptr(), self.w_up.data_ptr(), self.w_up.dtype, self.w_up.device)
        if self._packed_gu is None or self._packed_gu_key != key:
            self._packed_gu = torch.cat([self.w_gate, self.w_up], dim=1).contiguous()
            self._packed_gu_key = key
        return self._packed_gu

    def enable_fp8_w8a16(self) -> None:
        self.attn.enable_fp8_w8a16()
        self._fp8_weights = {"down": _quantize_weight_w8a16(self.w_down)}
        if self.use_modern_llm_ops:
            self._fp8_weights["gate_up"] = _quantize_weight_w8a16(self._get_packed_gate_up())
        else:
            self._fp8_weights["up"] = _quantize_weight_w8a16(self.w_up)

    def disable_fp8_w8a16(self) -> None:
        self.attn.disable_fp8_w8a16()
        self._fp8_weights = None

    @torch.no_grad()
    def forward(
        self,
        x_2d: torch.Tensor,
        batch_size: int,
        seq_len: int,
        kv_cache: CompressedMLAKVCache | None,
        layer_idx: int,
        pos: int,
        *,
        backend: str = "torch",
        pre_normed: torch.Tensor | None = None,
        return_split_residual: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        w1 = self.norm1_w if self.use_modern_llm_ops else None
        w2 = self.norm2_w if self.use_modern_llm_ops else None

        if backend == "triton":
            h = (
                pre_normed
                if pre_normed is not None
                else _norm(x_2d, self.cfg.eps, backend="triton", use_rmsnorm=self.use_modern_llm_ops, weight=w1)
            )
            o_out = self.attn(h, batch_size, seq_len, kv_cache, layer_idx, pos, backend="triton", residual=None)
            h2, x1 = _residual_norm(
                o_out, x_2d, self.cfg.eps, backend="triton", use_rmsnorm=self.use_modern_llm_ops, weight=w2
            )
            use_fp8 = self._fp8_weights is not None and h2.shape[0] <= 16
            if self.use_modern_llm_ops:
                if use_fp8:
                    w_gu, s_gu = self._fp8_weights["gate_up"]  # type: ignore[index]
                else:
                    w_gu, s_gu = self._get_packed_gate_up(), None
                if h2.shape[0] == 1:
                    ffn = gemv_swiglu(h2, w_gu, scale_gu=s_gu, backend="triton")
                else:
                    gu = _linear(h2, w_gu, backend="triton", scale_b=s_gu)
                    ffn = swiglu_packed(gu, backend="triton")
            else:
                if use_fp8:
                    w_up, s_up = self._fp8_weights["up"]  # type: ignore[index]
                else:
                    w_up, s_up = self.w_up, None
                ffn = _linear(
                    h2, w_up, bias=self.b_up, activation="gelu", backend="triton", scale_b=s_up
                )
            if use_fp8:
                w_down, s_down = self._fp8_weights["down"]  # type: ignore[index]
            else:
                w_down, s_down = self.w_down, None
            if return_split_residual:
                return _linear(ffn, w_down, backend="triton", residual=None, scale_b=s_down), x1
            return _linear(ffn, w_down, backend="triton", residual=x1, scale_b=s_down)

        h = _norm(x_2d, self.cfg.eps, backend=backend, use_rmsnorm=self.use_modern_llm_ops, weight=w1)
        x1 = self.attn(h, batch_size, seq_len, kv_cache, layer_idx, pos, backend=backend, residual=x_2d)
        h2 = _norm(x1, self.cfg.eps, backend=backend, use_rmsnorm=self.use_modern_llm_ops, weight=w2)
        if self.use_modern_llm_ops:
            gate = _linear(h2, self.w_gate, backend=backend)
            up = _linear(h2, self.w_up, backend=backend)
            ffn = _apply_swiglu(gate, up, backend=backend)
            return _linear(ffn, self.w_down, backend=backend, residual=x1)
        if backend == "triton_op":
            from .. import triton_ops  # noqa: F401

            up = torch.ops.triton_ops_lab.matmul(h2, self.w_up, self.b_up, None, "gelu")
        else:
            up = F.gelu(torch.mm(h2, self.w_up) + self.b_up, approximate="tanh")
        return _linear(up, self.w_down, backend=backend, residual=x1)


class DeepSeekMLALM(nn.Module):
    """Multi-layer DeepSeek-MLA stack with compressed-KV cache and optional modern LLM fused ops."""

    def __init__(
        self,
        cfg: DeepSeekMLAConfig,
        *,
        use_modern_llm_ops: bool = False,
        vocab_size: int | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_modern_llm_ops = use_modern_llm_ops
        self.layers = nn.ModuleList(
            [
                DeepSeekMLABlock(cfg, use_modern_llm_ops=use_modern_llm_ops)
                for _ in range(cfg.num_hidden_layers)
            ]
        )
        if use_modern_llm_ops:
            self.register_buffer("final_norm_w", torch.ones(cfg.hidden_size))
        eff_vocab = vocab_size if vocab_size is not None else cfg.vocab_size
        self.vocab_size = eff_vocab
        if eff_vocab > 0:
            self.register_buffer(
                "lm_head_weight",
                torch.randn(eff_vocab, cfg.hidden_size) * (1.0 / math.sqrt(cfg.hidden_size)),
            )
        self._cpp_decode_cache: dict[tuple, Any] = {}
        self._cpp_prefill_cache: dict[tuple, Any] = {}

    def enable_fp8_w8a16(self) -> None:
        """Quantize all linear projection weights to float8_e4m3fn for W8A16 decode."""
        for layer in self.layers:
            layer.enable_fp8_w8a16()  # type: ignore[operator]
        self._cpp_decode_cache.clear()
        self._cpp_prefill_cache.clear()

    def disable_fp8_w8a16(self) -> None:
        """Restore exact FP16/BF16 linear weights."""
        for layer in self.layers:
            layer.disable_fp8_w8a16()  # type: ignore[operator]
        self._cpp_decode_cache.clear()
        self._cpp_prefill_cache.clear()

    def make_cache(
        self, batch_size: int, *, device: torch.device | str, dtype: torch.dtype
    ) -> CompressedMLAKVCache:
        return CompressedMLAKVCache(
            self.cfg.num_hidden_layers,
            batch_size,
            self.cfg.max_seq_len,
            self.cfg.kv_lora_rank,
            self.cfg.qk_rope_head_dim,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        kv_cache: CompressedMLAKVCache | None = None,
        pos: int = 0,
        *,
        backend: str = "torch",
    ) -> torch.Tensor:
        b, n, d = x.shape
        if (
            backend == "triton"
            and b == 1
            and n == 1
            and kv_cache is not None
            and len(self.layers) > 0
            and x.is_cuda
            and x.dtype in (torch.float16, torch.bfloat16)
            and "TRITON_LAB_CAPTURE_DIR" not in os.environ
            and os.environ.get("TRITON_LAB_DISABLE_CPP_FAST_DISPATCH") != "1"
        ):
            from ..kernels.cpp_launcher import is_available as _cpp_avail

            if _cpp_avail():
                cache_key = (
                    kv_cache.kv_latent[0].data_ptr(),
                    kv_cache.k_rope[0].data_ptr(),
                    kv_cache.max_seq_len,
                    x.dtype,
                    self.layers[0].attn._fp8_weights is not None,
                    self.layers[0].attn.w_q_nope.data_ptr(),
                )
                runner = self._cpp_decode_cache.get(cache_key)
                if runner is None:
                    is_cap = (
                        hasattr(torch.cuda, "is_current_stream_capturing")
                        and torch.cuda.is_current_stream_capturing()
                    )
                    if not is_cap:
                        if len(self._cpp_decode_cache) >= 4:
                            self._cpp_decode_cache.clear()
                        runner = prepare_mla_lm_decode_cpp(self, kv_cache)
                        self._cpp_decode_cache[cache_key] = runner
                if runner is not None:
                    return runner(x, pos).clone()
        h = x.view(b * n, d)
        w_f = self.final_norm_w if self.use_modern_llm_ops else None

        if backend == "triton" and len(self.layers) > 0:
            down_out: torch.Tensor | None = None
            res: torch.Tensor = h
            pre_normed: torch.Tensor | None = None
            for idx, layer in enumerate(self.layers):
                if down_out is not None:
                    w1 = layer.norm1_w if self.use_modern_llm_ops else None
                    pre_normed, res = _residual_norm(
                        down_out,
                        res,
                        self.cfg.eps,
                        backend="triton",
                        use_rmsnorm=self.use_modern_llm_ops,
                        weight=w1,
                    )
                down_out, res = layer(
                    res,
                    b,
                    n,
                    kv_cache,
                    idx,
                    pos,
                    backend="triton",
                    pre_normed=pre_normed,
                    return_split_residual=True,
                )
            assert down_out is not None
            final_y, _ = _residual_norm(
                down_out,
                res,
                self.cfg.eps,
                backend="triton",
                use_rmsnorm=self.use_modern_llm_ops,
                weight=w_f,
            )
            return final_y.view(b, n, d)

        for idx, layer in enumerate(self.layers):
            h = layer(h, b, n, kv_cache, idx, pos, backend=backend)
        return _norm(h, self.cfg.eps, backend=backend, use_rmsnorm=self.use_modern_llm_ops, weight=w_f).view(
            b, n, d
        )

    @torch.no_grad()
    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        *,
        backend: str = "torch",
        chunk_size: int = 256,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        if self.vocab_size <= 0:
            raise ValueError("compute_loss requires vocab_size > 0 on DeepSeekMLALM")
        hidden = self.forward(x, backend=backend).reshape(-1, self.cfg.hidden_size)
        tgt = targets.reshape(-1)
        if backend == "triton_op":
            from .. import triton_ops  # noqa: F401

            return torch.ops.triton_ops_lab.fused_linear_ce(
                hidden, self.lm_head_weight, tgt, None, ignore_index, chunk_size
            )
        return fused_linear_cross_entropy(
            hidden,
            self.lm_head_weight,
            tgt,
            ignore_index=ignore_index,
            chunk_size=chunk_size,
            backend=backend,
        )


def prepare_gqa_lm_decode_cpp(
    model: GQALM,
    kv_cache: StaticKVCache,
    *,
    num_splits: int = 16,
):
    """Compile an entire multi-layer ``GQALM`` B=1 decode step into ONE C++ ``CubinSequence``.

    Executes ALL layers (e.g. 24 layers of Qwen2.5-0.5B: ~170 kernels) in a single C++ call
    with in-place dynamic ``(pos, seq_len)`` slot updates and zero Python loop overhead.
    Supports both FP16/BF16 weights and W8A16 FP8 quantized weights (``model.enable_fp8_w8a16()``).
    """
    import triton

    from ..kernels.cpp_launcher import ensure_extension, wrap_compiled_with_cpp
    from ..kernels.gemv import bind_gemv_m1_fixed_out, bind_gemv_swiglu_m1_fixed_out
    from ..kernels.gqa import LOG2E, _gqa_decode_grouped_stage1
    from ..kernels.launch import bind_compiled_kernel, has_approx_fdiv, runtime_arg_indices
    from ..kernels.layernorm import bind_layernorm_fixed_out, bind_residual_layernorm_fixed_out
    from ..kernels.rmsnorm import bind_residual_rmsnorm_fixed_out, bind_rmsnorm_fixed_out
    from ..kernels.rope import bind_rope_and_cache_fixed_out
    from ..kernels.serving_attention import _decode_splitkv_reduce

    ext = ensure_extension()
    cfg = model.cfg
    d = cfg.hidden_size
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    kv_d = h_kv * hd
    inter = cfg.intermediate_size
    group_size = h_q // h_kv
    device = kv_cache.k[0].device
    dtype = kv_cache.k[0].dtype

    # Shared decode scratch tensors (reused across all layers -> minimal VRAM footprint).
    x_in = torch.empty((1, d), device=device, dtype=dtype)
    res_buf = torch.empty((1, d), device=device, dtype=dtype)
    h_buf = torch.empty((1, d), device=device, dtype=dtype)
    qkv_buf = torch.empty((1, d + 2 * kv_d), device=device, dtype=dtype)
    q_rot_buf = torch.empty((1, h_q, 1, hd), device=device, dtype=dtype)
    attn_bnhd = torch.empty((1, 1, h_q, hd), device=device, dtype=dtype)
    attn_out_3d = attn_bnhd.view(1, h_q, hd)
    attn_2d = attn_bnhd.view(1, d)
    o_buf = torch.empty((1, d), device=device, dtype=dtype)
    x1_buf = torch.empty((1, d), device=device, dtype=dtype)
    h2_buf = torch.empty((1, d), device=device, dtype=dtype)
    ffn_buf = torch.empty((1, inter), device=device, dtype=dtype)
    down_buf = torch.empty((1, d), device=device, dtype=dtype)
    final_out = torch.empty((1, d), device=device, dtype=dtype)

    q_view = qkv_buf[:, :d].view(1, 1, h_q, hd).transpose(1, 2)
    k_view = qkv_buf[:, d : d + kv_d].view(1, 1, h_kv, hd).transpose(1, 2)
    v_view = qkv_buf[:, d + kv_d :].view(1, 1, h_kv, hd).transpose(1, 2)

    ns = max(1, min(int(num_splits), 32))
    write_direct = ns == 1
    o_part = torch.empty((h_q, ns, hd), device=device, dtype=torch.float32)
    lse_part = torch.empty((h_q, ns), device=device, dtype=torch.float32)

    # Non-divisible-by-16 warmup pos/n_kv guarantees dynamic runtime slots work for ANY pos!
    warmup_pos = min(max(3, kv_cache.max_seq_len - 2), 513)
    if warmup_pos % 16 == 0:
        warmup_pos -= 1
    warmup_nkv = warmup_pos + 1
    if warmup_nkv % 16 == 0:
        warmup_nkv += 1

    bn_attn = 32
    h_tile = 16
    num_h_tiles = (group_size + h_tile - 1) // h_tile
    qk_scale = (1.0 / math.sqrt(hd)) * LOG2E
    approx_fdiv = has_approx_fdiv()
    split_pad = triton.next_power_of_2(ns)

    cpp_wraps = []
    keepalive: list[Any] = [
        x_in,
        res_buf,
        h_buf,
        qkv_buf,
        q_rot_buf,
        attn_bnhd,
        o_buf,
        x1_buf,
        h2_buf,
        ffn_buf,
        down_buf,
        final_out,
        o_part,
        lse_part,
    ]
    pos_slots: list[tuple[int, int]] = []
    nkv_slots: list[tuple[int, int]] = []
    first_x_slots: list[tuple[int, int]] = []

    def _add(py_k):
        w = wrap_compiled_with_cpp(py_k)
        idx = len(cpp_wraps)
        cpp_wraps.append(w)
        return idx, py_k

    for layer_idx, layer in enumerate(model.layers):
        attn = layer.attn
        w1 = layer.norm1_w if model.use_modern_llm_ops else None
        w2 = layer.norm2_w if model.use_modern_llm_ops else None

        # 1. Layer entry norm (layer 0 reads x_in; layer i>0 fuses residual+norm from down_buf + x1_buf)
        if layer_idx == 0:
            if model.use_modern_llm_ops:
                k_n1 = bind_rmsnorm_fixed_out(x_in, h_buf, weight=w1, eps=cfg.eps)
            else:
                k_n1 = bind_layernorm_fixed_out(x_in, h_buf, eps=cfg.eps)
            k_idx, pk = _add(k_n1)
            rt = runtime_arg_indices(pk.jit_fn, pk.compiled, len(pk.full_args))
            first_x_slots.append((k_idx, rt.index(0)))
            res_for_attn = x_in
        else:
            if model.use_modern_llm_ops:
                k_n1 = bind_residual_rmsnorm_fixed_out(
                    down_buf, x1_buf, h_buf, res_buf, weight=w1, eps=cfg.eps
                )
            else:
                k_n1 = bind_residual_layernorm_fixed_out(
                    down_buf, x1_buf, h_buf, res_buf, eps=cfg.eps
                )
            _add(k_n1)
            res_for_attn = res_buf

        # 2. Fused QKV GEMV
        if attn._fp8_weights is not None:
            w_qkv, s_qkv = attn._fp8_weights["qkv"]
            w_o, s_o = attn._fp8_weights["o"]
        else:
            w_qkv, s_qkv = attn._get_packed_qkv(), None
            w_o, s_o = attn.w_o, None
        ks_qkv, ka_qkv = bind_gemv_m1_fixed_out(h_buf, w_qkv, qkv_buf, scale_b=s_qkv)
        keepalive.append(ka_qkv)
        for pk in ks_qkv:
            _add(pk)

        # 3. Fused RoPE + Static KV Cache Append (dynamic POS slot!)
        cos_t = attn.rope_cos if model.use_modern_llm_ops else None
        sin_t = attn.rope_sin if model.use_modern_llm_ops else None
        k_rc = bind_rope_and_cache_fixed_out(
            q_view,
            k_view,
            v_view,
            q_rot_buf,
            kv_cache.k[layer_idx],
            kv_cache.v[layer_idx],
            cos_t,
            sin_t,
            warmup_pos,
            apply_rope=model.use_modern_llm_ops,
        )
        rc_idx, pk_rc = _add(k_rc)
        rt_rc = runtime_arg_indices(pk_rc.jit_fn, pk_rc.compiled, len(pk_rc.full_args))
        pos_slots.append((rc_idx, rt_rc.index(8)))  # arg 8 = POS

        # 4. Head-Grouped Tensor Core Split-KV Decode (dynamic N_KV slot!)
        q_3d = q_rot_buf.squeeze(2)
        k_s1 = bind_compiled_kernel(
            _gqa_decode_grouped_stage1,
            (h_kv * num_h_tiles, ns),
            (
                q_3d,
                kv_cache.k[layer_idx],
                kv_cache.v[layer_idx],
                attn_out_3d if write_direct else o_part,
                attn_out_3d if write_direct else lse_part,
                attn_out_3d,
                h_q,
                h_kv,
                warmup_nkv,
                q_3d.stride(0),
                q_3d.stride(1),
                q_3d.stride(2),
                *kv_cache.k[layer_idx].stride(),
                *kv_cache.v[layer_idx].stride(),
                attn_out_3d.stride(0),
                attn_out_3d.stride(1),
                attn_out_3d.stride(2),
                qk_scale,
                group_size,
                h_tile,
                num_h_tiles,
                bn_attn,
                hd,
                ns,
                write_direct,
            ),
            num_warps=4,
            num_stages=2,
            label=f"gqa-lm-l{layer_idx}-attn-s1",
            out_index=None,
        )
        s1_idx, pk_s1 = _add(k_s1)
        rt_s1 = runtime_arg_indices(pk_s1.jit_fn, pk_s1.compiled, len(pk_s1.full_args))
        nkv_slots.append((s1_idx, rt_s1.index(8)))  # arg 8 = N_KV

        if not write_direct:
            k_s2 = bind_compiled_kernel(
                _decode_splitkv_reduce,
                (h_q,),
                (
                    o_part,
                    lse_part,
                    attn_out_3d,
                    h_q,
                    attn_out_3d.stride(0),
                    attn_out_3d.stride(1),
                    attn_out_3d.stride(2),
                    hd,
                    ns,
                    split_pad,
                    approx_fdiv,
                ),
                num_warps=4,
                num_stages=2,
                label=f"gqa-lm-l{layer_idx}-attn-s2",
                out_index=None,
            )
            _add(k_s2)

        # 5. O-proj GEMV -> Fused Residual + Norm2
        ks_o, ka_o = bind_gemv_m1_fixed_out(attn_2d, w_o, o_buf, scale_b=s_o)
        keepalive.append(ka_o)
        for pk in ks_o:
            _add(pk)

        if model.use_modern_llm_ops:
            k_n2 = bind_residual_rmsnorm_fixed_out(
                o_buf, res_for_attn, h2_buf, x1_buf, weight=w2, eps=cfg.eps
            )
        else:
            k_n2 = bind_residual_layernorm_fixed_out(
                o_buf, res_for_attn, h2_buf, x1_buf, eps=cfg.eps
            )
        n2_idx, pk_n2 = _add(k_n2)
        if layer_idx == 0:
            rt_n2 = runtime_arg_indices(pk_n2.jit_fn, pk_n2.compiled, len(pk_n2.full_args))
            first_x_slots.append((n2_idx, rt_n2.index(1)))  # arg 1 = Residual (x_in)

        # 6. FFN (Fused Gate+Up+SwiGLU GEMV or Up+Bias+GELU GEMV) -> Down GEMV
        if model.use_modern_llm_ops:
            if layer._fp8_weights is not None:
                w_gu, s_gu = layer._fp8_weights["gate_up"]
            else:
                w_gu, s_gu = layer._get_packed_gate_up(), None
            ks_ffn, ka_ffn = bind_gemv_swiglu_m1_fixed_out(h2_buf, w_gu, ffn_buf, scale_gu=s_gu)
        else:
            if layer._fp8_weights is not None:
                w_up, s_up = layer._fp8_weights["up"]
            else:
                w_up, s_up = layer.w_up, None
            ks_ffn, ka_ffn = bind_gemv_m1_fixed_out(
                h2_buf, w_up, ffn_buf, bias=layer.b_up, activation="gelu", scale_b=s_up
            )
        keepalive.append(ka_ffn)
        for pk in ks_ffn:
            _add(pk)

        if layer._fp8_weights is not None:
            w_down, s_down = layer._fp8_weights["down"]
        else:
            w_down, s_down = layer.w_down, None
        ks_down, ka_down = bind_gemv_m1_fixed_out(ffn_buf, w_down, down_buf, scale_b=s_down)
        keepalive.append(ka_down)
        for pk in ks_down:
            _add(pk)

    # Final fused Residual + Norm
    w_f = model.final_norm_w if model.use_modern_llm_ops else None
    if model.use_modern_llm_ops:
        k_fin = bind_residual_rmsnorm_fixed_out(
            down_buf, x1_buf, final_out, res_buf, weight=w_f, eps=cfg.eps
        )
    else:
        k_fin = bind_residual_layernorm_fixed_out(
            down_buf, x1_buf, final_out, res_buf, eps=cfg.eps
        )
    _add(k_fin)

    seq = ext.CubinSequence([w.cpp_kernel for w in cpp_wraps])
    keepalive.append(cpp_wraps)
    dev_idx = 0 if device.index is None else int(device.index)
    from ..kernels.cpp_launcher import current_cuda_stream_ptr

    def invoke(token: torch.Tensor, pos: int) -> torch.Tensor:
        tok_2d = token.view(1, d)
        tok_ptr = tok_2d.data_ptr()
        p_int = int(pos)
        nkv_int = p_int + 1
        updates = [(k_i, s_i, tok_ptr) for k_i, s_i in first_x_slots]
        updates.extend((k_i, s_i, p_int) for k_i, s_i in pos_slots)
        updates.extend((k_i, s_i, nkv_int) for k_i, s_i in nkv_slots)
        seq.launch_all_with_updates(updates, current_cuda_stream_ptr(dev_idx))
        return final_out.view(1, 1, d)

    invoke.kernel_count = len(cpp_wraps)
    invoke.cpp_sequence = seq
    invoke._keepalive = keepalive
    return invoke


def prepare_mla_lm_decode_cpp(
    model: DeepSeekMLALM,
    kv_cache: CompressedMLAKVCache,
    *,
    num_splits: int = 16,
):
    """Compile an entire multi-layer ``DeepSeekMLALM`` B=1 decode step into ONE C++ ``CubinSequence``.

    Executes ALL layers (e.g. 12 layers of DeepSeek-MLA-Lite) in a single C++ call with
    in-place dynamic ``(token_ptr, pos, seq_len)`` updates and zero Python loop overhead.
    Supports both FP16/BF16 weights and W8A16 FP8 quantized weights (``model.enable_fp8_w8a16()``).
    """
    import triton

    from ..kernels.cpp_launcher import current_cuda_stream_ptr, ensure_extension, wrap_compiled_with_cpp
    from ..kernels.gemv import bind_gemv_m1_fixed_out, bind_gemv_swiglu_m1_fixed_out
    from ..kernels.launch import bind_compiled_kernel, has_approx_fdiv, runtime_arg_indices
    from ..kernels.layernorm import bind_layernorm_fixed_out, bind_residual_layernorm_fixed_out
    from ..kernels.mla import LOG2E, _mla_decode_grouped_stage1
    from ..kernels.rmsnorm import bind_residual_rmsnorm_fixed_out, bind_rmsnorm_fixed_out
    from ..kernels.rope import bind_mla_rope_and_cache_fixed_out
    from ..kernels.serving_attention import _decode_splitkv_reduce

    ext = ensure_extension()
    cfg = model.cfg
    d = cfg.hidden_size
    h = cfg.num_attention_heads
    dc = cfg.kv_lora_rank
    dr = cfg.qk_rope_head_dim
    inter = cfg.intermediate_size
    device = kv_cache.kv_latent[0].device
    dtype = kv_cache.kv_latent[0].dtype
    dev_idx = 0 if device.index is None else int(device.index)

    x_in = torch.empty((1, d), device=device, dtype=dtype)
    res_buf = torch.empty((1, d), device=device, dtype=dtype)
    h_buf = torch.empty((1, d), device=device, dtype=dtype)
    q_all_buf = torch.empty((1, h * (dc + dr)), device=device, dtype=dtype)
    kv_all_buf = torch.empty((1, dc + dr), device=device, dtype=dtype)
    q_rope_rot = torch.empty((1, h, dr), device=device, dtype=dtype)
    attn_bnhd = torch.empty((1, 1, h, dc), device=device, dtype=dtype)
    attn_out_3d = attn_bnhd.view(1, h, dc)
    attn_2d = attn_bnhd.view(1, h * dc)
    o_buf = torch.empty((1, d), device=device, dtype=dtype)
    x1_buf = torch.empty((1, d), device=device, dtype=dtype)
    h2_buf = torch.empty((1, d), device=device, dtype=dtype)
    ffn_buf = torch.empty((1, inter), device=device, dtype=dtype)
    down_buf = torch.empty((1, d), device=device, dtype=dtype)
    final_out = torch.empty((1, d), device=device, dtype=dtype)

    q_nope_3d = q_all_buf[:, : h * dc].view(1, h, dc)
    q_rope_4d = q_all_buf[:, h * dc :].view(1, h, 1, dr)
    c_kv_view = kv_all_buf[:, :dc]
    k_r_view = kv_all_buf[:, dc:]

    ns = max(1, min(int(num_splits), 32))
    write_direct = ns == 1
    o_part = torch.empty((h, ns, dc), device=device, dtype=torch.float32)
    lse_part = torch.empty((h, ns), device=device, dtype=torch.float32)

    warmup_pos = min(max(3, kv_cache.max_seq_len - 2), 513)
    if warmup_pos % 16 == 0:
        warmup_pos -= 1
    warmup_nkv = warmup_pos + 1
    if warmup_nkv % 16 == 0:
        warmup_nkv += 1

    bn_attn = 32
    h_tile = 16
    num_h_tiles = (h + h_tile - 1) // h_tile
    qk_scale = (1.0 / math.sqrt(dc + dr)) * LOG2E
    approx_fdiv = has_approx_fdiv()
    split_pad = triton.next_power_of_2(ns)
    stages_mla = 1 if (dc == 256 and bn_attn == 64) else 2

    cpp_wraps = []
    keepalive: list[Any] = [
        x_in,
        res_buf,
        h_buf,
        q_all_buf,
        kv_all_buf,
        q_rope_rot,
        attn_bnhd,
        o_buf,
        x1_buf,
        h2_buf,
        ffn_buf,
        down_buf,
        final_out,
        o_part,
        lse_part,
    ]
    pos_slots: list[tuple[int, int]] = []
    nkv_slots: list[tuple[int, int]] = []
    first_x_slots: list[tuple[int, int]] = []

    def _add(py_k):
        w = wrap_compiled_with_cpp(py_k)
        idx = len(cpp_wraps)
        cpp_wraps.append(w)
        return idx, py_k

    for layer_idx, layer in enumerate(model.layers):
        attn = layer.attn
        w1 = layer.norm1_w if model.use_modern_llm_ops else None
        w2 = layer.norm2_w if model.use_modern_llm_ops else None

        if layer_idx == 0:
            if model.use_modern_llm_ops:
                k_n1 = bind_rmsnorm_fixed_out(x_in, h_buf, weight=w1, eps=cfg.eps)
            else:
                k_n1 = bind_layernorm_fixed_out(x_in, h_buf, eps=cfg.eps)
            k_idx, pk = _add(k_n1)
            rt = runtime_arg_indices(pk.jit_fn, pk.compiled, len(pk.full_args))
            first_x_slots.append((k_idx, rt.index(0)))
            res_for_attn = x_in
        else:
            if model.use_modern_llm_ops:
                k_n1 = bind_residual_rmsnorm_fixed_out(
                    down_buf, x1_buf, h_buf, res_buf, weight=w1, eps=cfg.eps
                )
            else:
                k_n1 = bind_residual_layernorm_fixed_out(
                    down_buf, x1_buf, h_buf, res_buf, eps=cfg.eps
                )
            _add(k_n1)
            res_for_attn = res_buf

        if attn._fp8_weights is not None:
            w_q_all, s_q_all = attn._fp8_weights["q_all"]
            w_kv_all, s_kv_all = attn._fp8_weights["kv_all"]
            w_o, s_o = attn._fp8_weights["o"]
        else:
            w_q_all, w_kv_all = attn._get_packed_proj()
            s_q_all = s_kv_all = None
            w_o, s_o = attn.w_o, None

        ks_q, ka_q = bind_gemv_m1_fixed_out(h_buf, w_q_all, q_all_buf, scale_b=s_q_all)
        keepalive.append(ka_q)
        for pk in ks_q:
            _add(pk)

        ks_kv, ka_kv = bind_gemv_m1_fixed_out(h_buf, w_kv_all, kv_all_buf, scale_b=s_kv_all)
        keepalive.append(ka_kv)
        for pk in ks_kv:
            _add(pk)

        cos_t = attn.rope_cos if model.use_modern_llm_ops else None
        sin_t = attn.rope_sin if model.use_modern_llm_ops else None
        k_rc = bind_mla_rope_and_cache_fixed_out(
            q_rope_4d,
            c_kv_view,
            k_r_view,
            q_rope_rot,
            kv_cache.kv_latent[layer_idx],
            kv_cache.k_rope[layer_idx],
            cos_t,
            sin_t,
            warmup_pos,
            apply_rope=model.use_modern_llm_ops,
        )
        rc_idx, pk_rc = _add(k_rc)
        rt_rc = runtime_arg_indices(pk_rc.jit_fn, pk_rc.compiled, len(pk_rc.full_args))
        pos_slots.append((rc_idx, rt_rc.index(8)))

        k_s1 = bind_compiled_kernel(
            _mla_decode_grouped_stage1,
            (num_h_tiles, ns),
            (
                q_nope_3d,
                q_rope_rot,
                kv_cache.kv_latent[layer_idx],
                kv_cache.k_rope[layer_idx],
                attn_out_3d if write_direct else o_part,
                attn_out_3d if write_direct else lse_part,
                attn_out_3d,
                h,
                warmup_nkv,
                q_nope_3d.stride(0),
                q_nope_3d.stride(1),
                q_nope_3d.stride(2),
                q_rope_rot.stride(0),
                q_rope_rot.stride(1),
                q_rope_rot.stride(2),
                *kv_cache.kv_latent[layer_idx].stride(),
                *kv_cache.k_rope[layer_idx].stride(),
                attn_out_3d.stride(0),
                attn_out_3d.stride(1),
                attn_out_3d.stride(2),
                qk_scale,
                h_tile,
                num_h_tiles,
                bn_attn,
                dc,
                dr,
                ns,
                write_direct,
            ),
            num_warps=4,
            num_stages=stages_mla,
            label=f"mla-lm-l{layer_idx}-attn-s1",
            out_index=None,
        )
        s1_idx, pk_s1 = _add(k_s1)
        rt_s1 = runtime_arg_indices(pk_s1.jit_fn, pk_s1.compiled, len(pk_s1.full_args))
        nkv_slots.append((s1_idx, rt_s1.index(8)))

        if not write_direct:
            k_s2 = bind_compiled_kernel(
                _decode_splitkv_reduce,
                (h,),
                (
                    o_part,
                    lse_part,
                    attn_out_3d,
                    h,
                    attn_out_3d.stride(0),
                    attn_out_3d.stride(1),
                    attn_out_3d.stride(2),
                    dc,
                    ns,
                    split_pad,
                    approx_fdiv,
                ),
                num_warps=4,
                num_stages=2,
                label=f"mla-lm-l{layer_idx}-attn-s2",
                out_index=None,
            )
            _add(k_s2)

        ks_o, ka_o = bind_gemv_m1_fixed_out(attn_2d, w_o, o_buf, scale_b=s_o)
        keepalive.append(ka_o)
        for pk in ks_o:
            _add(pk)

        if model.use_modern_llm_ops:
            k_n2 = bind_residual_rmsnorm_fixed_out(
                o_buf, res_for_attn, h2_buf, x1_buf, weight=w2, eps=cfg.eps
            )
        else:
            k_n2 = bind_residual_layernorm_fixed_out(
                o_buf, res_for_attn, h2_buf, x1_buf, eps=cfg.eps
            )
        n2_idx, pk_n2 = _add(k_n2)
        if layer_idx == 0:
            rt_n2 = runtime_arg_indices(pk_n2.jit_fn, pk_n2.compiled, len(pk_n2.full_args))
            first_x_slots.append((n2_idx, rt_n2.index(1)))

        if model.use_modern_llm_ops:
            if layer._fp8_weights is not None:
                w_gu, s_gu = layer._fp8_weights["gate_up"]
            else:
                w_gu, s_gu = layer._get_packed_gate_up(), None
            ks_ffn, ka_ffn = bind_gemv_swiglu_m1_fixed_out(h2_buf, w_gu, ffn_buf, scale_gu=s_gu)
        else:
            if layer._fp8_weights is not None:
                w_up, s_up = layer._fp8_weights["up"]
            else:
                w_up, s_up = layer.w_up, None
            ks_ffn, ka_ffn = bind_gemv_m1_fixed_out(
                h2_buf, w_up, ffn_buf, bias=layer.b_up, activation="gelu", scale_b=s_up
            )
        keepalive.append(ka_ffn)
        for pk in ks_ffn:
            _add(pk)

        if layer._fp8_weights is not None:
            w_down, s_down = layer._fp8_weights["down"]
        else:
            w_down, s_down = layer.w_down, None
        ks_down, ka_down = bind_gemv_m1_fixed_out(ffn_buf, w_down, down_buf, scale_b=s_down)
        keepalive.append(ka_down)
        for pk in ks_down:
            _add(pk)

    w_f = model.final_norm_w if model.use_modern_llm_ops else None
    if model.use_modern_llm_ops:
        k_fin = bind_residual_rmsnorm_fixed_out(
            down_buf, x1_buf, final_out, res_buf, weight=w_f, eps=cfg.eps
        )
    else:
        k_fin = bind_residual_layernorm_fixed_out(
            down_buf, x1_buf, final_out, res_buf, eps=cfg.eps
        )
    _add(k_fin)

    seq = ext.CubinSequence([w.cpp_kernel for w in cpp_wraps])
    keepalive.append(cpp_wraps)

    def invoke(token: torch.Tensor, pos: int) -> torch.Tensor:
        tok_2d = token.view(1, d)
        tok_ptr = tok_2d.data_ptr()
        p_int = int(pos)
        nkv_int = p_int + 1
        updates = [(k_i, s_i, tok_ptr) for k_i, s_i in first_x_slots]
        updates.extend((k_i, s_i, p_int) for k_i, s_i in pos_slots)
        updates.extend((k_i, s_i, nkv_int) for k_i, s_i in nkv_slots)
        seq.launch_all_with_updates(updates, current_cuda_stream_ptr(dev_idx))
        return final_out.view(1, 1, d)

    invoke.kernel_count = len(cpp_wraps)
    invoke.cpp_sequence = seq
    invoke._keepalive = keepalive
    return invoke


def _prefill_gemm_cfg(m: int, n: int, k: int, *, has_large_smem: bool = False) -> dict[str, int]:
    if has_large_smem:
        if m >= 256 and n >= 8192 and k >= 1024:
            return {"bm": 64, "bn": 128, "bk": 32, "warps": 4, "stages": 5, "group": 8}
        if m >= 512 and n >= 2048 and k >= 512:
            return {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 4, "group": 8}
        if m >= 256 and n >= 2048 and k >= 1024:
            return {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 4, "group": 8}
        if min(m, n) >= 512 and k >= 512 and n % 128 == 0:
            return {"bm": 64, "bn": 128, "bk": 32, "warps": 4, "stages": 4, "group": 8}
        if min(m, n, k) >= 256:
            return {"bm": 64, "bn": 64, "bk": 32, "warps": 4, "stages": 4, "group": 8}
        return {"bm": 32, "bn": 64, "bk": 32, "warps": 4, "stages": 3, "group": 8}
    if m >= 256 and n >= 8192 and k >= 1024:
        return {"bm": 128, "bn": 128, "bk": 64, "warps": 8, "stages": 3, "group": 8}
    if m >= 512 and n >= 2048 and k >= 512:
        return {"bm": 128, "bn": 128, "bk": 64, "warps": 8, "stages": 3, "group": 8}
    if m >= 256 and n >= 2048 and k >= 1024:
        return {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 3, "group": 8}
    if m >= 512 and n >= 2048 and k >= 256:
        return {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 3, "group": 8}
    if min(m, n) >= 512 and k >= 512 and n % 128 == 0:
        return {"bm": 64, "bn": 128, "bk": 64, "warps": 4, "stages": 3, "group": 8}
    if min(m, n) >= 512 and k >= 512:
        return {"bm": 64, "bn": 64, "bk": 64, "warps": 4, "stages": 3, "group": 8}
    if min(m, n, k) >= 256:
        return {"bm": 64, "bn": 64, "bk": 32, "warps": 4, "stages": 3, "group": 8}
    return {"bm": 32, "bn": 64, "bk": 32, "warps": 4, "stages": 2, "group": 8}


def prepare_gqa_lm_prefill_cpp(
    model: GQALM,
    kv_cache: StaticKVCache,
    seq_len: int,
):
    """Compile all ``GQALM`` prefill layers into ONE single C++ ``CubinSequence`` call (B=1, pos=0).

    Eliminates ~200 Python kernel launches across 24 layers during prompt prefill while keeping
    every GEMM, Norm, RoPE+KV-Cache, SwiGLU, and Causal GQA Attention 100% pure Triton.
    """
    from ..kernels.cpp_launcher import (
        current_cuda_stream_ptr,
        ensure_extension,
        wrap_compiled_with_cpp,
    )
    from ..kernels.gqa import bind_gqa_prefill_fixed_out
    from ..kernels.launch import device_profile, runtime_arg_indices
    from ..kernels.layernorm import bind_layernorm_fixed_out, bind_residual_layernorm_fixed_out
    from ..kernels.matmul import bind_matmul_fixed_out, bind_matmul_swiglu_fixed_out
    from ..kernels.rmsnorm import bind_residual_rmsnorm_fixed_out, bind_rmsnorm_fixed_out
    from ..kernels.rope import bind_kv_cache_write_fixed_out, bind_rope_and_cache_fixed_out

    ext = ensure_extension()
    cfg = model.cfg
    device = kv_cache.k[0].device
    dtype = kv_cache.k[0].dtype
    dev_idx = 0 if device.index is None else int(device.index)
    if kv_cache.k[0].shape[0] != 1:
        raise ValueError("prepare_gqa_lm_prefill_cpp requires batch_size=1 StaticKVCache")
    if seq_len <= 0 or seq_len > kv_cache.max_seq_len:
        raise ValueError(f"seq_len={seq_len} out of bounds for max_seq_len={kv_cache.max_seq_len}")

    d = cfg.hidden_size
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    kv_d = h_kv * hd
    inter = cfg.intermediate_size

    x_in = torch.zeros((seq_len, d), device=device, dtype=dtype)
    res_buf = torch.empty((seq_len, d), device=device, dtype=dtype)
    h_buf = torch.empty((seq_len, d), device=device, dtype=dtype)
    qkv_buf = torch.empty((seq_len, d + 2 * kv_d), device=device, dtype=dtype)
    q_view = qkv_buf[:, :d].view(1, seq_len, h_q, hd).transpose(1, 2)
    k_view = qkv_buf[:, d : d + kv_d].view(1, seq_len, h_kv, hd).transpose(1, 2)
    v_view = qkv_buf[:, d + kv_d :].view(1, seq_len, h_kv, hd).transpose(1, 2)
    q_rot_buf = (
        torch.empty((1, h_q, seq_len, hd), device=device, dtype=dtype)
        if model.use_modern_llm_ops
        else None
    )
    attn_bnhd = torch.empty((1, seq_len, h_q, hd), device=device, dtype=dtype).transpose(1, 2)
    attn_2d = attn_bnhd.transpose(1, 2).reshape(seq_len, d)
    o_buf = torch.empty((seq_len, d), device=device, dtype=dtype)
    x1_buf = torch.empty((seq_len, d), device=device, dtype=dtype)
    h2_buf = torch.empty((seq_len, d), device=device, dtype=dtype)
    ffn_buf = torch.empty((seq_len, inter), device=device, dtype=dtype)
    down_buf = torch.empty((seq_len, d), device=device, dtype=dtype)
    final_out = torch.empty((seq_len, d), device=device, dtype=dtype)

    cpp_wraps = []
    keepalive: list[Any] = [
        x_in,
        res_buf,
        h_buf,
        qkv_buf,
        q_rot_buf,
        attn_bnhd,
        o_buf,
        x1_buf,
        h2_buf,
        ffn_buf,
        down_buf,
        final_out,
    ]
    first_x_slots: list[tuple[int, int]] = []

    def _add(py_k):
        w = wrap_compiled_with_cpp(py_k)
        idx = len(cpp_wraps)
        cpp_wraps.append(w)
        return idx, py_k

    prof = device_profile(device)
    cfg_qkv = _prefill_gemm_cfg(seq_len, d + 2 * kv_d, d, has_large_smem=prof.has_large_smem)
    cfg_o = _prefill_gemm_cfg(seq_len, d, d, has_large_smem=prof.has_large_smem)
    cfg_ffn_in = _prefill_gemm_cfg(
        seq_len, 2 * inter if model.use_modern_llm_ops else inter, d, has_large_smem=prof.has_large_smem
    )
    cfg_down = _prefill_gemm_cfg(seq_len, d, inter, has_large_smem=prof.has_large_smem)

    for layer_idx, layer in enumerate(model.layers):
        attn = layer.attn
        w1 = layer.norm1_w if model.use_modern_llm_ops else None
        w2 = layer.norm2_w if model.use_modern_llm_ops else None

        if layer_idx == 0:
            if model.use_modern_llm_ops:
                k_n1 = bind_rmsnorm_fixed_out(x_in, h_buf, weight=w1, eps=cfg.eps)
            else:
                k_n1 = bind_layernorm_fixed_out(x_in, h_buf, eps=cfg.eps)
            k_idx, pk = _add(k_n1)
            rt = runtime_arg_indices(pk.jit_fn, pk.compiled, len(pk.full_args))
            first_x_slots.append((k_idx, rt.index(0)))
            res_for_attn = x_in
        else:
            if model.use_modern_llm_ops:
                k_n1 = bind_residual_rmsnorm_fixed_out(
                    down_buf, x1_buf, h_buf, res_buf, weight=w1, eps=cfg.eps
                )
            else:
                k_n1 = bind_residual_layernorm_fixed_out(
                    down_buf, x1_buf, h_buf, res_buf, eps=cfg.eps
                )
            _add(k_n1)
            res_for_attn = res_buf

        w_qkv = attn._get_packed_qkv()
        keepalive.append(w_qkv)
        _add(bind_matmul_fixed_out(h_buf, w_qkv, qkv_buf, config=cfg_qkv, split_k=1))

        if model.use_modern_llm_ops:
            assert q_rot_buf is not None
            _add(
                bind_rope_and_cache_fixed_out(
                    q_view,
                    k_view,
                    v_view,
                    q_rot_buf,
                    kv_cache.k[layer_idx],
                    kv_cache.v[layer_idx],
                    attn.rope_cos,
                    attn.rope_sin,
                    0,
                    apply_rope=True,
                )
            )
            q_for_attn = q_rot_buf
        else:
            _add(
                bind_kv_cache_write_fixed_out(
                    k_view, v_view, kv_cache.k[layer_idx], kv_cache.v[layer_idx], 0
                )
            )
            q_for_attn = q_view

        k_slice = kv_cache.k[layer_idx][:, :, :seq_len, :]
        v_slice = kv_cache.v[layer_idx][:, :, :seq_len, :]
        _add(bind_gqa_prefill_fixed_out(q_for_attn, k_slice, v_slice, attn_bnhd, causal=True))

        _add(bind_matmul_fixed_out(attn_2d, attn.w_o, o_buf, config=cfg_o, split_k=1))

        if model.use_modern_llm_ops:
            k_n2 = bind_residual_rmsnorm_fixed_out(
                o_buf, res_for_attn, h2_buf, x1_buf, weight=w2, eps=cfg.eps
            )
        else:
            k_n2 = bind_residual_layernorm_fixed_out(
                o_buf, res_for_attn, h2_buf, x1_buf, eps=cfg.eps
            )
        n2_idx, pk_n2 = _add(k_n2)
        if layer_idx == 0:
            rt_n2 = runtime_arg_indices(pk_n2.jit_fn, pk_n2.compiled, len(pk_n2.full_args))
            first_x_slots.append((n2_idx, rt_n2.index(1)))

        if model.use_modern_llm_ops:
            _add(bind_matmul_swiglu_fixed_out(h2_buf, layer.w_gate, layer.w_up, ffn_buf))
        else:
            _add(
                bind_matmul_fixed_out(
                    h2_buf,
                    layer.w_up,
                    ffn_buf,
                    bias=layer.b_up,
                    activation="gelu",
                    config=cfg_ffn_in,
                    split_k=1,
                )
            )

        _add(bind_matmul_fixed_out(ffn_buf, layer.w_down, down_buf, config=cfg_down, split_k=1))

    w_f = model.final_norm_w if model.use_modern_llm_ops else None
    if model.use_modern_llm_ops:
        _add(
            bind_residual_rmsnorm_fixed_out(
                down_buf, x1_buf, final_out, res_buf, weight=w_f, eps=cfg.eps
            )
        )
    else:
        _add(bind_residual_layernorm_fixed_out(down_buf, x1_buf, final_out, res_buf, eps=cfg.eps))

    seq = ext.CubinSequence([w.cpp_kernel for w in cpp_wraps])

    def invoke(x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(seq_len, d)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        x_ptr = x_2d.data_ptr()
        updates = [(k_i, s_i, x_ptr) for k_i, s_i in first_x_slots]
        seq.launch_all_with_updates(updates, current_cuda_stream_ptr(dev_idx))
        return final_out.view(1, seq_len, d)

    invoke.kernel_count = len(cpp_wraps)
    invoke.cpp_sequence = seq
    invoke._keepalive = keepalive
    return invoke


def _hf_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _hf_cache_update(
    cache_obj: Any,
    k: torch.Tensor,
    v: torch.Tensor,
    layer_idx: int,
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update a HuggingFace Cache across both transformers 4.x (cache_kwargs) and 5.x (kwargs)."""
    try:
        return cache_obj.update(k, v, layer_idx, kwargs=kwargs)
    except TypeError:
        try:
            return cache_obj.update(k, v, layer_idx, cache_kwargs=kwargs)
        except TypeError:
            return cache_obj.update(k, v, layer_idx)


def patch_hf_model(
    model: nn.Module,
    *,
    backend: str = "triton",
    patch_norm: bool = True,
    patch_mlp: bool = True,
    patch_attention: bool = True,
) -> dict[str, Any]:
    """Reversibly patch HuggingFace Qwen3/Qwen2/Llama RMSNorm, SwiGLU MLP, and GQA Attention."""
    patched_norms: list[str] = []
    patched_mlps: list[str] = []
    patched_attentions: list[str] = []

    for name, mod in model.named_modules():
        if hasattr(mod, "_triton_ops_lab_orig_forward"):
            continue

        # 1. RMSNorm modules (Qwen3RMSNorm, Qwen2RMSNorm, LlamaRMSNorm)
        if (
            patch_norm
            and "rmsnorm" in type(mod).__name__.lower()
            and "gemma" not in type(mod).__name__.lower()
            and hasattr(mod, "weight")
            and getattr(mod, "bias", None) is None
            and isinstance(mod.weight, torch.Tensor)
            and mod.weight.ndim == 1
        ):
            eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
            orig_norm_fwd = mod.forward

            def _make_norm_wrapped(m: nn.Module, eps_val: float, be: str, orig_fn: Any):
                def _wrapped_norm(hidden_states: torch.Tensor):
                    if torch.is_grad_enabled() and (hidden_states.requires_grad or m.weight.requires_grad):
                        return orig_fn(hidden_states)
                    orig_shape = hidden_states.shape
                    d_last = orig_shape[-1]
                    x_2d = hidden_states.detach().reshape(-1, d_last)
                    if not x_2d.is_contiguous():
                        x_2d = x_2d.contiguous()
                    use_be = be if x_2d.is_cuda else "reference"
                    out = rmsnorm(x_2d, weight=m.weight.detach(), eps=eps_val, backend=use_be)
                    return out.view(orig_shape)

                return _wrapped_norm

            mod._triton_ops_lab_orig_forward = orig_norm_fwd  # type: ignore[attr-defined]
            mod.forward = _make_norm_wrapped(mod, eps, backend, orig_norm_fwd)  # type: ignore[method-assign]
            patched_norms.append(name)
            continue

        # 2. SwiGLU MLP modules (Qwen3MLP, Qwen2MLP, LlamaMLP)
        if (
            patch_mlp
            and all(hasattr(mod, attr) for attr in ("gate_proj", "up_proj", "down_proj"))
            and "silu" in type(getattr(mod, "act_fn", None)).__name__.lower()
        ):
            orig_mlp_fwd = mod.forward

            def _make_mlp_wrapped(m: nn.Module, be: str, orig_fn: Any):
                def _wrapped_mlp(x: torch.Tensor):
                    if torch.is_grad_enabled() and x.requires_grad:
                        return orig_fn(x)
                    with torch.no_grad():
                        gate = m.gate_proj(x).detach()
                        up = m.up_proj(x).detach()
                        orig_shape = gate.shape
                        use_be = be if gate.is_cuda else "torch"
                        act = swiglu(
                            gate.reshape(-1, orig_shape[-1]),
                            up.reshape(-1, orig_shape[-1]),
                            backend=use_be,
                        ).view(orig_shape)
                        return m.down_proj(act)

                return _wrapped_mlp

            mod._triton_ops_lab_orig_forward = orig_mlp_fwd  # type: ignore[attr-defined]
            mod.forward = _make_mlp_wrapped(mod, backend, orig_mlp_fwd)  # type: ignore[method-assign]
            patched_mlps.append(name)
            continue

        # 3. GQA Attention modules (Qwen3Attention, Qwen2Attention, LlamaAttention, mock HF)
        if not patch_attention or not all(
            hasattr(mod, attr) for attr in ("q_proj", "k_proj", "v_proj", "o_proj")
        ):
            continue
        cfg_obj = getattr(mod, "config", None)
        head_dim = getattr(mod, "head_dim", None) or getattr(cfg_obj, "head_dim", None)
        num_heads = getattr(mod, "num_heads", None) or getattr(cfg_obj, "num_attention_heads", None)
        num_kv_heads = getattr(mod, "num_key_value_heads", None) or getattr(
            cfg_obj, "num_key_value_heads", None
        )
        if head_dim is None and num_heads and cfg_obj is not None and hasattr(cfg_obj, "hidden_size"):
            head_dim = int(cfg_obj.hidden_size) // int(num_heads)
        if head_dim not in {32, 64, 128} or not num_heads or not num_kv_heads:
            continue

        orig_forward = mod.forward

        def _make_wrapped(m: nn.Module, h_q: int, h_kv: int, hd: int, be: str, orig_fn: Any):
            def _wrapped(
                hidden_states: torch.Tensor,
                *args: Any,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                attention_mask: torch.Tensor | None = None,
                past_key_value: Any = None,
                cache: Any = None,
                **kwargs: Any,
            ):
                # Support positional (position_embeddings, attention_mask, cache) in transformers 5.x.
                pos_emb = position_embeddings
                attn_mask = attention_mask
                kv_cache = cache if cache is not None else past_key_value
                if pos_emb is None and len(args) >= 1 and isinstance(args[0], tuple):
                    pos_emb = args[0]
                    if attn_mask is None and len(args) >= 2:
                        attn_mask = args[1]
                    if kv_cache is None and len(args) >= 3:
                        kv_cache = args[2]
                if kv_cache is None:
                    kv_cache = kwargs.get("past_key_values")

                has_sliding = getattr(m, "sliding_window", None) is not None
                if (
                    hidden_states.requires_grad
                    or kwargs.get("output_attentions")
                    or has_sliding
                    or attn_mask is not None
                ):
                    return orig_fn(
                        hidden_states,
                        *args,
                        **(
                            {
                                k_arg: v_arg
                                for k_arg, v_arg in (
                                    ("position_embeddings", position_embeddings),
                                    ("attention_mask", attention_mask),
                                    ("past_key_value", past_key_value),
                                    ("cache", cache),
                                )
                                if v_arg is not None
                            }
                        ),
                        **kwargs,
                    )
                with torch.no_grad():
                    bsz, q_len, _ = hidden_states.shape
                    q = m.q_proj(hidden_states).detach().view(bsz, q_len, h_q, hd)
                    k = m.k_proj(hidden_states).detach().view(bsz, q_len, h_kv, hd)
                    v = m.v_proj(hidden_states).detach().view(bsz, q_len, h_kv, hd)

                    q_norm = getattr(m, "q_norm", None)
                    k_norm = getattr(m, "k_norm", None)
                    if q_norm is not None:
                        q = q_norm(q)
                    if k_norm is not None:
                        k = k_norm(k)

                    q = q.transpose(1, 2)
                    k = k.transpose(1, 2)
                    v = v.transpose(1, 2)

                    use_be = be if q.is_cuda else "reference"
                    if pos_emb is not None:
                        cos_full, sin_full = pos_emb
                        if bsz == 1 and cos_full.shape[-1] == hd:
                            cos_h = cos_full.reshape(q_len, hd)[:, : hd // 2].contiguous()
                            sin_h = sin_full.reshape(q_len, hd)[:, : hd // 2].contiguous()
                            q = rope(q, cos_h, sin_h, backend=use_be)
                            k = rope(k, cos_h, sin_h, backend=use_be)
                        else:
                            cos_u = cos_full.unsqueeze(1) if cos_full.ndim == 3 else cos_full
                            sin_u = sin_full.unsqueeze(1) if sin_full.ndim == 3 else sin_full
                            q = (q * cos_u) + (_hf_rotate_half(q) * sin_u)
                            k = (k * cos_u) + (_hf_rotate_half(k) * sin_u)

                    if kv_cache is not None and hasattr(kv_cache, "update"):
                        layer_idx = int(getattr(m, "layer_idx", 0))
                        cache_kw = dict(kwargs)
                        if pos_emb is not None:
                            cache_kw.setdefault("cos", pos_emb[0])
                            cache_kw.setdefault("sin", pos_emb[1])
                        k, v = _hf_cache_update(kv_cache, k, v, layer_idx, cache_kw)

                    attn_out = gqa_attention(
                        q, k, v, causal=(q_len > 1), backend=use_be, out_layout="bnhd"
                    )
                    attn_out = attn_out.transpose(1, 2).reshape(bsz, q_len, h_q * hd)
                    return m.o_proj(attn_out), None

            return _wrapped

        mod._triton_ops_lab_orig_forward = orig_forward  # type: ignore[attr-defined]
        mod.forward = _make_wrapped(  # type: ignore[method-assign]
            mod, int(num_heads), int(num_kv_heads), int(head_dim), backend, orig_forward
        )
        patched_attentions.append(name)

    patched_all = patched_norms + patched_mlps + patched_attentions
    return {
        "patched_count": len(patched_all),
        "patched_modules": patched_all,
        "patched_norms": patched_norms,
        "patched_mlps": patched_mlps,
        "patched_attentions": patched_attentions,
        "backend": backend,
    }


def unpatch_hf_model(model: nn.Module) -> dict[str, Any]:
    """Restore all HuggingFace modules previously patched by ``patch_hf_model``."""
    restored: list[str] = []
    for name, mod in model.named_modules():
        if hasattr(mod, "_triton_ops_lab_orig_forward"):
            mod.forward = mod._triton_ops_lab_orig_forward  # type: ignore[method-assign]
            delattr(mod, "_triton_ops_lab_orig_forward")
            restored.append(name)
    return {"restored_count": len(restored), "restored_modules": restored}
