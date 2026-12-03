"""Plugin-style LLM & HuggingFace Llama/Qwen/DeepSeek-MLA integrations.

Provides two standalone, reproducible integration paths:
1. Self-contained architectural replicas (``GQALM`` matching Qwen2.5-0.5B/1.5B &
   Llama-3-1B/3B; ``DeepSeekMLALM`` matching DeepSeek absorbed compressed-KV MLA)
   with pre-allocated static/latent KV caches for Prefill TTFT & Decode TPOT
   ablation on a single L4/A10 without external checkpoint downloads.
   Supports ``use_modern_llm_ops=True`` to wire Phase 6 Liger-level fused
   RMSNorm + SwiGLU + RoPE + Fused Linear CrossEntropy directly into the stack.
2. Reversible in-place HuggingFace monkey-patcher (``patch_hf_model`` /
   ``unpatch_hf_model``) that swaps GQA attention in ``LlamaForCausalLM`` /
   ``Qwen2ForCausalLM`` to ``triton_ops_lab::gqa_attention``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ops import (
    fused_linear_cross_entropy,
    gqa_attention,
    layernorm,
    matmul,
    mla_attention,
    rmsnorm,
    rope,
    swiglu,
)


def _make_rope_tables(max_seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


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
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    if backend == "triton":
        return matmul(x_2d, w_t, residual=residual, backend="triton", variant="fused")
    if backend == "triton_op":
        from .. import triton_ops  # noqa: F401

        return torch.ops.triton_ops_lab.matmul(x_2d, w_t, None, residual, "")
    out = torch.mm(x_2d, w_t)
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


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, backend: str) -> torch.Tensor:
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
    """Standard Llama/Qwen2.5-style GQA module supporting torch, triton, triton_op, and Fused RoPE."""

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
        attn_2d = attn_out.transpose(1, 2).contiguous().view(batch_size * seq_len, self.cfg.hidden_size)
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
    ) -> torch.Tensor:
        w1 = self.norm1_w if self.use_modern_llm_ops else None
        w2 = self.norm2_w if self.use_modern_llm_ops else None
        h = _norm(x_2d, self.cfg.eps, backend=backend, use_rmsnorm=self.use_modern_llm_ops, weight=w1)
        x1 = self.attn(h, batch_size, seq_len, kv_cache, layer_idx, pos, backend=backend, residual=x_2d)
        h2 = _norm(x1, self.cfg.eps, backend=backend, use_rmsnorm=self.use_modern_llm_ops, weight=w2)
        if self.use_modern_llm_ops:
            gate = _linear(h2, self.w_gate, backend=backend)
            up = _linear(h2, self.w_up, backend=backend)
            ffn = _apply_swiglu(gate, up, backend=backend)
            return _linear(ffn, self.w_down, backend=backend, residual=x1)
        if backend == "triton":
            up = matmul(h2, self.w_up, self.b_up, activation="gelu", backend="triton", variant="fused")
        elif backend == "triton_op":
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
            [GQATransformerBlock(cfg, use_modern_llm_ops=use_modern_llm_ops) for _ in range(cfg.num_hidden_layers)]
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
        h = x.view(b * n, d)
        for idx, layer in enumerate(self.layers):
            h = layer(h, b, n, kv_cache, idx, pos, backend=backend)
        w_f = self.final_norm_w if self.use_modern_llm_ops else None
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
    """Absorbed DeepSeek-style Multi-Head Latent Attention module with optional Fused RoPE."""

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
    ) -> torch.Tensor:
        w1 = self.norm1_w if self.use_modern_llm_ops else None
        w2 = self.norm2_w if self.use_modern_llm_ops else None
        h = _norm(x_2d, self.cfg.eps, backend=backend, use_rmsnorm=self.use_modern_llm_ops, weight=w1)
        x1 = self.attn(h, batch_size, seq_len, kv_cache, layer_idx, pos, backend=backend, residual=x_2d)
        h2 = _norm(x1, self.cfg.eps, backend=backend, use_rmsnorm=self.use_modern_llm_ops, weight=w2)
        if self.use_modern_llm_ops:
            gate = _linear(h2, self.w_gate, backend=backend)
            up = _linear(h2, self.w_up, backend=backend)
            ffn = _apply_swiglu(gate, up, backend=backend)
            return _linear(ffn, self.w_down, backend=backend, residual=x1)
        if backend == "triton":
            up = matmul(h2, self.w_up, self.b_up, activation="gelu", backend="triton", variant="fused")
        elif backend == "triton_op":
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
            [DeepSeekMLABlock(cfg, use_modern_llm_ops=use_modern_llm_ops) for _ in range(cfg.num_hidden_layers)]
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
        h = x.view(b * n, d)
        for idx, layer in enumerate(self.layers):
            h = layer(h, b, n, kv_cache, idx, pos, backend=backend)
        w_f = self.final_norm_w if self.use_modern_llm_ops else None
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


def patch_hf_model(model: nn.Module, *, backend: str = "triton") -> dict[str, Any]:
    """Reversibly patch HuggingFace Llama/Qwen2 attention modules to use triton_ops_lab GQA.

    Any submodule exposing ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``, ``num_heads``,
    ``num_key_value_heads``, and ``head_dim`` is wrapped. Call ``unpatch_hf_model(model)``
    to restore original ``forward`` methods.
    """
    patched: list[str] = []
    for name, mod in model.named_modules():
        if not all(hasattr(mod, attr) for attr in ("q_proj", "k_proj", "v_proj", "o_proj")):
            continue
        if hasattr(mod, "_triton_ops_lab_orig_forward"):
            continue
        head_dim = getattr(mod, "head_dim", None)
        num_heads = getattr(mod, "num_heads", None)
        num_kv_heads = getattr(mod, "num_key_value_heads", None)
        if head_dim not in {32, 64, 128} or not num_heads or not num_kv_heads:
            continue

        orig_forward = mod.forward

        def _make_wrapped(m: nn.Module, h_q: int, h_kv: int, hd: int, be: str):
            def _wrapped(
                hidden_states: torch.Tensor,
                *args: Any,
                past_key_value: Any = None,
                **kwargs: Any,
            ):
                if (
                    hidden_states.requires_grad
                    or kwargs.get("output_attentions")
                    or kwargs.get("attention_mask") is not None
                ):
                    return orig_forward(
                        hidden_states, *args, past_key_value=past_key_value, **kwargs
                    )
                with torch.no_grad():
                    bsz, q_len, _ = hidden_states.shape
                    q = m.q_proj(hidden_states).view(bsz, q_len, h_q, hd).transpose(1, 2)
                    k = m.k_proj(hidden_states).view(bsz, q_len, h_kv, hd).transpose(1, 2)
                    v = m.v_proj(hidden_states).view(bsz, q_len, h_kv, hd).transpose(1, 2)
                    if past_key_value is not None and hasattr(past_key_value, "update"):
                        layer_idx = getattr(m, "layer_idx", 0)
                        k, v = past_key_value.update(k, v, layer_idx)
                    use_be = be if q.is_cuda else "reference"
                    attn_out = gqa_attention(q, k, v, causal=(q_len > 1), backend=use_be)
                    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, h_q * hd)
                    return m.o_proj(attn_out), None

            return _wrapped

        mod._triton_ops_lab_orig_forward = orig_forward  # type: ignore[attr-defined]
        mod.forward = _make_wrapped(mod, int(num_heads), int(num_kv_heads), int(head_dim), backend)  # type: ignore[method-assign]
        patched.append(name)

    return {"patched_count": len(patched), "patched_modules": patched, "backend": backend}


def unpatch_hf_model(model: nn.Module) -> dict[str, Any]:
    """Restore all HuggingFace attention modules previously patched by ``patch_hf_model``."""
    restored: list[str] = []
    for name, mod in model.named_modules():
        if hasattr(mod, "_triton_ops_lab_orig_forward"):
            mod.forward = mod._triton_ops_lab_orig_forward  # type: ignore[method-assign]
            delattr(mod, "_triton_ops_lab_orig_forward")
            restored.append(name)
    return {"restored_count": len(restored), "restored_modules": restored}
