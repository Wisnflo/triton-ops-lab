"""Production-grade real HuggingFace CausalLM integration for triton_ops_lab (Phase 12).

Supports real pretrained open-source weights (Qwen3, Qwen2.5, Llama-3, Gemma-3) with zero
hard import dependency on ``transformers``:

1. ``TritonCausalLMEngine.from_hf_pretrained(hf_model, ...)``:
   - Extracts exact pretrained weights, RoPE tables, RMSNorm / QK-Norm weights, and biases
     from any HuggingFace ``Qwen3ForCausalLM`` / ``Qwen2ForCausalLM`` / ``LlamaForCausalLM``.
   - Executes all layers through triton_ops_lab kernels:
       * Fused ``rmsnorm`` & cross-layer ``residual_rmsnorm``
       * Single-kernel ``qk_norm_rope_and_cache`` (Qwen3 / Gemma-3) or ``rope_and_cache_update``
       * Causal zero-copy ``gqa_attention(..., out_layout="bnhd")`` prefill
       * Head-Grouped Tensor Core Split-KV Decode (``StaticKVCache``) or
         2x-compressed ``PagedFP8KVCache`` (``reshape_and_cache_paged`` + ``gqa_paged_decode``)
       * Packed QKV + Fused Gate+Up+SwiGLU (``gemv_swiglu`` / ``swiglu_packed``)
       * 3 weight execution modes:
           - ``"native"`` (exact BF16 / FP16)
           - ``"w8a16"`` (per-column ``float8_e4m3fn`` 2x compression, zero-I2F sm_80 decode)
           - ``"w4a16"`` (group-128 asymmetric/symmetric INT4 4x compression, Marlin zero-I2F TC)
       * Single-call C++ ``CubinSequence`` executing ALL layers (e.g. 36 layers of Qwen3-8B)
         with zero Python dispatch loop and zero per-token D2H sync
       * Large-vocab ``fused_argmax_logits`` / ``fused_top_k_top_p_sample`` (up to V=524K)
       * Memory-efficient ``fused_linear_cross_entropy`` perplexity & NLL evaluation
2. ``hf_fused_causal_lm_loss(...)``:
   - Exact next-token shifted cross-entropy loss without materializing ``[B*(N-1), V]`` logits.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ops import (
    fused_argmax_logits,
    fused_linear_cross_entropy,
    fused_top_k_top_p_sample,
    gemv,
    gemv_swiglu,
    gqa_attention,
    gqa_paged_decode,
    matmul,
    matmul_w4a16,
    pack_int4_weights,
    qk_norm_rope_and_cache,
    reshape_and_cache_paged,
    residual_rmsnorm,
    rmsnorm,
    rope,
    rope_and_cache_update,
    swiglu_packed,
)
from .hf_patch import StaticKVCache, _make_rope_tables, _quantize_weight_w8a16

__all__ = [
    "PagedFP8KVCache",
    "RealHFConfig",
    "TritonCausalLMEngine",
    "extract_hf_rope_tables",
    "hf_fused_causal_lm_loss",
    "prepare_real_llm_decode_cpp",
    "prepare_real_llm_paged_fp8_decode_cpp",
    "unpack_awq_gemm_to_marlin",
]


@dataclass(frozen=True)
class RealHFConfig:
    """Architecture metadata extracted from a real HuggingFace CausalLM."""

    model_name: str
    model_type: str
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    num_hidden_layers: int
    vocab_size: int
    max_seq_len: int = 2048
    rms_norm_eps: float = 1e-6
    has_qk_norm: bool = False
    qk_norm_weight_offset: float = 0.0
    has_qkv_bias: bool = False
    has_o_bias: bool = False
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim not in {32, 64, 128}:
            raise ValueError(f"triton_ops_lab requires head_dim in {{32, 64, 128}}, got {self.head_dim}")

    @property
    def q_proj_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_proj_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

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


def extract_hf_rope_tables(
    hf_model: nn.Module,
    max_seq_len: int,
    head_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract exact half-dim ``(cos, sin)`` ``[max_seq_len, head_dim // 2]`` from an HF model."""
    inner = getattr(hf_model, "model", hf_model)
    rotary = getattr(inner, "rotary_emb", None)
    if rotary is not None and hasattr(rotary, "inv_freq"):
        inv_freq = rotary.inv_freq.detach().to(device=device, dtype=torch.float32)
        attn_scale = float(getattr(rotary, "attention_scaling", 1.0))
        pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        cos = (torch.cos(freqs) * attn_scale).to(dtype=dtype).contiguous()
        sin = (torch.sin(freqs) * attn_scale).to(dtype=dtype).contiguous()
        if cos.shape[-1] == head_dim // 2:
            return cos, sin

    cfg = getattr(hf_model, "config", None)
    rope_theta = 10000.0
    if cfg is not None:
        rp = getattr(cfg, "rope_parameters", None)
        if isinstance(rp, dict) and "rope_theta" in rp:
            rope_theta = float(rp["rope_theta"])
        elif hasattr(cfg, "rope_theta") and cfg.rope_theta is not None:
            rope_theta = float(cfg.rope_theta)
    cos, sin = _make_rope_tables(max_seq_len, head_dim, base=rope_theta)
    return cos.to(device=device, dtype=dtype).contiguous(), sin.to(device=device, dtype=dtype).contiguous()


class PagedFP8KVCache:
    """Block-paged FP8 (``float8_e4m3fn``) KV cache achieving 2x KV memory compression on sm_80+."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        *,
        block_size: int = 32,
        device: torch.device | str,
        scale_headroom: float = 1.25,
    ) -> None:
        if block_size not in {16, 32, 64}:
            raise ValueError(f"block_size must be in {{16, 32, 64}}, got {block_size}")
        if not hasattr(torch, "float8_e4m3fn"):
            raise RuntimeError("PyTorch float8_e4m3fn dtype is unavailable")
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.block_size = block_size
        self.scale_headroom = float(scale_headroom)
        self.blocks_per_seq = (max_seq_len + block_size - 1) // block_size
        self.num_blocks = batch_size * self.blocks_per_seq

        self.k_cache = [
            torch.zeros(
                (self.num_blocks, block_size, num_kv_heads, head_dim),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            for _ in range(num_layers)
        ]
        self.v_cache = [
            torch.zeros(
                (self.num_blocks, block_size, num_kv_heads, head_dim),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            for _ in range(num_layers)
        ]
        self.k_scales = [
            torch.ones((num_kv_heads,), device=device, dtype=torch.float32) for _ in range(num_layers)
        ]
        self.v_scales = [
            torch.ones((num_kv_heads,), device=device, dtype=torch.float32) for _ in range(num_layers)
        ]
        self.k_inv_scales = [
            torch.ones((num_kv_heads,), device=device, dtype=torch.float32) for _ in range(num_layers)
        ]
        self.v_inv_scales = [
            torch.ones((num_kv_heads,), device=device, dtype=torch.float32) for _ in range(num_layers)
        ]
        self.block_table = (
            torch.arange(self.num_blocks, device=device, dtype=torch.int32)
            .view(batch_size, self.blocks_per_seq)
            .contiguous()
        )
        self.seq_lens = torch.zeros((batch_size,), device=device, dtype=torch.int32)
        # Pre-allocated slot map & position lookup tables for zero-sync C++ CubinSequence paged decode.
        self._decode_slot_buf = torch.zeros((batch_size,), device=device, dtype=torch.int64)
        self.all_slots_i32 = torch.arange(max_seq_len, device=device, dtype=torch.int32)
        self.all_seqlens_i32 = torch.arange(1, max_seq_len + 1, device=device, dtype=torch.int32)

    def calibrate_layer_scales(self, layer_idx: int, k_bhnd: torch.Tensor, v_bhnd: torch.Tensor) -> None:
        """Calibrate per-KV-head FP8 scales from prefill K/V activations with headroom."""
        k_amax = k_bhnd.float().abs().amax(dim=(0, 2, 3))
        v_amax = v_bhnd.float().abs().amax(dim=(0, 2, 3))
        ks = (k_amax * self.scale_headroom / 448.0).clamp_min(1e-6)
        vs = (v_amax * self.scale_headroom / 448.0).clamp_min(1e-6)
        self.k_scales[layer_idx].copy_(ks)
        self.v_scales[layer_idx].copy_(vs)
        self.k_inv_scales[layer_idx].copy_(1.0 / ks)
        self.v_inv_scales[layer_idx].copy_(1.0 / vs)

    def append_tokens(
        self,
        layer_idx: int,
        k_bhnd: torch.Tensor,
        v_bhnd: torch.Tensor,
        pos: int,
        *,
        backend: str = "triton",
    ) -> None:
        """Write ``[B, H_kv, N, D]`` K/V tokens into paged FP8 blocks at positions ``[pos, pos+N)``."""
        bsz, h_kv, seq_len, hd = k_bhnd.shape
        if pos + seq_len > self.max_seq_len:
            raise ValueError(f"PagedFP8KVCache overflow: {pos + seq_len} > {self.max_seq_len}")
        # [B, H_kv, N, D] -> [B*N, H_kv, D]
        k_thd = k_bhnd.permute(0, 2, 1, 3).reshape(bsz * seq_len, h_kv, hd).contiguous()
        v_thd = v_bhnd.permute(0, 2, 1, 3).reshape(bsz * seq_len, h_kv, hd).contiguous()
        if seq_len == 1:
            slots = self._decode_slot_buf
            for bi in range(bsz):
                slots[bi] = bi * self.blocks_per_seq * self.block_size + pos
        else:
            base = (
                torch.arange(bsz, device=k_bhnd.device, dtype=torch.int64)[:, None]
                * (self.blocks_per_seq * self.block_size)
            )
            offs = torch.arange(pos, pos + seq_len, device=k_bhnd.device, dtype=torch.int64)[None, :]
            slots = (base + offs).reshape(-1).contiguous()
        reshape_and_cache_paged(
            k_thd,
            v_thd,
            self.k_cache[layer_idx],
            self.v_cache[layer_idx],
            slots,
            k_scale=self.k_scales[layer_idx],
            v_scale=self.v_scales[layer_idx],
            backend=backend,
        )

    def memory_bytes(self) -> int:
        return (
            sum(t.numel() * t.element_size() for t in self.k_cache)
            + sum(t.numel() * t.element_size() for t in self.v_cache)
            + sum(t.numel() * t.element_size() for t in self.k_scales)
            + sum(t.numel() * t.element_size() for t in self.v_scales)
        )


def unpack_awq_gemm_to_marlin(
    qweight_i32: torch.Tensor,
    qzeros_i32: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-loss repack from official AutoAWQ-GEMM int32 format into triton_ops_lab Marlin W4A16.

    AutoAWQ-GEMM packs 8x 4-bit nibbles per ``int32`` in order ``[0, 2, 4, 6, 1, 3, 5, 7]``
    (logical column bit shifts ``[0, 16, 4, 20, 8, 24, 12, 28]``) with exact dequantization
    ``W = (q - qz) * scales = q * scales + (-qz * scales)``.
    """
    if qweight_i32.ndim != 2 or qzeros_i32.ndim != 2 or scales.ndim != 2:
        raise ValueError("Expected 2D (qweight, qzeros, scales) tensors")
    k, n_pack = qweight_i32.shape
    n = n_pack * 8
    if scales.shape != (k // group_size, n):
        raise ValueError(f"scales shape {tuple(scales.shape)} != ({k // group_size}, {n})")
    if qzeros_i32.shape != (k // group_size, n_pack):
        raise ValueError(f"qzeros shape {tuple(qzeros_i32.shape)} != ({k // group_size}, {n_pack})")

    target_dtype = scales.dtype if dtype is None else dtype
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=qweight_i32.device)
    q_u8 = ((qweight_i32.unsqueeze(-1) >> shifts) & 0x0F).reshape(k, n).to(torch.uint8)
    qz_u8 = ((qzeros_i32.unsqueeze(-1) >> shifts) & 0x0F).reshape(k // group_size, n)

    pack_k = min(32, group_size // 2)
    q_blk = q_u8.reshape(k // (2 * pack_k), 2, pack_k, n)
    qw_marlin = (q_blk[:, 0, :, :] | (q_blk[:, 1, :, :] << 4)).reshape(k // 2, n).contiguous()
    sc_out = scales.to(dtype=target_dtype).contiguous()
    zr_out = (-qz_u8.float() * sc_out.float()).to(dtype=target_dtype).contiguous()
    return qw_marlin, sc_out, zr_out


def hf_fused_causal_lm_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    chunk_size: int = 256,
    backend: str = "triton",
) -> torch.Tensor:
    """Compute exact shifted CausalLM cross-entropy loss via chunked ``fused_linear_cross_entropy``.

    Avoids materializing the full ``[B * (N - 1), V]`` FP32 logits tensor (saving >2.5 GB at
    ``N=2048, V=151936`` on Qwen3-8B).
    """
    if hidden_states.ndim != 3:
        raise ValueError(f"Expected 3D hidden_states [B, N, H], got {tuple(hidden_states.shape)}")
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids [B, N], got {tuple(input_ids.shape)}")
    if hidden_states.shape[1] < 2:
        raise ValueError("CausalLM shifted loss requires sequence length >= 2")
    shift_hidden = hidden_states[:, :-1, :].detach().reshape(-1, hidden_states.shape[-1]).contiguous()
    shift_labels = input_ids[:, 1:].detach().reshape(-1).to(device=hidden_states.device, dtype=torch.long).contiguous()
    use_be = backend if hidden_states.is_cuda else "reference"
    return fused_linear_cross_entropy(
        shift_hidden,
        lm_head_weight.detach(),
        shift_labels,
        bias=bias.detach() if bias is not None else None,
        ignore_index=ignore_index,
        chunk_size=chunk_size,
        backend=use_be,
    )


class _RealLayerWeights:
    """Packed per-layer weights supporting ``native``, ``w8a16``, and ``w4a16`` modes."""

    def __init__(
        self,
        *,
        norm1_w: torch.Tensor,
        norm2_w: torch.Tensor,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        b_qkv: torch.Tensor | None,
        b_o: torch.Tensor | None,
        weight_mode: str,
        # native weights [K, N]
        w_qkv: torch.Tensor | None = None,
        w_o: torch.Tensor | None = None,
        w_gate_up: torch.Tensor | None = None,
        w_down: torch.Tensor | None = None,
        # w8a16 tuples: (w_fp8 [K, N], scale [N])
        w8_qkv: tuple[torch.Tensor, torch.Tensor] | None = None,
        w8_o: tuple[torch.Tensor, torch.Tensor] | None = None,
        w8_gate_up: tuple[torch.Tensor, torch.Tensor] | None = None,
        w8_down: tuple[torch.Tensor, torch.Tensor] | None = None,
        # w4a16 tuples: (qweight [K//2, N], scales [K//G, N], zeros)
        w4_qkv: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        w4_o: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        w4_gate_up: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        w4_down: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    ) -> None:
        self.norm1_w = norm1_w
        self.norm2_w = norm2_w
        self.q_norm_w = q_norm_w
        self.k_norm_w = k_norm_w
        self.b_qkv = b_qkv
        self.b_o = b_o
        self.weight_mode = weight_mode
        self.w_qkv = w_qkv
        self.w_o = w_o
        self.w_gate_up = w_gate_up
        self.w_down = w_down
        self.w8_qkv = w8_qkv
        self.w8_o = w8_o
        self.w8_gate_up = w8_gate_up
        self.w8_down = w8_down
        self.w4_qkv = w4_qkv
        self.w4_o = w4_o
        self.w4_gate_up = w4_gate_up
        self.w4_down = w4_down

    def weight_bytes(self) -> int:
        total = 0
        for item in (
            self.norm1_w,
            self.norm2_w,
            self.q_norm_w,
            self.k_norm_w,
            self.b_qkv,
            self.b_o,
            self.w_qkv,
            self.w_o,
            self.w_gate_up,
            self.w_down,
        ):
            if item is not None:
                total += item.numel() * item.element_size()
        for tup in (
            self.w8_qkv,
            self.w8_o,
            self.w8_gate_up,
            self.w8_down,
            self.w4_qkv,
            self.w4_o,
            self.w4_gate_up,
            self.w4_down,
        ):
            if tup is not None:
                for t in tup:
                    if t is not None:
                        total += t.numel() * t.element_size()
        return total


def _linear_real(
    x_2d: torch.Tensor,
    *,
    weight_mode: str,
    w_native: torch.Tensor | None = None,
    w8: tuple[torch.Tensor, torch.Tensor] | None = None,
    w4: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    group_size: int = 128,
    prefill_gemm: str = "triton",
) -> torch.Tensor:
    """Dispatch real-model linear projection across native / W8A16 / W4A16 on CUDA or CPU."""
    m = x_2d.shape[0]
    use_cuda = x_2d.is_cuda

    if weight_mode == "w4a16":
        assert w4 is not None
        qw, sc, zr = w4
        if use_cuda:
            return matmul_w4a16(
                x_2d,
                qw,
                sc,
                zr,
                group_size=group_size,
                bias=bias,
                residual=residual,
                backend="triton",
            )
        return matmul_w4a16(
            x_2d,
            qw,
            sc,
            zr,
            group_size=group_size,
            bias=bias,
            residual=residual,
            backend="reference",
        )

    if weight_mode == "w8a16":
        assert w8 is not None
        wf8, sc = w8
        if use_cuda and m <= 16 and x_2d.dtype in (torch.float16, torch.bfloat16):
            return gemv(x_2d, wf8, bias=bias, residual=residual, scale_b=sc, backend="triton")
        # Prefill (M > 16) or CPU: transient layer-local dequantization (no persistent BF16 copy).
        w_deq = wf8.to(x_2d.dtype) * sc.to(x_2d.dtype)[None, :]
        if use_cuda and prefill_gemm == "triton":
            return matmul(x_2d, w_deq, bias=bias, residual=residual, backend="triton", variant="fused")
        out = torch.mm(x_2d, w_deq)
        if bias is not None:
            out = out + bias
        return out + residual if residual is not None else out

    assert w_native is not None
    if use_cuda:
        if m <= 16 and x_2d.shape[1] >= 128 and x_2d.dtype in (torch.float16, torch.bfloat16):
            return gemv(x_2d, w_native, bias=bias, residual=residual, backend="triton")
        if prefill_gemm == "triton":
            return matmul(x_2d, w_native, bias=bias, residual=residual, backend="triton", variant="fused")
    out = torch.mm(x_2d, w_native)
    if bias is not None:
        out = out + bias
    return out + residual if residual is not None else out


def _apply_qk_norm_rope_no_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply optional QK-RMSNorm + RoPE on ``[B, H, N, D]`` tensors without writing a cache."""
    if q_norm_w is not None and k_norm_w is not None:
        qw = q_norm_w + weight_offset if weight_offset != 0.0 else q_norm_w
        kw = k_norm_w + weight_offset if weight_offset != 0.0 else k_norm_w
        q_shape = q.shape
        k_shape = k.shape
        q = rmsnorm(q.reshape(-1, q_shape[-1]).contiguous(), weight=qw, eps=eps, backend=backend).view(q_shape)
        k = rmsnorm(k.reshape(-1, k_shape[-1]).contiguous(), weight=kw, eps=eps, backend=backend).view(k_shape)
    q_rot = rope(q, cos, sin, backend=backend)
    k_rot = rope(k, cos, sin, backend=backend)
    return q_rot, k_rot


class TritonCausalLMEngine:
    """Full-stack native Triton LLM engine loaded directly from real HuggingFace weights."""

    def __init__(
        self,
        cfg: RealHFConfig,
        *,
        embed_tokens_w: torch.Tensor,
        layers: list[_RealLayerWeights],
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        weight_mode: str = "native",
        group_size: int = 128,
        quant_lm_head: bool = False,
        lm_head_w8: tuple[torch.Tensor, torch.Tensor] | None = None,
        lm_head_w4: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        kv_cache_dtype: str = "auto",
        prefill_gemm: str = "triton",
    ) -> None:
        self.cfg = cfg
        self.embed_tokens_w = embed_tokens_w
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w
        self.rope_cos = rope_cos
        self.rope_sin = rope_sin
        self.weight_mode = weight_mode
        self.group_size = group_size
        self.quant_lm_head = quant_lm_head
        self.lm_head_w8 = lm_head_w8
        self.lm_head_w4 = lm_head_w4
        self.kv_cache_dtype = kv_cache_dtype
        self.prefill_gemm = prefill_gemm
        self.device = embed_tokens_w.device
        self.dtype = embed_tokens_w.dtype
        self._cpp_decode_cache: dict[tuple[Any, ...], Any] = {}

    @classmethod
    def from_hf_pretrained(
        cls,
        hf_model: nn.Module,
        *,
        max_seq_len: int = 2048,
        weight_mode: str = "native",
        quant_lm_head: bool = False,
        kv_cache_dtype: str = "auto",
        group_size: int = 128,
        symmetric_w4: bool = False,
        prefill_gemm: str = "triton",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> TritonCausalLMEngine:
        """Build a ``TritonCausalLMEngine`` directly from a loaded HuggingFace CausalLM."""
        if weight_mode not in {"native", "w8a16", "w4a16"}:
            raise ValueError(f"weight_mode must be native|w8a16|w4a16, got {weight_mode!r}")
        if kv_cache_dtype not in {"auto", "fp8"}:
            raise ValueError(f"kv_cache_dtype must be auto|fp8, got {kv_cache_dtype!r}")

        inner = getattr(hf_model, "model", hf_model)
        hf_cfg = hf_model.config
        hf_layers = inner.layers
        first_attn = hf_layers[0].self_attn

        target_device = (
            torch.device(device)
            if device is not None
            else next(hf_model.parameters()).device
        )
        target_dtype = dtype if dtype is not None else next(hf_model.parameters()).dtype

        head_dim = int(
            getattr(first_attn, "head_dim", None)
            or getattr(hf_cfg, "head_dim", None)
            or (hf_cfg.hidden_size // hf_cfg.num_attention_heads)
        )
        has_qk_norm = (
            getattr(first_attn, "q_norm", None) is not None
            and getattr(first_attn, "k_norm", None) is not None
        )
        model_type = str(getattr(hf_cfg, "model_type", "unknown"))
        qk_offset = 1.0 if "gemma" in model_type.lower() else 0.0
        has_qkv_bias = (
            first_attn.q_proj.bias is not None
            or first_attn.k_proj.bias is not None
            or first_attn.v_proj.bias is not None
        )
        has_o_bias = first_attn.o_proj.bias is not None
        eps = float(getattr(hf_cfg, "rms_norm_eps", 1e-6))

        cfg = RealHFConfig(
            model_name=str(getattr(hf_cfg, "_name_or_path", model_type)),
            model_type=model_type,
            hidden_size=int(hf_cfg.hidden_size),
            num_attention_heads=int(hf_cfg.num_attention_heads),
            num_key_value_heads=int(getattr(hf_cfg, "num_key_value_heads", hf_cfg.num_attention_heads)),
            head_dim=head_dim,
            intermediate_size=int(hf_cfg.intermediate_size),
            num_hidden_layers=len(hf_layers),
            vocab_size=int(hf_cfg.vocab_size),
            max_seq_len=int(max_seq_len),
            rms_norm_eps=eps,
            has_qk_norm=has_qk_norm,
            qk_norm_weight_offset=qk_offset,
            has_qkv_bias=has_qkv_bias,
            has_o_bias=has_o_bias,
            tie_word_embeddings=bool(getattr(hf_cfg, "tie_word_embeddings", False)),
        )

        def _prep(t: torch.Tensor) -> torch.Tensor:
            return t.detach().to(device=target_device, dtype=target_dtype).contiguous()

        def _pack_proj(w_out_in: torch.Tensor) -> Any:
            w_t = _prep(w_out_in).t().contiguous()  # [K, N]
            if weight_mode == "w8a16":
                return _quantize_weight_w8a16(w_t)
            if weight_mode == "w4a16":
                return pack_int4_weights(w_t, group_size=group_size, symmetric=symmetric_w4)
            return w_t

        embed_w = _prep(inner.embed_tokens.weight)
        final_norm_w = _prep(inner.norm.weight)
        if qk_offset != 0.0:
            final_norm_w = (final_norm_w + qk_offset).contiguous()

        lm_head_mod = getattr(hf_model, "lm_head", None)
        lm_head_w = _prep(lm_head_mod.weight) if lm_head_mod is not None else embed_w
        lm_head_w8 = None
        lm_head_w4 = None
        if quant_lm_head and weight_mode == "w8a16":
            lm_head_w8 = _quantize_weight_w8a16(lm_head_w.t().contiguous())
        elif quant_lm_head and weight_mode == "w4a16":
            lm_head_w4 = pack_int4_weights(
                lm_head_w.t().contiguous(), group_size=group_size, symmetric=symmetric_w4
            )

        rope_cos, rope_sin = extract_hf_rope_tables(
            hf_model, max_seq_len, head_dim, device=target_device, dtype=target_dtype
        )

        packed_layers: list[_RealLayerWeights] = []
        with torch.no_grad():
            for layer in hf_layers:
                attn = layer.self_attn
                mlp = layer.mlp
                n1 = _prep(layer.input_layernorm.weight)
                n2 = _prep(layer.post_attention_layernorm.weight)
                if qk_offset != 0.0:
                    n1 = (n1 + qk_offset).contiguous()
                    n2 = (n2 + qk_offset).contiguous()

                qn = _prep(attn.q_norm.weight) if has_qk_norm else None
                kn = _prep(attn.k_norm.weight) if has_qk_norm else None

                w_qkv_out_in = torch.cat(
                    [attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()],
                    dim=0,
                )
                w_gu_out_in = torch.cat(
                    [mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()], dim=0
                )

                b_qkv = None
                if has_qkv_bias:
                    bq = (
                        _prep(attn.q_proj.bias)
                        if attn.q_proj.bias is not None
                        else torch.zeros(cfg.q_proj_dim, device=target_device, dtype=target_dtype)
                    )
                    bk = (
                        _prep(attn.k_proj.bias)
                        if attn.k_proj.bias is not None
                        else torch.zeros(cfg.kv_proj_dim, device=target_device, dtype=target_dtype)
                    )
                    bv = (
                        _prep(attn.v_proj.bias)
                        if attn.v_proj.bias is not None
                        else torch.zeros(cfg.kv_proj_dim, device=target_device, dtype=target_dtype)
                    )
                    b_qkv = torch.cat([bq, bk, bv], dim=0).contiguous()
                b_o = _prep(attn.o_proj.bias) if attn.o_proj.bias is not None else None

                p_qkv = _pack_proj(w_qkv_out_in)
                p_o = _pack_proj(attn.o_proj.weight.detach())
                p_gu = _pack_proj(w_gu_out_in)
                p_down = _pack_proj(mlp.down_proj.weight.detach())

                lw_kwargs: dict[str, Any] = {
                    "norm1_w": n1,
                    "norm2_w": n2,
                    "q_norm_w": qn,
                    "k_norm_w": kn,
                    "b_qkv": b_qkv,
                    "b_o": b_o,
                    "weight_mode": weight_mode,
                }
                if weight_mode == "native":
                    lw_kwargs.update(w_qkv=p_qkv, w_o=p_o, w_gate_up=p_gu, w_down=p_down)
                elif weight_mode == "w8a16":
                    lw_kwargs.update(w8_qkv=p_qkv, w8_o=p_o, w8_gate_up=p_gu, w8_down=p_down)
                else:
                    lw_kwargs.update(w4_qkv=p_qkv, w4_o=p_o, w4_gate_up=p_gu, w4_down=p_down)
                packed_layers.append(_RealLayerWeights(**lw_kwargs))

        return cls(
            cfg,
            embed_tokens_w=embed_w,
            layers=packed_layers,
            final_norm_w=final_norm_w,
            lm_head_w=lm_head_w,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            weight_mode=weight_mode,
            group_size=group_size,
            quant_lm_head=quant_lm_head,
            lm_head_w8=lm_head_w8,
            lm_head_w4=lm_head_w4,
            kv_cache_dtype=kv_cache_dtype,
            prefill_gemm=prefill_gemm,
        )

    @classmethod
    def from_awq_pretrained(
        cls,
        model_dir: str | Path,
        *,
        max_seq_len: int = 2048,
        kv_cache_dtype: str = "auto",
        quant_lm_head: bool = False,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> TritonCausalLMEngine:
        """Load an official HuggingFace AutoAWQ-GEMM 4-bit checkpoint directly into Marlin W4A16.

        Requires only ``safetensors`` (zero ``autoawq`` dependency). Preserves exact pre-calibrated
        AWQ weights/scales/zeros with zero re-quantization loss.
        """
        from safetensors import safe_open

        root = Path(model_dir)
        cfg_json = json.loads((root / "config.json").read_text())
        qcfg = cfg_json.get("quantization_config") or {}
        if str(qcfg.get("quant_method", "")).lower() != "awq":
            raise ValueError(f"Expected AutoAWQ checkpoint, got quantization_config={qcfg!r}")
        group_size = int(qcfg.get("group_size", 128))
        target_device = torch.device(device)

        shards = sorted(glob.glob(str(root / "*.safetensors")))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {root}")
        key_to_shard: dict[str, str] = {}
        for sf in shards:
            with safe_open(sf, framework="pt", device="cpu") as f:
                for k in f.keys():
                    key_to_shard[k] = sf

        open_files = {sf: safe_open(sf, framework="pt", device="cpu") for sf in shards}

        def _get(name: str) -> torch.Tensor:
            return open_files[key_to_shard[name]].get_tensor(name)

        def _has(name: str) -> bool:
            return name in key_to_shard

        def _prep(name: str) -> torch.Tensor:
            return _get(name).to(device=target_device, dtype=dtype).contiguous()

        def _load_awq_proj(prefix: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            qw = _get(f"{prefix}.qweight").to(device=target_device)
            qz = _get(f"{prefix}.qzeros").to(device=target_device)
            sc = _get(f"{prefix}.scales").to(device=target_device)
            return unpack_awq_gemm_to_marlin(qw, qz, sc, group_size=group_size, dtype=dtype)

        def _cat_awq(projs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
            return (
                torch.cat([p[0] for p in projs], dim=1).contiguous(),
                torch.cat([p[1] for p in projs], dim=1).contiguous(),
                torch.cat([p[2] for p in projs], dim=1).contiguous(),
            )

        num_layers = int(cfg_json["num_hidden_layers"])
        hidden_size = int(cfg_json["hidden_size"])
        num_heads = int(cfg_json["num_attention_heads"])
        num_kv_heads = int(cfg_json.get("num_key_value_heads", num_heads))
        head_dim = int(cfg_json.get("head_dim", hidden_size // num_heads))
        inter = int(cfg_json["intermediate_size"])
        vocab_size = int(cfg_json["vocab_size"])
        eps = float(cfg_json.get("rms_norm_eps", 1e-6))
        model_type = str(cfg_json.get("model_type", "qwen3"))
        has_qk_norm = _has("model.layers.0.self_attn.q_norm.weight") and _has(
            "model.layers.0.self_attn.k_norm.weight"
        )
        qk_offset = 1.0 if "gemma" in model_type.lower() else 0.0
        has_qkv_bias = any(
            _has(f"model.layers.0.self_attn.{p}_proj.bias") for p in ("q", "k", "v")
        )
        has_o_bias = _has("model.layers.0.self_attn.o_proj.bias")
        tie_emb = bool(cfg_json.get("tie_word_embeddings", False))

        cfg = RealHFConfig(
            model_name=str(root),
            model_type=model_type,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=inter,
            num_hidden_layers=num_layers,
            vocab_size=vocab_size,
            max_seq_len=int(max_seq_len),
            rms_norm_eps=eps,
            has_qk_norm=has_qk_norm,
            qk_norm_weight_offset=qk_offset,
            has_qkv_bias=has_qkv_bias,
            has_o_bias=has_o_bias,
            tie_word_embeddings=tie_emb,
        )

        rp = cfg_json.get("rope_parameters") or {}
        rope_theta = float(rp.get("rope_theta", cfg_json.get("rope_theta", 1_000_000.0)))
        rope_cos, rope_sin = _make_rope_tables(max_seq_len, head_dim, base=rope_theta)
        rope_cos = rope_cos.to(device=target_device, dtype=dtype).contiguous()
        rope_sin = rope_sin.to(device=target_device, dtype=dtype).contiguous()

        embed_w = _prep("model.embed_tokens.weight")
        final_norm_w = _prep("model.norm.weight")
        if qk_offset != 0.0:
            final_norm_w = (final_norm_w + qk_offset).contiguous()
        lm_head_w = _prep("lm_head.weight") if _has("lm_head.weight") else embed_w
        lm_head_w4 = (
            pack_int4_weights(lm_head_w.t().contiguous(), group_size=group_size, symmetric=False)
            if quant_lm_head
            else None
        )

        packed_layers: list[_RealLayerWeights] = []
        with torch.no_grad():
            for i in range(num_layers):
                pfx = f"model.layers.{i}"
                n1 = _prep(f"{pfx}.input_layernorm.weight")
                n2 = _prep(f"{pfx}.post_attention_layernorm.weight")
                if qk_offset != 0.0:
                    n1 = (n1 + qk_offset).contiguous()
                    n2 = (n2 + qk_offset).contiguous()
                qn = _prep(f"{pfx}.self_attn.q_norm.weight") if has_qk_norm else None
                kn = _prep(f"{pfx}.self_attn.k_norm.weight") if has_qk_norm else None

                b_qkv = None
                if has_qkv_bias:
                    bq = (
                        _prep(f"{pfx}.self_attn.q_proj.bias")
                        if _has(f"{pfx}.self_attn.q_proj.bias")
                        else torch.zeros(cfg.q_proj_dim, device=target_device, dtype=dtype)
                    )
                    bk = (
                        _prep(f"{pfx}.self_attn.k_proj.bias")
                        if _has(f"{pfx}.self_attn.k_proj.bias")
                        else torch.zeros(cfg.kv_proj_dim, device=target_device, dtype=dtype)
                    )
                    bv = (
                        _prep(f"{pfx}.self_attn.v_proj.bias")
                        if _has(f"{pfx}.self_attn.v_proj.bias")
                        else torch.zeros(cfg.kv_proj_dim, device=target_device, dtype=dtype)
                    )
                    b_qkv = torch.cat([bq, bk, bv], dim=0).contiguous()
                b_o = _prep(f"{pfx}.self_attn.o_proj.bias") if _has(f"{pfx}.self_attn.o_proj.bias") else None

                w4_qkv = _cat_awq(
                    [
                        _load_awq_proj(f"{pfx}.self_attn.q_proj"),
                        _load_awq_proj(f"{pfx}.self_attn.k_proj"),
                        _load_awq_proj(f"{pfx}.self_attn.v_proj"),
                    ]
                )
                w4_o = _load_awq_proj(f"{pfx}.self_attn.o_proj")
                w4_gu = _cat_awq(
                    [
                        _load_awq_proj(f"{pfx}.mlp.gate_proj"),
                        _load_awq_proj(f"{pfx}.mlp.up_proj"),
                    ]
                )
                w4_down = _load_awq_proj(f"{pfx}.mlp.down_proj")
                packed_layers.append(
                    _RealLayerWeights(
                        norm1_w=n1,
                        norm2_w=n2,
                        q_norm_w=qn,
                        k_norm_w=kn,
                        b_qkv=b_qkv,
                        b_o=b_o,
                        weight_mode="w4a16",
                        w4_qkv=w4_qkv,
                        w4_o=w4_o,
                        w4_gate_up=w4_gu,
                        w4_down=w4_down,
                    )
                )

        return cls(
            cfg,
            embed_tokens_w=embed_w,
            layers=packed_layers,
            final_norm_w=final_norm_w,
            lm_head_w=lm_head_w,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            weight_mode="w4a16",
            group_size=group_size,
            quant_lm_head=quant_lm_head,
            lm_head_w4=lm_head_w4,
            kv_cache_dtype=kv_cache_dtype,
            prefill_gemm="triton",
        )

    def model_weight_bytes(self) -> int:
        total = (
            self.embed_tokens_w.numel() * self.embed_tokens_w.element_size()
            + self.final_norm_w.numel() * self.final_norm_w.element_size()
            + self.rope_cos.numel() * self.rope_cos.element_size()
            + self.rope_sin.numel() * self.rope_sin.element_size()
            + sum(layer.weight_bytes() for layer in self.layers)
        )
        if self.quant_lm_head and self.lm_head_w8 is not None:
            total += sum(t.numel() * t.element_size() for t in self.lm_head_w8)
        elif self.quant_lm_head and self.lm_head_w4 is not None:
            total += sum(t.numel() * t.element_size() for t in self.lm_head_w4 if t is not None)
        elif not self.cfg.tie_word_embeddings:
            total += self.lm_head_w.numel() * self.lm_head_w.element_size()
        return total

    def make_cache(
        self,
        batch_size: int = 1,
        *,
        max_seq_len: int | None = None,
        kv_cache_dtype: str | None = None,
        block_size: int = 32,
    ) -> StaticKVCache | PagedFP8KVCache:
        seq_cap = self.cfg.max_seq_len if max_seq_len is None else int(max_seq_len)
        mode = self.kv_cache_dtype if kv_cache_dtype is None else kv_cache_dtype
        if mode == "fp8":
            return PagedFP8KVCache(
                self.cfg.num_hidden_layers,
                batch_size,
                self.cfg.num_key_value_heads,
                seq_cap,
                self.cfg.head_dim,
                block_size=block_size,
                device=self.device,
            )
        return StaticKVCache(
            self.cfg.num_hidden_layers,
            batch_size,
            self.cfg.num_key_value_heads,
            seq_cap,
            self.cfg.head_dim,
            device=self.device,
            dtype=self.dtype,
        )

    def _project_lm_head(self, hidden_2d: torch.Tensor) -> torch.Tensor:
        if self.quant_lm_head and self.weight_mode == "w4a16" and self.lm_head_w4 is not None:
            return _linear_real(
                hidden_2d,
                weight_mode="w4a16",
                w4=self.lm_head_w4,
                group_size=self.group_size,
                prefill_gemm=self.prefill_gemm,
            )
        if self.quant_lm_head and self.weight_mode == "w8a16" and self.lm_head_w8 is not None:
            return _linear_real(
                hidden_2d,
                weight_mode="w8a16",
                w8=self.lm_head_w8,
                prefill_gemm=self.prefill_gemm,
            )
        return F.linear(hidden_2d, self.lm_head_w)

    @torch.no_grad()
    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        kv_cache: StaticKVCache | PagedFP8KVCache | None = None,
        pos: int = 0,
        *,
        use_cpp_decode: bool = True,
        clone_cpp_out: bool = True,
    ) -> torch.Tensor:
        """Run embeddings + all transformer layers + final RMSNorm -> ``[B, N, H]``."""
        bsz, seq_len = input_ids.shape
        cfg = self.cfg
        d = cfg.hidden_size
        q_dim = cfg.q_proj_dim
        kv_dim = cfg.kv_proj_dim
        h_q = cfg.num_attention_heads
        h_kv = cfg.num_key_value_heads
        hd = cfg.head_dim

        # Fast path: single-call C++ CubinSequence for B=1, N=1 decode (StaticKVCache OR PagedFP8KVCache!).
        if (
            use_cpp_decode
            and bsz == 1
            and seq_len == 1
            and isinstance(kv_cache, (StaticKVCache, PagedFP8KVCache))
            and self.device.type == "cuda"
            and self.dtype in (torch.float16, torch.bfloat16)
            and "TRITON_LAB_CAPTURE_DIR" not in os.environ
            and os.environ.get("TRITON_LAB_DISABLE_CPP_FAST_DISPATCH") != "1"
        ):
            from ..kernels.cpp_launcher import is_available as _cpp_avail

            if _cpp_avail():
                if isinstance(kv_cache, StaticKVCache):
                    cache_key = (
                        "static",
                        kv_cache.k[0].data_ptr(),
                        kv_cache.v[0].data_ptr(),
                        kv_cache.max_seq_len,
                        self.dtype,
                        self.weight_mode,
                    )
                else:
                    cache_key = (
                        "paged_fp8",
                        kv_cache.k_cache[0].data_ptr(),
                        kv_cache.v_cache[0].data_ptr(),
                        kv_cache.max_seq_len,
                        self.dtype,
                        self.weight_mode,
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
                        if isinstance(kv_cache, StaticKVCache):
                            runner = prepare_real_llm_decode_cpp(self, kv_cache)
                        else:
                            runner = prepare_real_llm_paged_fp8_decode_cpp(self, kv_cache)
                        self._cpp_decode_cache[cache_key] = runner
                if runner is not None:
                    tok_1d = input_ids.reshape(1)
                    torch.index_select(self.embed_tokens_w, 0, tok_1d, out=runner.x_in)
                    out_h = runner(runner.x_in, pos)
                    return out_h.clone() if clone_cpp_out else out_h

        be = "triton" if self.device.type == "cuda" else "reference"
        x = F.embedding(input_ids, self.embed_tokens_w).reshape(bsz * seq_len, d)
        res: torch.Tensor = x
        down_out: torch.Tensor | None = None
        pre_normed: torch.Tensor | None = None
        end = pos + seq_len

        for layer_idx, layer in enumerate(self.layers):
            if down_out is None:
                h = rmsnorm(res, weight=layer.norm1_w, eps=cfg.rms_norm_eps, backend=be)
            else:
                h, res = residual_rmsnorm(
                    down_out, res, weight=layer.norm1_w, eps=cfg.rms_norm_eps, backend=be
                )
            pre_normed = h

            qkv = _linear_real(
                pre_normed,
                weight_mode=self.weight_mode,
                w_native=layer.w_qkv,
                w8=layer.w8_qkv,
                w4=layer.w4_qkv,
                bias=layer.b_qkv,
                group_size=self.group_size,
                prefill_gemm=self.prefill_gemm,
            )
            q = qkv[:, :q_dim].view(bsz, seq_len, h_q, hd).transpose(1, 2)
            k = qkv[:, q_dim : q_dim + kv_dim].view(bsz, seq_len, h_kv, hd).transpose(1, 2)
            v = qkv[:, q_dim + kv_dim :].view(bsz, seq_len, h_kv, hd).transpose(1, 2)

            if isinstance(kv_cache, StaticKVCache):
                if end > kv_cache.max_seq_len:
                    raise ValueError(f"KV cache overflow: {end} > {kv_cache.max_seq_len}")
                if cfg.has_qk_norm:
                    assert layer.q_norm_w is not None and layer.k_norm_w is not None
                    q_rot = qk_norm_rope_and_cache(
                        q,
                        k,
                        v,
                        layer.q_norm_w,
                        layer.k_norm_w,
                        kv_cache.k[layer_idx],
                        kv_cache.v[layer_idx],
                        self.rope_cos,
                        self.rope_sin,
                        pos,
                        eps=cfg.rms_norm_eps,
                        weight_offset=cfg.qk_norm_weight_offset,
                        backend=be,
                    )
                else:
                    q_rot = rope_and_cache_update(
                        q,
                        k,
                        v,
                        kv_cache.k[layer_idx],
                        kv_cache.v[layer_idx],
                        self.rope_cos,
                        self.rope_sin,
                        pos,
                        apply_rope=True,
                        backend=be,
                    )
                k_full = kv_cache.k[layer_idx][:, :, :end, :]
                v_full = kv_cache.v[layer_idx][:, :, :end, :]
                attn_out = gqa_attention(
                    q_rot, k_full, v_full, causal=(seq_len > 1), backend=be, out_layout="bnhd"
                )
                attn_2d = attn_out.transpose(1, 2).reshape(bsz * seq_len, q_dim)
            elif isinstance(kv_cache, PagedFP8KVCache):
                cos_s = self.rope_cos[pos:end]
                sin_s = self.rope_sin[pos:end]
                q_rot, k_rot = _apply_qk_norm_rope_no_cache(
                    q,
                    k,
                    cos_s,
                    sin_s,
                    q_norm_w=layer.q_norm_w,
                    k_norm_w=layer.k_norm_w,
                    eps=cfg.rms_norm_eps,
                    weight_offset=cfg.qk_norm_weight_offset,
                    backend=be,
                )
                if pos == 0:
                    kv_cache.calibrate_layer_scales(layer_idx, k_rot, v)
                kv_cache.append_tokens(layer_idx, k_rot, v, pos, backend=be)
                if seq_len > 1 and pos == 0:
                    attn_out = gqa_attention(
                        q_rot, k_rot, v, causal=True, backend=be, out_layout="bnhd"
                    )
                    attn_2d = attn_out.transpose(1, 2).reshape(bsz * seq_len, q_dim)
                else:
                    kv_cache.seq_lens.fill_(end)
                    attn_out = gqa_paged_decode(
                        q_rot,
                        kv_cache.k_cache[layer_idx],
                        kv_cache.v_cache[layer_idx],
                        kv_cache.block_table,
                        kv_cache.seq_lens,
                        k_scale=kv_cache.k_scales[layer_idx],
                        v_scale=kv_cache.v_scales[layer_idx],
                        backend=be,
                    )
                    attn_2d = attn_out.transpose(1, 2).contiguous().reshape(bsz * seq_len, q_dim)
            else:
                cos_s = self.rope_cos[pos:end]
                sin_s = self.rope_sin[pos:end]
                q_rot, k_rot = _apply_qk_norm_rope_no_cache(
                    q,
                    k,
                    cos_s,
                    sin_s,
                    q_norm_w=layer.q_norm_w,
                    k_norm_w=layer.k_norm_w,
                    eps=cfg.rms_norm_eps,
                    weight_offset=cfg.qk_norm_weight_offset,
                    backend=be,
                )
                attn_out = gqa_attention(
                    q_rot, k_rot, v, causal=(seq_len > 1), backend=be, out_layout="bnhd"
                )
                attn_2d = attn_out.transpose(1, 2).reshape(bsz * seq_len, q_dim)

            o_out = _linear_real(
                attn_2d,
                weight_mode=self.weight_mode,
                w_native=layer.w_o,
                w8=layer.w8_o,
                w4=layer.w4_o,
                bias=layer.b_o,
                group_size=self.group_size,
                prefill_gemm=self.prefill_gemm,
            )
            h2, res = residual_rmsnorm(
                o_out, res, weight=layer.norm2_w, eps=cfg.rms_norm_eps, backend=be
            )

            if (
                bsz * seq_len == 1
                and self.device.type == "cuda"
                and self.weight_mode in {"native", "w8a16"}
                and self.dtype in (torch.float16, torch.bfloat16)
            ):
                if self.weight_mode == "w8a16":
                    assert layer.w8_gate_up is not None
                    w_gu, s_gu = layer.w8_gate_up
                else:
                    assert layer.w_gate_up is not None
                    w_gu, s_gu = layer.w_gate_up, None
                ffn = gemv_swiglu(h2, w_gu, scale_gu=s_gu, backend="triton")
            else:
                gu = _linear_real(
                    h2,
                    weight_mode=self.weight_mode,
                    w_native=layer.w_gate_up,
                    w8=layer.w8_gate_up,
                    w4=layer.w4_gate_up,
                    group_size=self.group_size,
                    prefill_gemm=self.prefill_gemm,
                )
                ffn = swiglu_packed(gu, backend=be)

            down_out = _linear_real(
                ffn,
                weight_mode=self.weight_mode,
                w_native=layer.w_down,
                w8=layer.w8_down,
                w4=layer.w4_down,
                group_size=self.group_size,
                prefill_gemm=self.prefill_gemm,
            )

        assert down_out is not None
        final_y, _ = residual_rmsnorm(
            down_out, res, weight=self.final_norm_w, eps=cfg.rms_norm_eps, backend=be
        )
        return final_y.view(bsz, seq_len, d)

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        kv_cache: StaticKVCache | PagedFP8KVCache | None = None,
        *,
        pos: int = 0,
        return_all_logits: bool = False,
    ) -> tuple[torch.Tensor, StaticKVCache | PagedFP8KVCache]:
        """Run prompt prefill, populate ``kv_cache``, and return ``(logits, kv_cache)``."""
        bsz, seq_len = input_ids.shape
        cache = self.make_cache(bsz) if kv_cache is None else kv_cache
        hidden = self.forward_hidden(input_ids, kv_cache=cache, pos=pos)
        if return_all_logits:
            logits = self._project_lm_head(hidden.reshape(bsz * seq_len, self.cfg.hidden_size)).view(
                bsz, seq_len, self.cfg.vocab_size
            )
        else:
            logits = self._project_lm_head(hidden[:, -1, :]).view(bsz, 1, self.cfg.vocab_size)
        return logits, cache

    @torch.no_grad()
    def decode_step(
        self,
        token_ids: torch.Tensor,
        kv_cache: StaticKVCache | PagedFP8KVCache,
        pos: int,
        *,
        use_cpp_decode: bool = True,
    ) -> torch.Tensor:
        """Run one autoregressive decode step ``[B, 1]`` -> ``logits [B, 1, V]``."""
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(1)
        hidden = self.forward_hidden(
            token_ids, kv_cache=kv_cache, pos=pos, use_cpp_decode=use_cpp_decode, clone_cpp_out=False
        )
        return self._project_lm_head(hidden[:, 0, :]).view(token_ids.shape[0], 1, self.cfg.vocab_size)

    @torch.no_grad()
    def sample_next_token(
        self,
        logits: torch.Tensor,
        *,
        temperature: float = 0.0,
        top_k: int | None = 20,
        top_p: float = 0.95,
    ) -> torch.Tensor:
        """Sample next token ID ``[B]`` using triton_ops_lab large-vocab sampling kernels."""
        logits_2d = logits[:, -1, :] if logits.ndim == 3 else logits
        be = "triton" if logits_2d.is_cuda else "reference"
        if temperature <= 0.0:
            return fused_argmax_logits(logits_2d, backend=be)
        return fused_top_k_top_p_sample(
            logits_2d, top_k=top_k, top_p=top_p, temperature=temperature, backend=be
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int | None = 20,
        top_p: float = 0.95,
        eos_token_id: int | None = None,
        stop_on_eos: bool = True,
        kv_cache: StaticKVCache | PagedFP8KVCache | None = None,
        use_cpp_decode: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Full autoregressive generation returning ``(full_token_ids, timing_stats)``."""
        if max_new_tokens <= 0:
            return input_ids, {"ttft_ms": 0.0, "decode_ms": 0.0, "tpot_ms": 0.0, "decode_tok_s": 0.0}
        bsz, prompt_len = input_ids.shape
        cache = (
            self.make_cache(bsz, max_seq_len=max(self.cfg.max_seq_len, prompt_len + max_new_tokens + 4))
            if kv_cache is None
            else kv_cache
        )
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        logits, cache = self.prefill(input_ids, kv_cache=cache, pos=0)
        next_tok = self.sample_next_token(logits, temperature=temperature, top_k=top_k, top_p=top_p)
        if is_cuda:
            torch.cuda.synchronize(self.device)
        t_prefill = time.perf_counter()

        generated: list[torch.Tensor] = [next_tok]
        if stop_on_eos and eos_token_id is not None and bsz == 1 and int(next_tok.item()) == eos_token_id:
            full_ids = torch.cat([input_ids, next_tok.view(1, 1)], dim=1)
            ttft_ms = (t_prefill - t0) * 1e3
            return full_ids, {
                "prompt_len": prompt_len,
                "generated_tokens": 1,
                "ttft_ms": ttft_ms,
                "decode_ms": 0.0,
                "tpot_ms": 0.0,
                "decode_tok_s": 0.0,
                "total_ms": ttft_ms,
            }

        t_dec0 = time.perf_counter()
        cur_pos = prompt_len
        for _ in range(max_new_tokens - 1):
            step_logits = self.decode_step(next_tok, cache, cur_pos, use_cpp_decode=use_cpp_decode)
            next_tok = self.sample_next_token(
                step_logits, temperature=temperature, top_k=top_k, top_p=top_p
            )
            generated.append(next_tok)
            cur_pos += 1
            if stop_on_eos and eos_token_id is not None and bsz == 1:
                if int(next_tok.item()) == eos_token_id:
                    break
        if is_cuda:
            torch.cuda.synchronize(self.device)
        t_dec1 = time.perf_counter()

        gen_tensor = torch.stack(generated, dim=1)  # [B, T_gen]
        full_ids = torch.cat([input_ids, gen_tensor], dim=1)
        ttft_ms = (t_prefill - t0) * 1e3
        decode_steps = len(generated) - 1
        decode_ms = (t_dec1 - t_dec0) * 1e3
        tpot_ms = (decode_ms / decode_steps) if decode_steps > 0 else 0.0
        decode_tok_s = (1000.0 / tpot_ms) if tpot_ms > 0.0 else 0.0
        return full_ids, {
            "prompt_len": prompt_len,
            "generated_tokens": len(generated),
            "decode_steps": decode_steps,
            "ttft_ms": round(ttft_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "tpot_ms": round(tpot_ms, 4),
            "decode_tok_s": round(decode_tok_s, 2),
            "total_ms": round((t_dec1 - t0) * 1e3, 3),
        }

    @torch.no_grad()
    def compute_loss_and_ppl(
        self,
        input_ids: torch.Tensor,
        *,
        chunk_size: int = 256,
        ignore_index: int = -100,
    ) -> dict[str, float | int]:
        """Evaluate exact CausalLM NLL and Perplexity via chunked ``fused_linear_cross_entropy``."""
        hidden = self.forward_hidden(input_ids, kv_cache=None, pos=0)
        loss = hf_fused_causal_lm_loss(
            hidden,
            self.lm_head_w,
            input_ids,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
            backend="triton" if self.device.type == "cuda" else "reference",
        )
        loss_val = float(loss.item())
        return {
            "loss": loss_val,
            "ppl": math.exp(min(loss_val, 20.0)),
            "num_tokens": int(input_ids.numel() - input_ids.shape[0]),
        }


def prepare_real_llm_decode_cpp(
    engine: TritonCausalLMEngine,
    kv_cache: StaticKVCache,
    *,
    num_splits: int = 16,
):
    """Compile ALL layers of a real ``TritonCausalLMEngine`` into ONE C++ ``CubinSequence`` call.

    Supports ``native`` (BF16/FP16), ``w8a16`` (FP8 2x), and ``w4a16`` (Marlin INT4 4x) weights,
    including Qwen3/Gemma-3 fused QK-Norm+RoPE+Cache and Qwen2.5 QKV biases.
    """
    import triton

    from ..kernels.cpp_launcher import (
        current_cuda_stream_ptr,
        ensure_extension,
        wrap_compiled_with_cpp,
    )
    from ..kernels.gemv import bind_gemv_m1_fixed_out, bind_gemv_swiglu_m1_fixed_out
    from ..kernels.gqa import LOG2E, _gqa_decode_grouped_stage1
    from ..kernels.launch import bind_compiled_kernel, has_approx_fdiv, runtime_arg_indices
    from ..kernels.quant_w4a16 import bind_w4a16_m1_fixed_out
    from ..kernels.rmsnorm import bind_residual_rmsnorm_fixed_out, bind_rmsnorm_fixed_out
    from ..kernels.rope import bind_qk_norm_rope_and_cache_fixed_out, bind_rope_and_cache_fixed_out
    from ..kernels.serving_attention import _decode_splitkv_reduce
    from ..kernels.swiglu import bind_swiglu_packed_fixed_out

    ext = ensure_extension()
    cfg = engine.cfg
    d = cfg.hidden_size
    q_dim = cfg.q_proj_dim
    kv_dim = cfg.kv_proj_dim
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    inter = cfg.intermediate_size
    group_size = h_q // h_kv
    device = kv_cache.k[0].device
    dtype = kv_cache.k[0].dtype

    x_in = torch.empty((1, d), device=device, dtype=dtype)
    res_buf = torch.empty((1, d), device=device, dtype=dtype)
    h_buf = torch.empty((1, d), device=device, dtype=dtype)
    qkv_buf = torch.empty((1, q_dim + 2 * kv_dim), device=device, dtype=dtype)
    q_rot_buf = torch.empty((1, h_q, 1, hd), device=device, dtype=dtype)
    attn_bnhd = torch.empty((1, 1, h_q, hd), device=device, dtype=dtype)
    attn_out_3d = attn_bnhd.view(1, h_q, hd)
    attn_2d = attn_bnhd.view(1, q_dim)
    o_buf = torch.empty((1, d), device=device, dtype=dtype)
    x1_buf = torch.empty((1, d), device=device, dtype=dtype)
    h2_buf = torch.empty((1, d), device=device, dtype=dtype)
    gu_buf = (
        torch.empty((1, 2 * inter), device=device, dtype=dtype)
        if engine.weight_mode == "w4a16"
        else None
    )
    ffn_buf = torch.empty((1, inter), device=device, dtype=dtype)
    down_buf = torch.empty((1, d), device=device, dtype=dtype)
    final_out = torch.empty((1, d), device=device, dtype=dtype)

    # Single shared FP32 split-K scratch buffer reused across all 36 layers in W4A16 mode.
    max_w4_n = max(q_dim + 2 * kv_dim, 2 * inter, d)
    shared_w4_partial = (
        torch.empty((8 * max_w4_n,), device=device, dtype=torch.float32)
        if engine.weight_mode == "w4a16"
        else None
    )

    q_view = qkv_buf[:, :q_dim].view(1, 1, h_q, hd).transpose(1, 2)
    k_view = qkv_buf[:, q_dim : q_dim + kv_dim].view(1, 1, h_kv, hd).transpose(1, 2)
    v_view = qkv_buf[:, q_dim + kv_dim :].view(1, 1, h_kv, hd).transpose(1, 2)

    ns = max(1, min(int(num_splits), 32))
    write_direct = ns == 1
    o_part = torch.empty((h_q, ns, hd), device=device, dtype=torch.float32)
    lse_part = torch.empty((h_q, ns), device=device, dtype=torch.float32)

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

    cpp_wraps: list[Any] = []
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
        gu_buf,
        ffn_buf,
        down_buf,
        final_out,
        o_part,
        lse_part,
        shared_w4_partial,
    ]
    pos_slots: list[tuple[int, int]] = []
    nkv_slots: list[tuple[int, int]] = []
    first_x_slots: list[tuple[int, int]] = []

    def _add(py_k):
        w = wrap_compiled_with_cpp(py_k)
        idx = len(cpp_wraps)
        cpp_wraps.append(w)
        return idx, py_k

    def _bind_linear(a_buf, out_buf, *, w_nat, w8, w4, bias=None):
        if engine.weight_mode == "w4a16":
            qw, sc, zr = w4
            ks, ka = bind_w4a16_m1_fixed_out(
                a_buf,
                qw,
                sc,
                zr,
                out_buf,
                group_size=engine.group_size,
                bias=bias,
                partial_buf=shared_w4_partial,
            )
            keepalive.append(ka)
            for pk in ks:
                _add(pk)
            return
        if engine.weight_mode == "w8a16":
            w_t, sc = w8
        else:
            w_t, sc = w_nat, None
        ks, ka = bind_gemv_m1_fixed_out(a_buf, w_t, out_buf, bias=bias, scale_b=sc)
        keepalive.append(ka)
        for pk in ks:
            _add(pk)

    for layer_idx, layer in enumerate(engine.layers):
        # 1. Layer entry norm (layer 0 reads x_in; layer i>0 fuses residual+RMSNorm from down_buf + x1_buf)
        if layer_idx == 0:
            k_n1 = bind_rmsnorm_fixed_out(x_in, h_buf, weight=layer.norm1_w, eps=cfg.rms_norm_eps)
            k_idx, pk = _add(k_n1)
            rt = runtime_arg_indices(pk.jit_fn, pk.compiled, len(pk.full_args))
            first_x_slots.append((k_idx, rt.index(0)))
            res_for_attn = x_in
        else:
            k_n1 = bind_residual_rmsnorm_fixed_out(
                down_buf, x1_buf, h_buf, res_buf, weight=layer.norm1_w, eps=cfg.rms_norm_eps
            )
            _add(k_n1)
            res_for_attn = res_buf

        # 2. Packed QKV linear
        _bind_linear(
            h_buf, qkv_buf, w_nat=layer.w_qkv, w8=layer.w8_qkv, w4=layer.w4_qkv, bias=layer.b_qkv
        )

        # 3. Fused QK-Norm + RoPE + Static KV Cache Append (dynamic POS slot!)
        if cfg.has_qk_norm:
            assert layer.q_norm_w is not None and layer.k_norm_w is not None
            k_rc = bind_qk_norm_rope_and_cache_fixed_out(
                q_view,
                k_view,
                v_view,
                layer.q_norm_w,
                layer.k_norm_w,
                q_rot_buf,
                kv_cache.k[layer_idx],
                kv_cache.v[layer_idx],
                engine.rope_cos,
                engine.rope_sin,
                warmup_pos,
                eps=cfg.rms_norm_eps,
                weight_offset=cfg.qk_norm_weight_offset,
            )
            pos_arg_idx = 10
        else:
            k_rc = bind_rope_and_cache_fixed_out(
                q_view,
                k_view,
                v_view,
                q_rot_buf,
                kv_cache.k[layer_idx],
                kv_cache.v[layer_idx],
                engine.rope_cos,
                engine.rope_sin,
                warmup_pos,
                apply_rope=True,
            )
            pos_arg_idx = 8
        rc_idx, pk_rc = _add(k_rc)
        rt_rc = runtime_arg_indices(pk_rc.jit_fn, pk_rc.compiled, len(pk_rc.full_args))
        pos_slots.append((rc_idx, rt_rc.index(pos_arg_idx)))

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
            label=f"real-llm-l{layer_idx}-attn-s1",
            out_index=None,
        )
        s1_idx, pk_s1 = _add(k_s1)
        rt_s1 = runtime_arg_indices(pk_s1.jit_fn, pk_s1.compiled, len(pk_s1.full_args))
        nkv_slots.append((s1_idx, rt_s1.index(8)))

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
                label=f"real-llm-l{layer_idx}-attn-s2",
                out_index=None,
            )
            _add(k_s2)

        # 5. O-proj -> Fused Residual + Post-Attention RMSNorm
        _bind_linear(attn_2d, o_buf, w_nat=layer.w_o, w8=layer.w8_o, w4=layer.w4_o, bias=layer.b_o)
        k_n2 = bind_residual_rmsnorm_fixed_out(
            o_buf, res_for_attn, h2_buf, x1_buf, weight=layer.norm2_w, eps=cfg.rms_norm_eps
        )
        n2_idx, pk_n2 = _add(k_n2)
        if layer_idx == 0:
            rt_n2 = runtime_arg_indices(pk_n2.jit_fn, pk_n2.compiled, len(pk_n2.full_args))
            first_x_slots.append((n2_idx, rt_n2.index(1)))

        # 6. FFN: Gate+Up+SwiGLU -> Down
        if engine.weight_mode == "w4a16":
            assert gu_buf is not None
            _bind_linear(h2_buf, gu_buf, w_nat=None, w8=None, w4=layer.w4_gate_up)
            _add(bind_swiglu_packed_fixed_out(gu_buf, ffn_buf))
        else:
            if engine.weight_mode == "w8a16":
                assert layer.w8_gate_up is not None
                w_gu, s_gu = layer.w8_gate_up
            else:
                assert layer.w_gate_up is not None
                w_gu, s_gu = layer.w_gate_up, None
            ks_ffn, ka_ffn = bind_gemv_swiglu_m1_fixed_out(h2_buf, w_gu, ffn_buf, scale_gu=s_gu)
            keepalive.append(ka_ffn)
            for pk in ks_ffn:
                _add(pk)

        _bind_linear(ffn_buf, down_buf, w_nat=layer.w_down, w8=layer.w8_down, w4=layer.w4_down)

    # Final fused Residual + RMSNorm
    k_fin = bind_residual_rmsnorm_fixed_out(
        down_buf, x1_buf, final_out, res_buf, weight=engine.final_norm_w, eps=cfg.rms_norm_eps
    )
    _add(k_fin)

    seq = ext.CubinSequence([w.cpp_kernel for w in cpp_wraps])
    keepalive.append(cpp_wraps)
    dev_idx = 0 if device.index is None else int(device.index)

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

    invoke.x_in = x_in
    invoke.kernel_count = len(cpp_wraps)
    invoke.cpp_sequence = seq
    invoke._keepalive = keepalive
    return invoke


def prepare_real_llm_paged_fp8_decode_cpp(
    engine: TritonCausalLMEngine,
    paged_cache: PagedFP8KVCache,
    *,
    num_splits: int = 16,
):
    """Compile ALL layers of ``TritonCausalLMEngine`` with 2x ``PagedFP8KVCache`` into ONE C++ call.

    Combines:
      - ``native`` (BF16/FP16), ``w8a16`` (2x FP8), or ``w4a16`` (4x Marlin/AWQ INT4) weights
      - Fused QK-Norm + RoPE (writing 1-token rotated K/V via ``cache_at_zero=True``)
      - Online FP8 paged KV append (``reshape_and_cache_paged``)
      - Head-Grouped TC Split-KV Paged FP8 Decode (``gqa_paged_decode``, zero-I2F sm_80)
    with zero Python loop overhead and zero per-token D2H sync (updates ``pos``, ``slot_ptr``,
    and ``seqlen_ptr`` in-place in C++).
    """
    from ..kernels.cpp_launcher import (
        current_cuda_stream_ptr,
        ensure_extension,
        wrap_compiled_with_cpp,
    )
    from ..kernels.gemv import bind_gemv_m1_fixed_out, bind_gemv_swiglu_m1_fixed_out
    from ..kernels.launch import runtime_arg_indices
    from ..kernels.quant_w4a16 import bind_w4a16_m1_fixed_out
    from ..kernels.rmsnorm import bind_residual_rmsnorm_fixed_out, bind_rmsnorm_fixed_out
    from ..kernels.rope import bind_qk_norm_rope_and_cache_fixed_out, bind_rope_and_cache_fixed_out
    from ..kernels.serving_attention import (
        bind_gqa_paged_decode_fixed_out,
        bind_reshape_and_cache_paged_fixed_out,
    )
    from ..kernels.swiglu import bind_swiglu_packed_fixed_out

    ext = ensure_extension()
    cfg = engine.cfg
    d = cfg.hidden_size
    q_dim = cfg.q_proj_dim
    kv_dim = cfg.kv_proj_dim
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    inter = cfg.intermediate_size
    device = engine.device
    dtype = engine.dtype

    x_in = torch.empty((1, d), device=device, dtype=dtype)
    res_buf = torch.empty((1, d), device=device, dtype=dtype)
    h_buf = torch.empty((1, d), device=device, dtype=dtype)
    qkv_buf = torch.empty((1, q_dim + 2 * kv_dim), device=device, dtype=dtype)
    q_rot_buf = torch.empty((1, h_q, 1, hd), device=device, dtype=dtype)
    k_1tok = torch.empty((1, h_kv, 1, hd), device=device, dtype=dtype)
    v_1tok = torch.empty((1, h_kv, 1, hd), device=device, dtype=dtype)
    k_1tok_thd = k_1tok.view(1, h_kv, hd)
    v_1tok_thd = v_1tok.view(1, h_kv, hd)
    attn_bnhd = torch.empty((1, 1, h_q, hd), device=device, dtype=dtype)
    attn_out_3d = attn_bnhd.view(1, h_q, hd)
    attn_2d = attn_bnhd.view(1, q_dim)
    o_buf = torch.empty((1, d), device=device, dtype=dtype)
    x1_buf = torch.empty((1, d), device=device, dtype=dtype)
    h2_buf = torch.empty((1, d), device=device, dtype=dtype)
    gu_buf = (
        torch.empty((1, 2 * inter), device=device, dtype=dtype)
        if engine.weight_mode == "w4a16"
        else None
    )
    ffn_buf = torch.empty((1, inter), device=device, dtype=dtype)
    down_buf = torch.empty((1, d), device=device, dtype=dtype)
    final_out = torch.empty((1, d), device=device, dtype=dtype)

    max_w4_n = max(q_dim + 2 * kv_dim, 2 * inter, d)
    shared_w4_partial = (
        torch.empty((8 * max_w4_n,), device=device, dtype=torch.float32)
        if engine.weight_mode == "w4a16"
        else None
    )

    q_view = qkv_buf[:, :q_dim].view(1, 1, h_q, hd).transpose(1, 2)
    k_view = qkv_buf[:, q_dim : q_dim + kv_dim].view(1, 1, h_kv, hd).transpose(1, 2)
    v_view = qkv_buf[:, q_dim + kv_dim :].view(1, 1, h_kv, hd).transpose(1, 2)

    ns = max(1, min(int(num_splits), 32))
    o_part = torch.empty((h_q, ns, hd), device=device, dtype=torch.float32)
    lse_part = torch.empty((h_q, ns), device=device, dtype=torch.float32)

    # Use 4-byte-offset slices [1:2] during warmup so Triton NEVER assumes 16-byte alignment on
    # dynamic pointer slots (allowing ANY pos 0..max_seq_len-1 safely!).
    warmup_pos = min(max(3, paged_cache.max_seq_len - 2), 513)
    if warmup_pos % 16 == 0:
        warmup_pos -= 1
    slot_dummy = paged_cache.all_slots_i32[1:2]
    seqlen_dummy = paged_cache.all_seqlens_i32[1:2]

    cpp_wraps: list[Any] = []
    keepalive: list[Any] = [
        x_in,
        res_buf,
        h_buf,
        qkv_buf,
        q_rot_buf,
        k_1tok,
        v_1tok,
        attn_bnhd,
        o_buf,
        x1_buf,
        h2_buf,
        gu_buf,
        ffn_buf,
        down_buf,
        final_out,
        o_part,
        lse_part,
        shared_w4_partial,
        paged_cache.all_slots_i32,
        paged_cache.all_seqlens_i32,
    ]
    pos_slots: list[tuple[int, int]] = []
    slot_ptr_slots: list[tuple[int, int]] = []
    seqlen_ptr_slots: list[tuple[int, int]] = []
    first_x_slots: list[tuple[int, int]] = []

    def _add(py_k):
        w = wrap_compiled_with_cpp(py_k)
        idx = len(cpp_wraps)
        cpp_wraps.append(w)
        return idx, py_k

    def _bind_linear(a_buf, out_buf, *, w_nat, w8, w4, bias=None):
        if engine.weight_mode == "w4a16":
            qw, sc, zr = w4
            ks, ka = bind_w4a16_m1_fixed_out(
                a_buf,
                qw,
                sc,
                zr,
                out_buf,
                group_size=engine.group_size,
                bias=bias,
                partial_buf=shared_w4_partial,
            )
            keepalive.append(ka)
            for pk in ks:
                _add(pk)
            return
        if engine.weight_mode == "w8a16":
            w_t, sc = w8
        else:
            w_t, sc = w_nat, None
        ks, ka = bind_gemv_m1_fixed_out(a_buf, w_t, out_buf, bias=bias, scale_b=sc)
        keepalive.append(ka)
        for pk in ks:
            _add(pk)

    for layer_idx, layer in enumerate(engine.layers):
        if layer_idx == 0:
            k_n1 = bind_rmsnorm_fixed_out(x_in, h_buf, weight=layer.norm1_w, eps=cfg.rms_norm_eps)
            k_idx, pk = _add(k_n1)
            rt = runtime_arg_indices(pk.jit_fn, pk.compiled, len(pk.full_args))
            first_x_slots.append((k_idx, rt.index(0)))
            res_for_attn = x_in
        else:
            k_n1 = bind_residual_rmsnorm_fixed_out(
                down_buf, x1_buf, h_buf, res_buf, weight=layer.norm1_w, eps=cfg.rms_norm_eps
            )
            _add(k_n1)
            res_for_attn = res_buf

        _bind_linear(
            h_buf, qkv_buf, w_nat=layer.w_qkv, w8=layer.w8_qkv, w4=layer.w4_qkv, bias=layer.b_qkv
        )

        # Fused QK-Norm + RoPE writing 1-token rotated K/V at slot 0 of scratch k_1tok/v_1tok
        if cfg.has_qk_norm:
            assert layer.q_norm_w is not None and layer.k_norm_w is not None
            k_rc = bind_qk_norm_rope_and_cache_fixed_out(
                q_view,
                k_view,
                v_view,
                layer.q_norm_w,
                layer.k_norm_w,
                q_rot_buf,
                k_1tok,
                v_1tok,
                engine.rope_cos,
                engine.rope_sin,
                warmup_pos,
                eps=cfg.rms_norm_eps,
                weight_offset=cfg.qk_norm_weight_offset,
                cache_at_zero=True,
            )
            pos_arg_idx = 10
        else:
            k_rc = bind_rope_and_cache_fixed_out(
                q_view,
                k_view,
                v_view,
                q_rot_buf,
                k_1tok,
                v_1tok,
                engine.rope_cos,
                engine.rope_sin,
                warmup_pos,
                apply_rope=True,
                cache_at_zero=True,
            )
            pos_arg_idx = 8
        rc_idx, pk_rc = _add(k_rc)
        rt_rc = runtime_arg_indices(pk_rc.jit_fn, pk_rc.compiled, len(pk_rc.full_args))
        pos_slots.append((rc_idx, rt_rc.index(pos_arg_idx)))

        # Online FP8 paged KV append (dynamic slot_ptr updated in-place!)
        k_pw = bind_reshape_and_cache_paged_fixed_out(
            k_1tok_thd,
            v_1tok_thd,
            paged_cache.k_cache[layer_idx],
            paged_cache.v_cache[layer_idx],
            slot_dummy,
            k_inv_scale=paged_cache.k_inv_scales[layer_idx],
            v_inv_scale=paged_cache.v_inv_scales[layer_idx],
        )
        pw_idx, pk_pw = _add(k_pw)
        rt_pw = runtime_arg_indices(pk_pw.jit_fn, pk_pw.compiled, len(pk_pw.full_args))
        slot_ptr_slots.append((pw_idx, rt_pw.index(4)))

        # Head-Grouped TC Split-KV Paged FP8 Decode (dynamic seqlen_ptr updated in-place!)
        ks_attn, ka_attn = bind_gqa_paged_decode_fixed_out(
            q_rot_buf,
            paged_cache.k_cache[layer_idx],
            paged_cache.v_cache[layer_idx],
            paged_cache.block_table,
            seqlen_dummy,
            attn_out_3d,
            k_scale=paged_cache.k_scales[layer_idx],
            v_scale=paged_cache.v_scales[layer_idx],
            num_splits=ns,
            o_part=o_part,
            lse_part=lse_part,
        )
        keepalive.append(ka_attn)
        s1_idx, pk_s1 = _add(ks_attn[0])
        rt_s1 = runtime_arg_indices(pk_s1.jit_fn, pk_s1.compiled, len(pk_s1.full_args))
        seqlen_ptr_slots.append((s1_idx, rt_s1.index(4)))
        for extra_k in ks_attn[1:]:
            _add(extra_k)

        _bind_linear(attn_2d, o_buf, w_nat=layer.w_o, w8=layer.w8_o, w4=layer.w4_o, bias=layer.b_o)
        k_n2 = bind_residual_rmsnorm_fixed_out(
            o_buf, res_for_attn, h2_buf, x1_buf, weight=layer.norm2_w, eps=cfg.rms_norm_eps
        )
        n2_idx, pk_n2 = _add(k_n2)
        if layer_idx == 0:
            rt_n2 = runtime_arg_indices(pk_n2.jit_fn, pk_n2.compiled, len(pk_n2.full_args))
            first_x_slots.append((n2_idx, rt_n2.index(1)))

        if engine.weight_mode == "w4a16":
            assert gu_buf is not None
            _bind_linear(h2_buf, gu_buf, w_nat=None, w8=None, w4=layer.w4_gate_up)
            _add(bind_swiglu_packed_fixed_out(gu_buf, ffn_buf))
        else:
            if engine.weight_mode == "w8a16":
                assert layer.w8_gate_up is not None
                w_gu, s_gu = layer.w8_gate_up
            else:
                assert layer.w_gate_up is not None
                w_gu, s_gu = layer.w_gate_up, None
            ks_ffn, ka_ffn = bind_gemv_swiglu_m1_fixed_out(h2_buf, w_gu, ffn_buf, scale_gu=s_gu)
            keepalive.append(ka_ffn)
            for pk in ks_ffn:
                _add(pk)

        _bind_linear(ffn_buf, down_buf, w_nat=layer.w_down, w8=layer.w8_down, w4=layer.w4_down)

    k_fin = bind_residual_rmsnorm_fixed_out(
        down_buf, x1_buf, final_out, res_buf, weight=engine.final_norm_w, eps=cfg.rms_norm_eps
    )
    _add(k_fin)

    seq = ext.CubinSequence([w.cpp_kernel for w in cpp_wraps])
    keepalive.append(cpp_wraps)
    dev_idx = 0 if device.index is None else int(device.index)
    all_slots_base = paged_cache.all_slots_i32.data_ptr()
    all_seqlens_base = paged_cache.all_seqlens_i32.data_ptr()

    def invoke(token: torch.Tensor, pos: int) -> torch.Tensor:
        tok_2d = token.view(1, d)
        tok_ptr = tok_2d.data_ptr()
        p_int = int(pos)
        slot_ptr = all_slots_base + p_int * 4
        seqlen_ptr = all_seqlens_base + p_int * 4
        updates = [(k_i, s_i, tok_ptr) for k_i, s_i in first_x_slots]
        updates.extend((k_i, s_i, p_int) for k_i, s_i in pos_slots)
        updates.extend((k_i, s_i, slot_ptr) for k_i, s_i in slot_ptr_slots)
        updates.extend((k_i, s_i, seqlen_ptr) for k_i, s_i in seqlen_ptr_slots)
        seq.launch_all_with_updates(updates, current_cuda_stream_ptr(dev_idx))
        return final_out.view(1, 1, d)

    invoke.x_in = x_in
    invoke.kernel_count = len(cpp_wraps)
    invoke.cpp_sequence = seq
    invoke._keepalive = keepalive
    return invoke
