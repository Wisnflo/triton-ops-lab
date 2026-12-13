"""Real Open-Source Sparse MoE CausalLM Integration for triton_ops_lab (Phase 13).

Supports frontier sparse Mixture-of-Experts models such as ``Qwen/Qwen3-30B-A3B`` (48 layers,
128 experts, Top-8, 30.5B total / 3.3B active, QK-Norm, GQA 32:4, V=151,936) and
``OLMoE`` / ``Mixtral``-style architectures with:

- Direct shard-by-shard ``from_safetensors_dir`` loading (<2 GB host RAM for 57 GB 30.5B weights)
  as well as ``from_hf_pretrained(hf_model)`` (supporting both transformers 4.x per-expert
  modules and transformers 5.x 3D stacked ``Qwen3MoeExperts``).
- Exact BF16/FP16 (``weight_mode="native"``) and 2x-compressed per-expert-per-column FP8
  (``weight_mode="w8a16"``) using zero-I2F / zero-F2F ``fp8_e4m3fn_u8_to_bf16`` on sm_80.
- Both BF16/FP16 ``PagedKVCache`` and 2x-compressed ``PagedFP8KVCache``.
- Full-model 48-layer ``torch.cuda.CUDAGraph`` single-replay decode (zero Python loop,
  zero D2H sync, zero atomics across all 48 layers + 128-expert Top-8 MoE FFN + LM head).
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ops import (
    fused_argmax_logits,
    fused_moe_ffn,
    fused_top_k_top_p_sample,
    gemv,
    gqa_attention,
    gqa_paged_decode,
    matmul,
    reshape_and_cache_paged,
    residual_rmsnorm,
    rmsnorm,
    rope,
)
from .hf_patch import _make_rope_tables, _quantize_weight_w8a16
from .real_llm import PagedFP8KVCache, extract_hf_rope_tables, hf_fused_causal_lm_loss

__all__ = [
    "PagedKVCache",
    "RealMoEConfig",
    "TritonMoECausalLMEngine",
]


@dataclass(frozen=True)
class RealMoEConfig:
    """Architecture metadata extracted from a real HuggingFace Sparse MoE CausalLM."""

    model_name: str
    model_type: str
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    num_hidden_layers: int
    vocab_size: int
    max_seq_len: int = 2048
    rms_norm_eps: float = 1e-6
    norm_topk_prob: bool = True
    has_qk_norm: bool = True
    tie_word_embeddings: bool = False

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


class PagedKVCache:
    """Block-paged BF16/FP16 KV cache (100% CUDA-Graph capturable via GPU slot/seqlen tensors)."""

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
        dtype: torch.dtype,
    ) -> None:
        if block_size not in {16, 32, 64}:
            raise ValueError(f"block_size must be in {{16, 32, 64}}, got {block_size}")
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.block_size = block_size
        self.blocks_per_seq = (max_seq_len + block_size - 1) // block_size
        self.num_blocks = batch_size * self.blocks_per_seq

        self.k_cache = [
            torch.zeros(
                (self.num_blocks, block_size, num_kv_heads, head_dim),
                device=device,
                dtype=dtype,
            )
            for _ in range(num_layers)
        ]
        self.v_cache = [
            torch.zeros(
                (self.num_blocks, block_size, num_kv_heads, head_dim),
                device=device,
                dtype=dtype,
            )
            for _ in range(num_layers)
        ]
        self.block_table = (
            torch.arange(self.num_blocks, device=device, dtype=torch.int32)
            .view(batch_size, self.blocks_per_seq)
            .contiguous()
        )
        self.seq_lens = torch.zeros((batch_size,), device=device, dtype=torch.int32)
        self.all_pos_i64 = torch.arange(max_seq_len, device=device, dtype=torch.int64)
        self.all_slots_i32 = torch.arange(max_seq_len, device=device, dtype=torch.int32)
        self.all_seqlens_i32 = torch.arange(1, max_seq_len + 1, device=device, dtype=torch.int32)

    def append_tokens(
        self,
        layer_idx: int,
        k_bhnd: torch.Tensor,
        v_bhnd: torch.Tensor,
        pos: int,
        *,
        backend: str = "triton",
    ) -> None:
        bsz, h_kv, seq_len, hd = k_bhnd.shape
        if pos + seq_len > self.max_seq_len:
            raise ValueError(f"PagedKVCache overflow: {pos + seq_len} > {self.max_seq_len}")
        k_thd = k_bhnd.permute(0, 2, 1, 3).reshape(bsz * seq_len, h_kv, hd).contiguous()
        v_thd = v_bhnd.permute(0, 2, 1, 3).reshape(bsz * seq_len, h_kv, hd).contiguous()
        base = (
            torch.arange(bsz, device=k_bhnd.device, dtype=torch.int32)[:, None]
            * (self.blocks_per_seq * self.block_size)
        )
        offs = torch.arange(pos, pos + seq_len, device=k_bhnd.device, dtype=torch.int32)[None, :]
        slots = (base + offs).reshape(-1).contiguous()
        reshape_and_cache_paged(
            k_thd,
            v_thd,
            self.k_cache[layer_idx],
            self.v_cache[layer_idx],
            slots,
            backend=backend,
        )

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k_cache) + sum(
            t.numel() * t.element_size() for t in self.v_cache
        )


def _quantize_experts_w8a16(w_3d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-expert per-column float8_e4m3fn quantization: ``[E, K, N] -> (w_fp8 [E, K, N], scale [E, N])``."""
    if not hasattr(torch, "float8_e4m3fn"):
        raise RuntimeError("PyTorch float8_e4m3fn dtype is unavailable")
    e, k, n = w_3d.shape
    w_out = torch.empty((e, k, n), device=w_3d.device, dtype=torch.float8_e4m3fn)
    s_out = torch.empty((e, n), device=w_3d.device, dtype=torch.float32)
    # Process in chunks of 16 experts to avoid huge temporary FP32 allocations for E=128.
    for start in range(0, e, 16):
        end = min(e, start + 16)
        wf = w_3d[start:end].float()
        amax = wf.abs().amax(dim=1).clamp_min(1e-6)  # [chunk, N]
        sc = amax / 448.0
        q = (wf / sc[:, None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_out[start:end].copy_(q)
        s_out[start:end].copy_(sc)
    return w_out, s_out


class _RealMoELayerWeights:
    """Packed per-layer Attention + Sparse MoE weights supporting ``native`` and ``w8a16``."""

    def __init__(
        self,
        *,
        norm1_w: torch.Tensor,
        norm2_w: torch.Tensor,
        q_norm_w: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        w_router: torch.Tensor,  # [H, E]
        weight_mode: str,
        w_qkv: torch.Tensor | None = None,
        w_o: torch.Tensor | None = None,
        w_gate_up: torch.Tensor | None = None,  # [E, H, 2*inter]
        w_down: torch.Tensor | None = None,  # [E, inter, H]
        w8_qkv: tuple[torch.Tensor, torch.Tensor] | None = None,
        w8_o: tuple[torch.Tensor, torch.Tensor] | None = None,
        w8_gate_up: tuple[torch.Tensor, torch.Tensor] | None = None,
        w8_down: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.norm1_w = norm1_w
        self.norm2_w = norm2_w
        self.q_norm_w = q_norm_w
        self.k_norm_w = k_norm_w
        self.w_router = w_router
        self.weight_mode = weight_mode
        self.w_qkv = w_qkv
        self.w_o = w_o
        self.w_gate_up = w_gate_up
        self.w_down = w_down
        self.w8_qkv = w8_qkv
        self.w8_o = w8_o
        self.w8_gate_up = w8_gate_up
        self.w8_down = w8_down

    def weight_bytes(self) -> int:
        total = 0
        for item in (
            self.norm1_w,
            self.norm2_w,
            self.q_norm_w,
            self.k_norm_w,
            self.w_router,
            self.w_qkv,
            self.w_o,
            self.w_gate_up,
            self.w_down,
        ):
            if item is not None:
                total += item.numel() * item.element_size()
        for tup in (self.w8_qkv, self.w8_o, self.w8_gate_up, self.w8_down):
            if tup is not None:
                for t in tup:
                    total += t.numel() * t.element_size()
        return total


def _linear_moe_attn(
    x_2d: torch.Tensor,
    *,
    weight_mode: str,
    w_nat: torch.Tensor | None,
    w8: tuple[torch.Tensor, torch.Tensor] | None,
    prefill_gemm: str = "cublas",
) -> torch.Tensor:
    m = x_2d.shape[0]
    if weight_mode == "w8a16":
        assert w8 is not None
        wf8, sc = w8
        if x_2d.is_cuda and m <= 16 and x_2d.dtype in (torch.float16, torch.bfloat16):
            return gemv(x_2d, wf8, scale_b=sc, backend="triton")
        w_deq = wf8.to(x_2d.dtype) * sc.to(x_2d.dtype)[None, :]
        if x_2d.is_cuda and prefill_gemm == "triton":
            return matmul(x_2d, w_deq, backend="triton", variant="fused")
        return torch.mm(x_2d, w_deq)
    assert w_nat is not None
    if x_2d.is_cuda:
        if m <= 16 and x_2d.shape[1] >= 128 and x_2d.dtype in (torch.float16, torch.bfloat16):
            return gemv(x_2d, w_nat, backend="triton")
        if prefill_gemm == "triton":
            return matmul(x_2d, w_nat, backend="triton", variant="fused")
    return torch.mm(x_2d, w_nat)


class TritonMoECausalLMEngine:
    """Full-stack native Triton Sparse MoE LLM engine (with full-model CUDA Graph decode)."""

    def __init__(
        self,
        cfg: RealMoEConfig,
        *,
        embed_tokens_w: torch.Tensor,
        layers: list[_RealMoELayerWeights],
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        weight_mode: str = "native",
        kv_cache_dtype: str = "auto",
        prefill_gemm: str = "cublas",
    ) -> None:
        self.cfg = cfg
        self.embed_tokens_w = embed_tokens_w
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w
        self.rope_cos = rope_cos
        self.rope_sin = rope_sin
        self.weight_mode = weight_mode
        self.kv_cache_dtype = kv_cache_dtype
        self.prefill_gemm = prefill_gemm
        self.device = embed_tokens_w.device
        self.dtype = embed_tokens_w.dtype
        self._graph_cache: dict[tuple[Any, ...], Any] = {}

    @classmethod
    def from_hf_pretrained(
        cls,
        hf_model: nn.Module,
        *,
        max_seq_len: int = 2048,
        weight_mode: str = "native",
        kv_cache_dtype: str = "auto",
        prefill_gemm: str = "cublas",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> TritonMoECausalLMEngine:
        """Build ``TritonMoECausalLMEngine`` from a loaded HuggingFace Sparse MoE CausalLM."""
        if weight_mode not in {"native", "w8a16"}:
            raise ValueError(f"weight_mode must be native|w8a16, got {weight_mode!r}")
        if kv_cache_dtype not in {"auto", "fp8"}:
            raise ValueError(f"kv_cache_dtype must be auto|fp8, got {kv_cache_dtype!r}")

        inner = getattr(hf_model, "model", hf_model)
        hf_cfg = hf_model.config
        hf_layers = inner.layers
        first_attn = hf_layers[0].self_attn
        target_device = (
            torch.device(device) if device is not None else next(hf_model.parameters()).device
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
        num_experts = int(getattr(hf_cfg, "num_experts", None) or getattr(hf_cfg, "num_local_experts", 8))
        top_k = int(getattr(hf_cfg, "num_experts_per_tok", 2))
        moe_inter = int(
            getattr(hf_cfg, "moe_intermediate_size", None)
            or getattr(hf_cfg, "intermediate_size", 0)
        )
        cfg = RealMoEConfig(
            model_name=str(getattr(hf_cfg, "_name_or_path", getattr(hf_cfg, "model_type", "moe"))),
            model_type=str(getattr(hf_cfg, "model_type", "qwen3_moe")),
            hidden_size=int(hf_cfg.hidden_size),
            num_attention_heads=int(hf_cfg.num_attention_heads),
            num_key_value_heads=int(getattr(hf_cfg, "num_key_value_heads", hf_cfg.num_attention_heads)),
            head_dim=head_dim,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            moe_intermediate_size=moe_inter,
            num_hidden_layers=len(hf_layers),
            vocab_size=int(hf_cfg.vocab_size),
            max_seq_len=int(max_seq_len),
            rms_norm_eps=float(getattr(hf_cfg, "rms_norm_eps", 1e-6)),
            norm_topk_prob=bool(getattr(hf_cfg, "norm_topk_prob", True)),
            has_qk_norm=has_qk_norm,
            tie_word_embeddings=bool(getattr(hf_cfg, "tie_word_embeddings", False)),
        )

        def _prep(t: torch.Tensor) -> torch.Tensor:
            return t.detach().to(device=target_device, dtype=target_dtype).contiguous()

        embed_w = _prep(inner.embed_tokens.weight)
        final_norm_w = _prep(inner.norm.weight)
        lm_head_mod = getattr(hf_model, "lm_head", None)
        lm_head_w = _prep(lm_head_mod.weight) if lm_head_mod is not None else embed_w
        rope_cos, rope_sin = extract_hf_rope_tables(
            hf_model, max_seq_len, head_dim, device=target_device, dtype=target_dtype
        )

        packed_layers: list[_RealMoELayerWeights] = []
        with torch.no_grad():
            for layer in hf_layers:
                attn = layer.self_attn
                mlp = layer.mlp
                n1 = _prep(layer.input_layernorm.weight)
                n2 = _prep(layer.post_attention_layernorm.weight)
                qn = _prep(attn.q_norm.weight) if has_qk_norm else None
                kn = _prep(attn.k_norm.weight) if has_qk_norm else None

                w_qkv = torch.cat(
                    [attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()],
                    dim=0,
                ).to(device=target_device, dtype=target_dtype).t().contiguous()
                w_o = _prep(attn.o_proj.weight).t().contiguous()
                w_router = _prep(mlp.gate.weight).t().contiguous()  # [H, E]

                experts = mlp.experts
                if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
                    # transformers 5.x stacked 3D: [E, 2*inter, H] -> [E, H, 2*inter]
                    w_gu_3d = (
                        experts.gate_up_proj.detach()
                        .to(device=target_device, dtype=target_dtype)
                        .transpose(1, 2)
                        .contiguous()
                    )
                    w_dn_3d = (
                        experts.down_proj.detach()
                        .to(device=target_device, dtype=target_dtype)
                        .transpose(1, 2)
                        .contiguous()
                    )
                else:
                    # transformers 4.x ModuleList of per-expert MLPs
                    gu_list = []
                    dn_list = []
                    for exp in experts:
                        gu_e = torch.cat(
                            [exp.gate_proj.weight.detach(), exp.up_proj.weight.detach()], dim=0
                        ).to(device=target_device, dtype=target_dtype).t()
                        dn_e = exp.down_proj.weight.detach().to(device=target_device, dtype=target_dtype).t()
                        gu_list.append(gu_e)
                        dn_list.append(dn_e)
                    w_gu_3d = torch.stack(gu_list, dim=0).contiguous()
                    w_dn_3d = torch.stack(dn_list, dim=0).contiguous()

                if weight_mode == "w8a16":
                    packed_layers.append(
                        _RealMoELayerWeights(
                            norm1_w=n1,
                            norm2_w=n2,
                            q_norm_w=qn,
                            k_norm_w=kn,
                            w_router=w_router,
                            weight_mode="w8a16",
                            w8_qkv=_quantize_weight_w8a16(w_qkv),
                            w8_o=_quantize_weight_w8a16(w_o),
                            w8_gate_up=_quantize_experts_w8a16(w_gu_3d),
                            w8_down=_quantize_experts_w8a16(w_dn_3d),
                        )
                    )
                else:
                    packed_layers.append(
                        _RealMoELayerWeights(
                            norm1_w=n1,
                            norm2_w=n2,
                            q_norm_w=qn,
                            k_norm_w=kn,
                            w_router=w_router,
                            weight_mode="native",
                            w_qkv=w_qkv,
                            w_o=w_o,
                            w_gate_up=w_gu_3d,
                            w_down=w_dn_3d,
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
            weight_mode=weight_mode,
            kv_cache_dtype=kv_cache_dtype,
            prefill_gemm=prefill_gemm,
        )

    @classmethod
    def from_safetensors_dir(
        cls,
        model_dir: str | Path,
        *,
        max_seq_len: int = 2048,
        weight_mode: str = "native",
        kv_cache_dtype: str = "auto",
        prefill_gemm: str = "cublas",
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> TritonMoECausalLMEngine:
        """Stream a real Sparse MoE checkpoint (e.g. ``Qwen/Qwen3-30B-A3B``) layer-by-layer onto GPU."""
        from safetensors import safe_open

        if weight_mode not in {"native", "w8a16"}:
            raise ValueError(f"weight_mode must be native|w8a16, got {weight_mode!r}")
        if kv_cache_dtype not in {"auto", "fp8"}:
            raise ValueError(f"kv_cache_dtype must be auto|fp8, got {kv_cache_dtype!r}")

        root = Path(model_dir)
        cfg_json = json.loads((root / "config.json").read_text())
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

        num_layers = int(cfg_json["num_hidden_layers"])
        hidden_size = int(cfg_json["hidden_size"])
        num_heads = int(cfg_json["num_attention_heads"])
        num_kv_heads = int(cfg_json.get("num_key_value_heads", num_heads))
        head_dim = int(cfg_json.get("head_dim", hidden_size // num_heads))
        num_experts = int(cfg_json.get("num_experts", cfg_json.get("num_local_experts", 8)))
        top_k = int(cfg_json.get("num_experts_per_tok", 2))
        moe_inter = int(cfg_json.get("moe_intermediate_size", cfg_json.get("intermediate_size")))
        vocab_size = int(cfg_json["vocab_size"])
        eps = float(cfg_json.get("rms_norm_eps", 1e-6))
        norm_topk_prob = bool(cfg_json.get("norm_topk_prob", True))
        has_qk_norm = _has("model.layers.0.self_attn.q_norm.weight") and _has(
            "model.layers.0.self_attn.k_norm.weight"
        )
        tie_emb = bool(cfg_json.get("tie_word_embeddings", False))

        cfg = RealMoEConfig(
            model_name=str(root),
            model_type=str(cfg_json.get("model_type", "qwen3_moe")),
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            moe_intermediate_size=moe_inter,
            num_hidden_layers=num_layers,
            vocab_size=vocab_size,
            max_seq_len=int(max_seq_len),
            rms_norm_eps=eps,
            norm_topk_prob=norm_topk_prob,
            has_qk_norm=has_qk_norm,
            tie_word_embeddings=tie_emb,
        )

        rp = cfg_json.get("rope_parameters") or {}
        rope_theta = float(rp.get("rope_theta", cfg_json.get("rope_theta", 1_000_000.0)))
        rope_cos, rope_sin = _make_rope_tables(max_seq_len, head_dim, base=rope_theta)
        rope_cos = rope_cos.to(device=target_device, dtype=dtype).contiguous()
        rope_sin = rope_sin.to(device=target_device, dtype=dtype).contiguous()

        embed_w = _prep("model.embed_tokens.weight")
        final_norm_w = _prep("model.norm.weight")
        lm_head_w = _prep("lm_head.weight") if _has("lm_head.weight") else embed_w

        packed_layers: list[_RealMoELayerWeights] = []
        with torch.no_grad():
            for i in range(num_layers):
                pfx = f"model.layers.{i}"
                n1 = _prep(f"{pfx}.input_layernorm.weight")
                n2 = _prep(f"{pfx}.post_attention_layernorm.weight")
                qn = _prep(f"{pfx}.self_attn.q_norm.weight") if has_qk_norm else None
                kn = _prep(f"{pfx}.self_attn.k_norm.weight") if has_qk_norm else None
                w_qkv = torch.cat(
                    [
                        _get(f"{pfx}.self_attn.q_proj.weight"),
                        _get(f"{pfx}.self_attn.k_proj.weight"),
                        _get(f"{pfx}.self_attn.v_proj.weight"),
                    ],
                    dim=0,
                ).to(device=target_device, dtype=dtype).t().contiguous()
                w_o = _get(f"{pfx}.self_attn.o_proj.weight").to(device=target_device, dtype=dtype).t().contiguous()
                w_router = _get(f"{pfx}.mlp.gate.weight").to(device=target_device, dtype=dtype).t().contiguous()

                # Stack per-expert weights directly onto GPU (or quantize directly into W8A16!).
                if weight_mode == "w8a16":
                    w_gu_fp8 = torch.empty(
                        (num_experts, hidden_size, 2 * moe_inter),
                        device=target_device,
                        dtype=torch.float8_e4m3fn,
                    )
                    s_gu = torch.empty((num_experts, 2 * moe_inter), device=target_device, dtype=torch.float32)
                    w_dn_fp8 = torch.empty(
                        (num_experts, moe_inter, hidden_size),
                        device=target_device,
                        dtype=torch.float8_e4m3fn,
                    )
                    s_dn = torch.empty((num_experts, hidden_size), device=target_device, dtype=torch.float32)
                    for e_idx in range(num_experts):
                        epfx = f"{pfx}.mlp.experts.{e_idx}"
                        gu_e = torch.cat(
                            [_get(f"{epfx}.gate_proj.weight"), _get(f"{epfx}.up_proj.weight")], dim=0
                        ).to(device=target_device, dtype=dtype).t().contiguous()
                        q_gu, sc_gu = _quantize_weight_w8a16(gu_e)
                        w_gu_fp8[e_idx].copy_(q_gu)
                        s_gu[e_idx].copy_(sc_gu)

                        dn_e = _get(f"{epfx}.down_proj.weight").to(device=target_device, dtype=dtype).t().contiguous()
                        q_dn, sc_dn = _quantize_weight_w8a16(dn_e)
                        w_dn_fp8[e_idx].copy_(q_dn)
                        s_dn[e_idx].copy_(sc_dn)

                    packed_layers.append(
                        _RealMoELayerWeights(
                            norm1_w=n1,
                            norm2_w=n2,
                            q_norm_w=qn,
                            k_norm_w=kn,
                            w_router=w_router,
                            weight_mode="w8a16",
                            w8_qkv=_quantize_weight_w8a16(w_qkv),
                            w8_o=_quantize_weight_w8a16(w_o),
                            w8_gate_up=(w_gu_fp8, s_gu),
                            w8_down=(w_dn_fp8, s_dn),
                        )
                    )
                else:
                    w_gu_3d = torch.empty(
                        (num_experts, hidden_size, 2 * moe_inter), device=target_device, dtype=dtype
                    )
                    w_dn_3d = torch.empty(
                        (num_experts, moe_inter, hidden_size), device=target_device, dtype=dtype
                    )
                    for e_idx in range(num_experts):
                        epfx = f"{pfx}.mlp.experts.{e_idx}"
                        gu_e = torch.cat(
                            [_get(f"{epfx}.gate_proj.weight"), _get(f"{epfx}.up_proj.weight")], dim=0
                        ).to(device=target_device, dtype=dtype).t()
                        w_gu_3d[e_idx].copy_(gu_e)
                        dn_e = _get(f"{epfx}.down_proj.weight").to(device=target_device, dtype=dtype).t()
                        w_dn_3d[e_idx].copy_(dn_e)
                    packed_layers.append(
                        _RealMoELayerWeights(
                            norm1_w=n1,
                            norm2_w=n2,
                            q_norm_w=qn,
                            k_norm_w=kn,
                            w_router=w_router,
                            weight_mode="native",
                            w_qkv=w_qkv,
                            w_o=w_o,
                            w_gate_up=w_gu_3d,
                            w_down=w_dn_3d,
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
            weight_mode=weight_mode,
            kv_cache_dtype=kv_cache_dtype,
            prefill_gemm=prefill_gemm,
        )

    def model_weight_bytes(self) -> int:
        total = (
            self.embed_tokens_w.numel() * self.embed_tokens_w.element_size()
            + self.final_norm_w.numel() * self.final_norm_w.element_size()
            + self.rope_cos.numel() * self.rope_cos.element_size()
            + self.rope_sin.numel() * self.rope_sin.element_size()
            + sum(layer.weight_bytes() for layer in self.layers)
        )
        if not self.cfg.tie_word_embeddings:
            total += self.lm_head_w.numel() * self.lm_head_w.element_size()
        return total

    def active_decode_bytes_per_token(self, seq_len: int) -> int:
        """Exact HBM weight + KV bytes touched per M=1 decode token (sparse Top-K active experts)."""
        cfg = self.cfg
        w_eb = 1 if self.weight_mode == "w8a16" else self.dtype.itemsize
        attn_params_per_layer = (
            cfg.hidden_size * (cfg.q_proj_dim + 2 * cfg.kv_proj_dim)
            + cfg.q_proj_dim * cfg.hidden_size
        )
        router_params_per_layer = cfg.hidden_size * cfg.num_experts
        # Only top_k active experts out of num_experts are read per token!
        moe_active_params_per_layer = (
            cfg.num_experts_per_tok * 3 * cfg.hidden_size * cfg.moe_intermediate_size
        )
        per_layer_bytes = (
            (attn_params_per_layer + moe_active_params_per_layer) * w_eb
            + router_params_per_layer * self.dtype.itemsize
        )
        lm_bytes = self.lm_head_w.numel() * self.lm_head_w.element_size()
        kv_eb = 1 if self.kv_cache_dtype == "fp8" else self.dtype.itemsize
        kv_bytes = cfg.kv_cache_bytes(1, seq_len, dtype_bytes=kv_eb)
        return cfg.num_hidden_layers * per_layer_bytes + lm_bytes + kv_bytes

    def make_cache(
        self,
        batch_size: int = 1,
        *,
        max_seq_len: int | None = None,
        kv_cache_dtype: str | None = None,
        block_size: int = 32,
    ) -> PagedKVCache | PagedFP8KVCache:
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
        return PagedKVCache(
            self.cfg.num_hidden_layers,
            batch_size,
            self.cfg.num_key_value_heads,
            seq_cap,
            self.cfg.head_dim,
            block_size=block_size,
            device=self.device,
            dtype=self.dtype,
        )

    def _decode_body_single_token_gpu(
        self,
        tok_1d: torch.Tensor,
        pos_1d: torch.Tensor,
        slot_1d: torch.Tensor,
        seqlen_1d: torch.Tensor,
        kv_cache: PagedKVCache | PagedFP8KVCache,
    ) -> torch.Tensor:
        """Pure GPU-tensor-addressed 1-token body across ALL MoE layers (100% CUDA Graph safe!)."""
        cfg = self.cfg
        d = cfg.hidden_size
        q_dim = cfg.q_proj_dim
        kv_dim = cfg.kv_proj_dim
        h_q = cfg.num_attention_heads
        h_kv = cfg.num_key_value_heads
        hd = cfg.head_dim
        is_fp8_kv = isinstance(kv_cache, PagedFP8KVCache)

        x = F.embedding(tok_1d, self.embed_tokens_w).view(1, d)
        cos_s = F.embedding(pos_1d, self.rope_cos).view(1, hd // 2)
        sin_s = F.embedding(pos_1d, self.rope_sin).view(1, hd // 2)

        res: torch.Tensor = x
        down_out: torch.Tensor | None = None
        for layer_idx, layer in enumerate(self.layers):
            if down_out is None:
                h = rmsnorm(res, weight=layer.norm1_w, eps=cfg.rms_norm_eps, backend="triton")
            else:
                h, res = residual_rmsnorm(
                    down_out, res, weight=layer.norm1_w, eps=cfg.rms_norm_eps, backend="triton"
                )

            qkv = _linear_moe_attn(
                h, weight_mode=self.weight_mode, w_nat=layer.w_qkv, w8=layer.w8_qkv
            )
            q = qkv[:, :q_dim].view(1, 1, h_q, hd)
            k = qkv[:, q_dim : q_dim + kv_dim].view(1, 1, h_kv, hd)
            v = qkv[:, q_dim + kv_dim :].view(1, h_kv, hd)

            if cfg.has_qk_norm:
                assert layer.q_norm_w is not None and layer.k_norm_w is not None
                q = rmsnorm(q.reshape(h_q, hd).contiguous(), weight=layer.q_norm_w, eps=cfg.rms_norm_eps, backend="triton").view(1, h_q, 1, hd)
                k = rmsnorm(k.reshape(h_kv, hd).contiguous(), weight=layer.k_norm_w, eps=cfg.rms_norm_eps, backend="triton").view(1, h_kv, 1, hd)
            else:
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)

            q_rot = rope(q, cos_s, sin_s, backend="triton")
            k_rot = rope(k, cos_s, sin_s, backend="triton")
            k_thd = k_rot.view(1, h_kv, hd)

            k_sc = kv_cache.k_scales[layer_idx] if is_fp8_kv else None
            v_sc = kv_cache.v_scales[layer_idx] if is_fp8_kv else None
            reshape_and_cache_paged(
                k_thd,
                v,
                kv_cache.k_cache[layer_idx],
                kv_cache.v_cache[layer_idx],
                slot_1d,
                k_scale=k_sc,
                v_scale=v_sc,
                backend="triton",
            )
            attn_out = gqa_paged_decode(
                q_rot,
                kv_cache.k_cache[layer_idx],
                kv_cache.v_cache[layer_idx],
                kv_cache.block_table,
                seqlen_1d,
                k_scale=k_sc,
                v_scale=v_sc,
                backend="triton",
            )
            attn_2d = attn_out.transpose(1, 2).contiguous().view(1, q_dim)

            o_out = _linear_moe_attn(
                attn_2d, weight_mode=self.weight_mode, w_nat=layer.w_o, w8=layer.w8_o
            )
            h2, res = residual_rmsnorm(
                o_out, res, weight=layer.norm2_w, eps=cfg.rms_norm_eps, backend="triton"
            )

            router_logits = gemv(h2, layer.w_router, backend="triton")
            if self.weight_mode == "w8a16":
                assert layer.w8_gate_up is not None and layer.w8_down is not None
                w_gu, s_gu = layer.w8_gate_up
                w_dn, s_dn = layer.w8_down
            else:
                assert layer.w_gate_up is not None and layer.w_down is not None
                w_gu, s_gu = layer.w_gate_up, None
                w_dn, s_dn = layer.w_down, None
            down_out = fused_moe_ffn(
                h2,
                w_gu,
                w_dn,
                router_logits,
                cfg.num_experts_per_tok,
                use_sigmoid=False,
                renormalize=cfg.norm_topk_prob,
                scale_gu=s_gu,
                scale_down=s_dn,
                backend="triton",
            )

        assert down_out is not None
        final_y, _ = residual_rmsnorm(
            down_out, res, weight=self.final_norm_w, eps=cfg.rms_norm_eps, backend="triton"
        )
        return F.linear(final_y, self.lm_head_w).view(1, 1, cfg.vocab_size)

    def _get_or_capture_cuda_graph(self, kv_cache: PagedKVCache | PagedFP8KVCache):
        cache_key = (
            kv_cache.k_cache[0].data_ptr(),
            kv_cache.v_cache[0].data_ptr(),
            kv_cache.max_seq_len,
            self.dtype,
            self.weight_mode,
        )
        runner = self._graph_cache.get(cache_key)
        if runner is not None:
            return runner

        if len(self._graph_cache) >= 2:
            self._graph_cache.clear()

        dev = self.device
        tok_buf = torch.zeros((1,), device=dev, dtype=torch.int64)
        pos_buf = torch.ones((1,), device=dev, dtype=torch.int64)
        slot_buf = torch.ones((1,), device=dev, dtype=torch.int32)
        seqlen_buf = torch.full((1,), 2, device=dev, dtype=torch.int32)

        # Warmup on a side stream (standard PyTorch CUDA Graph capture best practice).
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = self._decode_body_single_token_gpu(tok_buf, pos_buf, slot_buf, seqlen_buf, kv_cache)
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits_out = self._decode_body_single_token_gpu(
                tok_buf, pos_buf, slot_buf, seqlen_buf, kv_cache
            )

        all_pos_i64 = torch.arange(kv_cache.max_seq_len, device=dev, dtype=torch.int64)
        all_slots_i32 = kv_cache.all_slots_i32
        all_seqlens_i32 = kv_cache.all_seqlens_i32

        def invoke(token_1d: torch.Tensor, pos: int) -> torch.Tensor:
            tok_buf.copy_(token_1d.reshape(1))
            pos_buf.copy_(all_pos_i64[pos : pos + 1])
            slot_buf.copy_(all_slots_i32[pos : pos + 1])
            seqlen_buf.copy_(all_seqlens_i32[pos : pos + 1])
            graph.replay()
            return logits_out

        invoke.graph = graph
        self._graph_cache[cache_key] = invoke
        return invoke

    @torch.no_grad()
    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        kv_cache: PagedKVCache | PagedFP8KVCache | None = None,
        pos: int = 0,
    ) -> torch.Tensor:
        """Run embeddings + all Sparse MoE layers + final RMSNorm -> ``[B, N, H]``."""
        bsz, seq_len = input_ids.shape
        cfg = self.cfg
        d = cfg.hidden_size
        q_dim = cfg.q_proj_dim
        kv_dim = cfg.kv_proj_dim
        h_q = cfg.num_attention_heads
        h_kv = cfg.num_key_value_heads
        hd = cfg.head_dim
        be = "triton" if self.device.type == "cuda" else "reference"
        end = pos + seq_len

        x = F.embedding(input_ids, self.embed_tokens_w).reshape(bsz * seq_len, d)
        cos_s = self.rope_cos[pos:end]
        sin_s = self.rope_sin[pos:end]
        res: torch.Tensor = x
        down_out: torch.Tensor | None = None

        for layer_idx, layer in enumerate(self.layers):
            if down_out is None:
                h = rmsnorm(res, weight=layer.norm1_w, eps=cfg.rms_norm_eps, backend=be)
            else:
                h, res = residual_rmsnorm(
                    down_out, res, weight=layer.norm1_w, eps=cfg.rms_norm_eps, backend=be
                )

            qkv = _linear_moe_attn(
                h,
                weight_mode=self.weight_mode,
                w_nat=layer.w_qkv,
                w8=layer.w8_qkv,
                prefill_gemm=self.prefill_gemm,
            )
            q = qkv[:, :q_dim].view(bsz, seq_len, h_q, hd)
            k = qkv[:, q_dim : q_dim + kv_dim].view(bsz, seq_len, h_kv, hd)
            v = qkv[:, q_dim + kv_dim :].view(bsz, seq_len, h_kv, hd).transpose(1, 2)

            if cfg.has_qk_norm:
                assert layer.q_norm_w is not None and layer.k_norm_w is not None
                q = rmsnorm(q.reshape(-1, hd).contiguous(), weight=layer.q_norm_w, eps=cfg.rms_norm_eps, backend=be).view(bsz, seq_len, h_q, hd).transpose(1, 2)
                k = rmsnorm(k.reshape(-1, hd).contiguous(), weight=layer.k_norm_w, eps=cfg.rms_norm_eps, backend=be).view(bsz, seq_len, h_kv, hd).transpose(1, 2)
            else:
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)

            q_rot = rope(q, cos_s, sin_s, backend=be)
            k_rot = rope(k, cos_s, sin_s, backend=be)

            if kv_cache is not None:
                if isinstance(kv_cache, PagedFP8KVCache) and pos == 0:
                    kv_cache.calibrate_layer_scales(layer_idx, k_rot, v)
                kv_cache.append_tokens(layer_idx, k_rot, v, pos, backend=be)
                if seq_len > 1 and pos == 0:
                    attn_out = gqa_attention(q_rot, k_rot, v, causal=True, backend=be, out_layout="bnhd")
                    attn_2d = attn_out.transpose(1, 2).reshape(bsz * seq_len, q_dim)
                else:
                    kv_cache.seq_lens.fill_(end)
                    is_fp8_kv = isinstance(kv_cache, PagedFP8KVCache)
                    attn_out = gqa_paged_decode(
                        q_rot,
                        kv_cache.k_cache[layer_idx],
                        kv_cache.v_cache[layer_idx],
                        kv_cache.block_table,
                        kv_cache.seq_lens,
                        k_scale=kv_cache.k_scales[layer_idx] if is_fp8_kv else None,
                        v_scale=kv_cache.v_scales[layer_idx] if is_fp8_kv else None,
                        backend=be,
                    )
                    attn_2d = attn_out.transpose(1, 2).contiguous().reshape(bsz * seq_len, q_dim)
            else:
                attn_out = gqa_attention(
                    q_rot, k_rot, v, causal=(seq_len > 1), backend=be, out_layout="bnhd"
                )
                attn_2d = attn_out.transpose(1, 2).reshape(bsz * seq_len, q_dim)

            o_out = _linear_moe_attn(
                attn_2d,
                weight_mode=self.weight_mode,
                w_nat=layer.w_o,
                w8=layer.w8_o,
                prefill_gemm=self.prefill_gemm,
            )
            h2, res = residual_rmsnorm(
                o_out, res, weight=layer.norm2_w, eps=cfg.rms_norm_eps, backend=be
            )

            router_logits = (
                gemv(h2, layer.w_router, backend="triton")
                if (self.device.type == "cuda" and h2.shape[0] <= 16)
                else torch.mm(h2, layer.w_router)
            )
            if self.weight_mode == "w8a16":
                assert layer.w8_gate_up is not None and layer.w8_down is not None
                w_gu, s_gu = layer.w8_gate_up
                w_dn, s_dn = layer.w8_down
            else:
                assert layer.w_gate_up is not None and layer.w_down is not None
                w_gu, s_gu = layer.w_gate_up, None
                w_dn, s_dn = layer.w_down, None
            down_out = fused_moe_ffn(
                h2,
                w_gu,
                w_dn,
                router_logits,
                cfg.num_experts_per_tok,
                use_sigmoid=False,
                renormalize=cfg.norm_topk_prob,
                scale_gu=s_gu,
                scale_down=s_dn,
                backend=be,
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
        kv_cache: PagedKVCache | PagedFP8KVCache | None = None,
        *,
        pos: int = 0,
        return_all_logits: bool = False,
    ) -> tuple[torch.Tensor, PagedKVCache | PagedFP8KVCache]:
        bsz, seq_len = input_ids.shape
        cache = self.make_cache(bsz) if kv_cache is None else kv_cache
        hidden = self.forward_hidden(input_ids, kv_cache=cache, pos=pos)
        if return_all_logits:
            logits = F.linear(hidden.reshape(bsz * seq_len, self.cfg.hidden_size), self.lm_head_w).view(
                bsz, seq_len, self.cfg.vocab_size
            )
        else:
            logits = F.linear(hidden[:, -1, :], self.lm_head_w).view(bsz, 1, self.cfg.vocab_size)
        return logits, cache

    @torch.no_grad()
    def decode_step(
        self,
        token_ids: torch.Tensor,
        kv_cache: PagedKVCache | PagedFP8KVCache,
        pos: int,
        *,
        use_cuda_graph: bool = True,
        clone_graph_out: bool = True,
    ) -> torch.Tensor:
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(1)
        if (
            use_cuda_graph
            and token_ids.shape == (1, 1)
            and self.device.type == "cuda"
            and self.dtype in (torch.float16, torch.bfloat16)
        ):
            runner = self._get_or_capture_cuda_graph(kv_cache)
            out = runner(token_ids.reshape(1), pos)
            return out.clone() if clone_graph_out else out
        hidden = self.forward_hidden(token_ids, kv_cache=kv_cache, pos=pos)
        return F.linear(hidden[:, 0, :], self.lm_head_w).view(token_ids.shape[0], 1, self.cfg.vocab_size)

    @torch.no_grad()
    def sample_next_token(
        self,
        logits: torch.Tensor,
        *,
        temperature: float = 0.0,
        top_k: int | None = 20,
        top_p: float = 0.95,
    ) -> torch.Tensor:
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
        stop_on_eos: bool = False,
        eos_token_id: int | None = None,
        kv_cache: PagedKVCache | PagedFP8KVCache | None = None,
        use_cuda_graph: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        bsz, prompt_len = input_ids.shape
        cache = (
            self.make_cache(bsz, max_seq_len=max(self.cfg.max_seq_len, prompt_len + max_new_tokens + 4))
            if kv_cache is None
            else kv_cache
        )
        # Ensure graph is captured BEFORE timing prefill/decode when use_cuda_graph is True?
        # Caller warms up generate() once before timing, so capture happens during warmup.
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        logits, cache = self.prefill(input_ids, kv_cache=cache, pos=0)
        next_tok = self.sample_next_token(logits, temperature=temperature, top_k=top_k, top_p=top_p)
        if is_cuda:
            torch.cuda.synchronize(self.device)
        t_pre = time.perf_counter()

        generated: list[torch.Tensor] = [next_tok.clone()]
        t_dec0 = time.perf_counter()
        cur_pos = prompt_len
        for _ in range(max_new_tokens - 1):
            step_logits = self.decode_step(
                next_tok, cache, cur_pos, use_cuda_graph=use_cuda_graph, clone_graph_out=False
            )
            next_tok = self.sample_next_token(
                step_logits, temperature=temperature, top_k=top_k, top_p=top_p
            )
            generated.append(next_tok.clone())
            cur_pos += 1
            if stop_on_eos and eos_token_id is not None and bsz == 1:
                if int(next_tok.item()) == eos_token_id:
                    break
        if is_cuda:
            torch.cuda.synchronize(self.device)
        t_dec1 = time.perf_counter()

        gen_tensor = torch.stack(generated, dim=1)
        full_ids = torch.cat([input_ids, gen_tensor], dim=1)
        ttft_ms = (t_pre - t0) * 1e3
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
