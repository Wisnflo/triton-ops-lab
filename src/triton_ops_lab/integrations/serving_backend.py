"""vLLM / SGLang-compatible Attention Backend adapter for triton_ops_lab GQA & MLA.

Follows the vLLM v1 / SGLang ``AttentionBackend`` + ``AttentionImpl`` contract
without requiring ``vllm`` or ``sglang`` at import time. Supports:
- Standard GQA via ``triton_ops_lab.ops.gqa_attention`` / ``triton_ops_lab::gqa_attention``
- Absorbed MLA via ``triton_ops_lab.ops.mla_attention`` / ``triton_ops_lab::mla_attention``
- Production Paged KV Cache (``block_table``, ``block_size in {16, 32, 64}``) +
  2-stage Split-KV Decode (zero ``atomic_add``) + FP8 (``float8_e4m3fn``) online dequant
- Variable-length Ragged (``cu_seqlens``) Prefill for GQA and DeepSeek-MLA
- Zero-overhead native C++ CUBIN Launcher binding for fixed-shape decode buffers
  (``prepare_gqa_decode_cpp``), gracefully unavailable on non-Linux/non-CUDA hosts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ..ops import (
    gqa_attention,
    gqa_paged_decode,
    gqa_ragged_prefill,
    mla_attention,
    mla_paged_decode,
    mla_ragged_prefill,
)


@dataclass(frozen=True)
class AttentionMetadata:
    """Serving-engine attention metadata for contiguous, ragged prefill, and paged/FP8 decode."""

    is_prefill: bool
    seq_len_q: int
    seq_len_kv: int
    causal: bool = True
    use_mla: bool = False
    scale: float | None = None
    # Phase 6 production serving extensions (optional; backward-compatible defaults)
    block_table: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int | None = None
    k_scale: torch.Tensor | float | None = None
    v_scale: torch.Tensor | float | None = None
    kv_scale: torch.Tensor | float | None = None
    k_rope_scale: torch.Tensor | float | None = None
    split_kv: str | int | bool = "auto"
    window_size: int | None = None


def prepare_gqa_decode_cpp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    config: dict[str, Any] | None = None,
):
    """Bind a CUDA GQA decode kernel directly to the native C++ CUBIN Launcher.

    Eliminates Python dispatch overhead for repeated fixed-address decode steps
    (e.g., static KV-cache decode loops). Raises ``CppLauncherUnavailable`` on
    non-Linux or non-CUDA hosts.
    """
    import math

    import triton

    from ..contracts import BoundTensorGuard
    from ..kernels.cpp_launcher import bind_cpp_cubin_kernel
    from ..kernels.gqa import LOG2E, _gqa_attention
    from ..kernels.launch import has_approx_fdiv

    cfg = dict(config or {"bm": 32, "bn": 32, "warps": 4, "stages": 2})
    b, h_q, n_q, d = q.shape
    h_kv, n_kv = k.shape[1], k.shape[2]
    group_size = h_q // h_kv
    guard = BoundTensorGuard((q, k, v))
    qk_scale = (1.0 / math.sqrt(d)) * LOG2E
    approx_fdiv = has_approx_fdiv()
    device, dtype = q.device, q.dtype
    dummy_out = torch.empty((b, h_q, n_q, d), device=device, dtype=dtype)
    launch = bind_cpp_cubin_kernel(
        _gqa_attention,
        (triton.cdiv(n_q, cfg["bm"]), b * h_q),
        (
            q,
            k,
            v,
            dummy_out,
            h_q,
            n_q,
            n_kv,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *dummy_out.stride(),
            qk_scale,
            group_size,
            d,
            causal,
            cfg["bm"],
            cfg["bn"],
            approx_fdiv,
        ),
        num_warps=cfg["warps"],
        num_stages=cfg["stages"],
        label="gqa-decode-cpp-prepared",
        out_index=3,
        maxnreg=cfg.get("maxnreg"),
    )

    def invoke():
        guard.check()
        return launch(torch.empty((b, h_q, n_q, d), device=device, dtype=dtype))

    invoke.compiled = launch.compiled
    invoke.cpp_kernel = launch.cpp_kernel
    return invoke


class TritonOpsLabAttentionImpl:
    """Serving-engine AttentionImpl backed by triton_ops_lab GQA / MLA / Paged / FP8 kernels."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float | None = None,
        num_kv_heads: int | None = None,
        *,
        use_mla: bool = False,
        kv_lora_rank: int | None = None,
        qk_rope_head_dim: int | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads or num_heads
        self.use_mla = use_mla
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.config = config
        if not use_mla and self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
        kv_cache: Any = None,
        attn_metadata: AttentionMetadata | None = None,
        *,
        q_rope: torch.Tensor | None = None,
        k_rope: torch.Tensor | None = None,
        backend: str | None = None,
    ) -> torch.Tensor:
        """Execute contiguous, ragged prefill, or paged/Split-KV/FP8 decode attention."""
        meta = attn_metadata or AttentionMetadata(
            is_prefill=query.ndim == 4 and query.shape[2] > 1,
            seq_len_q=query.shape[2] if query.ndim == 4 else query.shape[0],
            seq_len_kv=(
                (key.shape[1] if self.use_mla else key.shape[2])
                if key is not None and key.ndim >= 3
                else 0
            ),
            causal=query.ndim == 4 and query.shape[2] > 1,
            use_mla=self.use_mla,
            scale=self.scale,
        )
        chosen_backend = backend or ("triton" if query.is_cuda else "reference")
        eff_scale = meta.scale if meta.scale is not None else self.scale

        # 1. Variable-length Ragged (cu_seqlens) Prefill
        if meta.cu_seqlens_q is not None:
            if self.use_mla or meta.use_mla:
                if q_rope is None or k_rope is None or key is None:
                    raise ValueError("MLA ragged prefill requires q_rope, kv_latent (key), and k_rope")
                return mla_ragged_prefill(
                    query,
                    q_rope,
                    key,
                    k_rope,
                    meta.cu_seqlens_q,
                    meta.cu_seqlens_k,
                    max_seqlen_q=meta.max_seqlen_q,
                    causal=meta.causal,
                    scale=eff_scale,
                    backend="triton" if chosen_backend == "triton_op" else chosen_backend,
                    config=self.config if chosen_backend == "triton" else None,
                )
            if key is None or value is None:
                raise ValueError("GQA ragged prefill requires key and value tensors")
            return gqa_ragged_prefill(
                query,
                key,
                value,
                meta.cu_seqlens_q,
                meta.cu_seqlens_k,
                max_seqlen_q=meta.max_seqlen_q,
                causal=meta.causal,
                window_size=meta.window_size,
                backend="triton" if chosen_backend == "triton_op" else chosen_backend,
                config=self.config if chosen_backend == "triton" else None,
            )

        # 2. Paged KV Cache (+ Split-KV + optional FP8 online dequant) Decode
        if meta.block_table is not None and meta.seq_lens is not None:
            if self.use_mla or meta.use_mla:
                if q_rope is None:
                    raise ValueError("MLA paged decode requires q_rope")
                if isinstance(kv_cache, tuple) and len(kv_cache) == 2:
                    kv_latent_cache, k_rope_cache = kv_cache
                elif isinstance(kv_cache, torch.Tensor) and self.kv_lora_rank is not None:
                    kv_latent_cache = kv_cache[..., : self.kv_lora_rank].contiguous()
                    k_rope_cache = kv_cache[..., self.kv_lora_rank :].contiguous()
                elif key is not None and k_rope is not None:
                    kv_latent_cache, k_rope_cache = key, k_rope
                else:
                    raise ValueError(
                        "MLA paged decode requires kv_cache=(kv_latent_cache, k_rope_cache) "
                        "or combined kv_cache tensor with kv_lora_rank set"
                    )
                return mla_paged_decode(
                    query,
                    q_rope,
                    kv_latent_cache,
                    k_rope_cache,
                    meta.block_table,
                    meta.seq_lens,
                    kv_scale=meta.kv_scale,
                    k_rope_scale=meta.k_rope_scale,
                    scale=eff_scale,
                    split_kv=meta.split_kv,
                    backend="triton" if chosen_backend == "triton_op" else chosen_backend,
                )
            if isinstance(kv_cache, torch.Tensor) and kv_cache.ndim == 5 and kv_cache.shape[0] == 2:
                k_cache, v_cache = kv_cache[0], kv_cache[1]
            elif isinstance(kv_cache, tuple) and len(kv_cache) == 2:
                k_cache, v_cache = kv_cache
            elif key is not None and value is not None:
                k_cache, v_cache = key, value
            else:
                raise ValueError("GQA paged decode requires kv_cache=(k_cache, v_cache) or 5D kv_cache")
            return gqa_paged_decode(
                query,
                k_cache,
                v_cache,
                meta.block_table,
                meta.seq_lens,
                k_scale=meta.k_scale,
                v_scale=meta.v_scale,
                scale=eff_scale,
                split_kv=meta.split_kv,
                window_size=meta.window_size,
                backend="triton" if chosen_backend == "triton_op" else chosen_backend,
            )

        # 3. Standard Contiguous GQA / MLA
        if self.use_mla or meta.use_mla:
            if q_rope is None or k_rope is None or key is None:
                raise ValueError("MLA mode requires q_rope, key (kv_latent), and k_rope tensors")
            if chosen_backend == "triton_op":
                from .. import triton_ops  # noqa: F401

                return torch.ops.triton_ops_lab.mla_attention(
                    query, q_rope, key, k_rope, meta.causal, float(eff_scale or 0.0)
                )
            return mla_attention(
                query,
                q_rope,
                key,
                k_rope,
                causal=meta.causal,
                scale=eff_scale,
                backend=chosen_backend,
                config=self.config if chosen_backend == "triton" else None,
            )

        if key is None or value is None:
            raise ValueError("GQA mode requires key and value tensors")
        if chosen_backend == "triton_op":
            from .. import triton_ops  # noqa: F401

            return torch.ops.triton_ops_lab.gqa_attention(query, key, value, meta.causal)
        return gqa_attention(
            query,
            key,
            value,
            causal=meta.causal,
            backend=chosen_backend,
            config=self.config if chosen_backend == "triton" else None,
        )


class TritonOpsLabAttentionBackend:
    """vLLM v1 / SGLang AttentionBackend descriptor for triton_ops_lab."""

    @staticmethod
    def get_name() -> str:
        return "TRITON_OPS_LAB"

    @staticmethod
    def get_impl_cls() -> type[TritonOpsLabAttentionImpl]:
        return TritonOpsLabAttentionImpl

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
    ) -> tuple[int, int, int, int, int]:
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_mla_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
    ) -> tuple[int, int, int]:
        return (num_blocks, block_size, kv_lora_rank + qk_rope_head_dim)
