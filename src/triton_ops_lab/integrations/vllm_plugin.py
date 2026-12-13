"""Production vLLM V1 Out-of-Tree (OOT) Attention Backend Plugin for ``triton_ops_lab``.

Registers ``AttentionBackendEnum.TRITON_OPS_LAB`` via vLLM's official
``vllm.general_plugins`` entry-point + ``register_backend`` API without forking
vLLM or modifying ``triton_ops_lab``'s root ``pyproject.toml``.

Key capabilities on NVIDIA Ampere (SM80 / A100) and Ada/Hopper (SM89+):
- **Zero-I2F Software FP8 (E4M3FN) KV Cache on SM80 (A100)**: unlocks 2x KV
  compression (``--kv-cache-dtype fp8`` / ``fp8_e4m3``) where upstream
  ``TRITON_ATTN`` currently raises ``ValueError`` on SM80.
- **Wave-Quantized Split-KV Decode**: routes pure decode batches (``max_query_len == 1``)
  to ``gqa_paged_decode`` (Head-Grouped Tensor Core + SM-aware Split-KV +
  CUDA Graph safe, zero CPU-GPU sync).
- **Self-Contained Paged Mixed/Chunked Prefill**: ``gqa_paged_prefill`` handles
  arbitrary variable-length prefill, chunked prefill, prefix caching, mixed
  prefill+decode batches, sliding window, and SM80 FP8 KV cache in a single
  zero-spill Triton kernel.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

try:
    import triton
    import triton.language as tl

    from ..kernels.capture import capture
    from ..kernels.cpp_launcher import fast_launch_cubin
    from ..kernels.fp8_emul import fp8_e4m3fn_u8_to_dtype_prescaled
    from ..kernels.launch import has_approx_fdiv, needs_fp8_u8_emul
    from ..kernels.serving_attention import (
        LOG2E,
        SUPPORTED_BLOCK_SIZES,
        _cached_ones_scale,
        gqa_paged_decode,
        reshape_and_cache_paged,
    )

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    LOG2E = 1.4426950408889634
    SUPPORTED_BLOCK_SIZES = (16, 32, 64)

logger = logging.getLogger(__name__)

# Optional lazy binding to vLLM V1 base classes so this module can be imported
# and unit-tested cleanly on hosts without vLLM installed.
try:
    from vllm.v1.attention.backend import (
        AttentionBackend as _VllmAttentionBackend,
    )
    from vllm.v1.attention.backend import (
        AttentionCGSupport as _VllmAttentionCGSupport,
    )
    from vllm.v1.attention.backend import (
        AttentionImpl as _VllmAttentionImpl,
    )
    from vllm.v1.attention.backend import (
        AttentionMetadataBuilder as _VllmAttentionMetadataBuilder,
    )
    from vllm.v1.attention.backend import (
        AttentionType as _VllmAttentionType,
    )
    from vllm.v1.attention.backend import (
        MultipleOf as _VllmMultipleOf,
    )

    HAS_VLLM_V1 = True
except Exception:
    HAS_VLLM_V1 = False

    class _VllmAttentionBackend:  # type: ignore[no-redef]
        forward_includes_kv_cache_update: bool = True

    class _VllmAttentionImpl:  # type: ignore[no-redef]
        pass

    class _VllmAttentionMetadataBuilder:  # type: ignore[no-redef]
        def __init__(self, kv_cache_spec: Any, layer_names: Any, vllm_config: Any, device: Any) -> None:
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device

    class _VllmAttentionCGSupport:  # type: ignore[no-redef]
        ALWAYS = "ALWAYS"

    class _VllmAttentionType:  # type: ignore[no-redef]
        DECODER = "decoder"

    @dataclass(frozen=True)
    class _VllmMultipleOf:  # type: ignore[no-redef]
        base: int


if HAS_TRITON:

    @triton.jit
    def _gqa_paged_prefill_kernel(
        Q,
        K_cache,
        V_cache,
        Out,
        Cu_seqlens_q,
        Seq_lens,
        Block_table,
        K_scale,
        V_scale,
        H_Q,
        H_KV,
        MAX_BLOCKS_PER_SEQ,
        stride_qt,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_ks,
        stride_kh,
        stride_kd,
        stride_vb,
        stride_vs,
        stride_vh,
        stride_vd,
        stride_ot,
        stride_oh,
        stride_od,
        stride_btb,
        stride_bts,
        QK_SCALE,
        WINDOW_SIZE,
        GROUP_SIZE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        D: tl.constexpr,
        BM: tl.constexpr,
        CAUSAL: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        USE_APPROX_FDIV: tl.constexpr,
        FP8_U8_EMUL: tl.constexpr = False,
    ):
        """Variable-length paged GQA prefill / chunked-prefill / mixed-batch attention.

        Grid: ``(cdiv(max_seqlen_q, BM), num_reqs * H_Q)``.
        Each request ``req_id`` has ``q_len = cu_seqlens_q[req_id + 1] - cu_seqlens_q[req_id]``
        query tokens attending to ``kv_len = seq_lens[req_id]`` cached K/V tokens stored in
        paged ``[num_blocks, block_size, H_KV, D]`` tensors (BF16/FP16 or FP8 E4M3FN,
        including SM80 zero-I2F uint8 emulation).
        """
        tl.static_assert((D == 32) or (D == 64) or (D == 128))
        tl.static_assert((BLOCK_SIZE == 16) or (BLOCK_SIZE == 32) or (BLOCK_SIZE == 64))
        tl.static_assert(BM >= 16)
        tl.assume(H_Q > 0)
        tl.assume(H_KV > 0)
        tl.assume(stride_qd == 1)
        tl.assume(stride_kd == 1)
        tl.assume(stride_vd == 1)
        tl.assume(stride_od == 1)

        q_blk = tl.program_id(0)
        bh = tl.program_id(1)
        req_id = bh // H_Q
        hq = bh % H_Q
        hkv = hq // GROUP_SIZE

        q_start = tl.load(Cu_seqlens_q + req_id)
        q_end = tl.load(Cu_seqlens_q + req_id + 1)
        q_len = q_end - q_start
        if q_blk * BM >= q_len:
            return

        raw_kv_len = tl.load(Seq_lens + req_id)
        kv_len = tl.maximum(0, tl.minimum(raw_kv_len, MAX_BLOCKS_PER_SEQ * BLOCK_SIZE))
        context_len = tl.maximum(0, kv_len - q_len)

        offs_m = q_blk * BM + tl.arange(0, BM)
        mask_m = offs_m < q_len
        abs_q = context_len + offs_m

        ds = tl.max_contiguous(tl.multiple_of(tl.arange(0, D), D), D)
        offs_n = tl.arange(0, BLOCK_SIZE)

        q_tok = q_start + offs_m
        q_ptrs = (
            Q
            + tl.cast(q_tok[:, None], tl.int64) * stride_qt
            + tl.cast(hq, tl.int64) * stride_qh
            + ds[None, :]
        )
        q_tile = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        k_s = tl.load(K_scale).to(tl.float32)
        v_s = tl.load(V_scale).to(tl.float32)
        if FP8_U8_EMUL:
            k_s = k_s * tl.cast(256.0, tl.float32)
            v_s = v_s * tl.cast(256.0, tl.float32)
        qk_scale = tl.cast(QK_SCALE, tl.float32) * k_s

        if CAUSAL:
            max_abs_q = tl.minimum(kv_len - 1, context_len + tl.minimum(q_len - 1, (q_blk + 1) * BM - 1))
            end_blk = tl.cdiv(max_abs_q + 1, BLOCK_SIZE)
        else:
            end_blk = tl.cdiv(kv_len, BLOCK_SIZE)

        if HAS_WINDOW:
            min_abs_q = context_len + q_blk * BM
            start_pos = tl.maximum(0, min_abs_q - WINDOW_SIZE + 1)
            start_blk = start_pos // BLOCK_SIZE
        else:
            start_blk = 0

        bt_base = tl.cast(req_id, tl.int64) * stride_btb
        k_h_off = tl.cast(hkv, tl.int64) * stride_kh
        v_h_off = tl.cast(hkv, tl.int64) * stride_vh

        m_i = tl.full((BM,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BM,), dtype=tl.float32)
        acc = tl.zeros((BM, D), dtype=tl.float32)
        neg_inf = tl.cast(-float("inf"), tl.float32)

        for blk_idx in range(start_blk, end_blk):
            phys_blk = tl.load(Block_table + bt_base + tl.cast(blk_idx, tl.int64) * stride_bts).to(tl.int64)
            kv_pos = blk_idx * BLOCK_SIZE + offs_n
            mask_n = kv_pos < kv_len

            k_ptrs = (
                K_cache
                + phys_blk * stride_kb
                + tl.cast(offs_n[:, None], tl.int64) * stride_ks
                + k_h_off
                + ds[None, :]
            )
            v_ptrs = (
                V_cache
                + phys_blk * stride_vb
                + tl.cast(offs_n[:, None], tl.int64) * stride_vs
                + v_h_off
                + ds[None, :]
            )
            k_raw = tl.load(k_ptrs, mask=mask_n[:, None], other=0)
            v_raw = tl.load(v_ptrs, mask=mask_n[:, None], other=0)

            if FP8_U8_EMUL:
                k_tile = fp8_e4m3fn_u8_to_dtype_prescaled(k_raw, q_tile.dtype)
                v_tile = fp8_e4m3fn_u8_to_dtype_prescaled(v_raw, q_tile.dtype)
            else:
                k_tile = k_raw.to(q_tile.dtype)
                v_tile = v_raw.to(q_tile.dtype)

            scores = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * qk_scale
            valid = mask_n[None, :]
            if CAUSAL:
                valid = valid & (kv_pos[None, :] <= abs_q[:, None])
            if HAS_WINDOW:
                valid = valid & (kv_pos[None, :] >= abs_q[:, None] - WINDOW_SIZE + 1)
            scores = tl.where(valid, scores, neg_inf)

            m_blk = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            safe_m_new = tl.where(m_new == neg_inf, tl.cast(0.0, tl.float32), m_new)
            alpha = tl.where(m_i == neg_inf, tl.cast(0.0, tl.float32), tl.math.exp2(m_i - safe_m_new))
            p = tl.where(valid, tl.math.exp2(scores - safe_m_new[:, None]), tl.cast(0.0, tl.float32))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(q_tile.dtype), v_tile, out_dtype=tl.float32)
            m_i = m_new

        one = tl.cast(1.0, tl.float32)
        safe_l = tl.where(l_i > 0.0, l_i, one)
        if USE_APPROX_FDIV:
            inv_l = tl.where(l_i > 0.0, tl.fdiv(one, safe_l, approx=True), tl.cast(0.0, tl.float32))
        else:
            inv_l = tl.where(l_i > 0.0, one / safe_l, tl.cast(0.0, tl.float32))
        res = (acc * (inv_l * v_s)[:, None]).to(Out.dtype.element_ty)

        o_ptrs = (
            Out
            + tl.cast(q_tok[:, None], tl.int64) * stride_ot
            + tl.cast(hq, tl.int64) * stride_oh
            + ds[None, :]
        )
        tl.store(o_ptrs, res, mask=mask_m[:, None])
else:
    _gqa_paged_prefill_kernel = None


def gqa_paged_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    max_seqlen_q: int | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    scale: float | None = None,
    causal: bool = True,
    window_size: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute paged variable-length GQA prefill / chunked prefill / mixed batch attention.

    Supports BF16/FP16 and FP8 E4M3FN KV caches (including SM80 zero-I2F uint8 emulation).
    """
    if not HAS_TRITON:
        raise RuntimeError("gqa_paged_prefill requires Triton with CUDA support")
    _, h_q, d = q.shape
    _, block_size, h_kv, _ = k_cache.shape
    if block_size not in SUPPORTED_BLOCK_SIZES:
        raise ValueError(f"block_size must be in {SUPPORTED_BLOCK_SIZES}, got {block_size}")
    if h_q % h_kv != 0:
        raise ValueError(f"num_heads ({h_q}) must be divisible by num_kv_heads ({h_kv})")
    group_size = h_q // h_kv

    cu_q = cu_seqlens_q if (cu_seqlens_q.dtype == torch.int32 and cu_seqlens_q.is_contiguous()) else cu_seqlens_q.to(torch.int32).contiguous()
    sl = seq_lens if (seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()) else seq_lens.to(torch.int32).contiguous()
    bt = block_table if (block_table.dtype == torch.int32 and block_table.is_contiguous()) else block_table.to(torch.int32).contiguous()
    num_reqs = cu_q.numel() - 1

    if out is None:
        out = torch.empty_like(q)
    if num_reqs <= 0 or q.shape[0] == 0:
        return out

    if max_seqlen_q is None:
        max_seqlen_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    if max_seqlen_q <= 0:
        return out

    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    qk_scale = sm_scale * LOG2E
    ones = _cached_ones_scale(q.device)
    ks = ones if k_scale is None else k_scale.to(device=q.device, dtype=torch.float32).reshape(-1)
    vs = ones if v_scale is None else v_scale.to(device=q.device, dtype=torch.float32).reshape(-1)

    fp8_emul = needs_fp8_u8_emul(k_cache)
    kc_arg = k_cache.view(torch.uint8) if fp8_emul else k_cache
    vc_arg = v_cache.view(torch.uint8) if fp8_emul else v_cache

    has_window = window_size is not None and int(window_size) > 0
    win_int = int(window_size) if has_window else 0
    bm = 32 if max_seqlen_q >= 16 else 16
    approx_fdiv = has_approx_fdiv()
    num_warps = 4
    num_stages = 2

    grid = (triton.cdiv(max_seqlen_q, bm), num_reqs * h_q)
    args = (
        q,
        kc_arg,
        vc_arg,
        out,
        cu_q,
        sl,
        bt,
        ks,
        vs,
        h_q,
        h_kv,
        bt.shape[1],
        *q.stride(),
        *kc_arg.stride(),
        *vc_arg.stride(),
        *out.stride(),
        *bt.stride(),
        qk_scale,
        win_int,
        group_size,
        block_size,
        d,
        bm,
        bool(causal),
        has_window,
        approx_fdiv,
        fp8_emul,
    )
    key = (
        "gqa_paged_prefill",
        q.dtype,
        kc_arg.dtype,
        out.dtype,
        group_size,
        block_size,
        d,
        bm,
        bool(causal),
        has_window,
        approx_fdiv,
        fp8_emul,
    )
    if not fast_launch_cubin(
        key,
        _gqa_paged_prefill_kernel,
        grid,
        args,
        num_warps=num_warps,
        num_stages=num_stages,
        label="gqa-paged-prefill",
    ):
        c = _gqa_paged_prefill_kernel[grid](*args, num_warps=num_warps, num_stages=num_stages)
        capture(c, "gqa-paged-prefill")
    return out


def _is_fp8_kv_dtype(kv_cache_dtype: str | None) -> bool:
    return bool(kv_cache_dtype and str(kv_cache_dtype).startswith("fp8"))


def _split_vllm_kv_cache(
    kv_cache: torch.Tensor,
    head_size: int,
    kv_cache_dtype: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert vLLM V1 4D ``[B, H, N, 2*D]`` or 5D ``[2, B, N, H, D]`` KV cache into
    ``(k_cache, v_cache)`` of logical shape ``[num_blocks, block_size, num_kv_heads, head_size]``.
    """
    if kv_cache.ndim == 5 and kv_cache.shape[0] == 2:
        k_cache, v_cache = kv_cache[0], kv_cache[1]
    elif kv_cache.ndim == 4:
        # vLLM V1 standard logical shape: (num_blocks, num_kv_heads, block_size, 2 * head_size)
        k_cache, v_cache = kv_cache.transpose(1, 2).split(head_size, dim=-1)
    else:
        raise ValueError(f"Unsupported vLLM KV cache shape: {tuple(kv_cache.shape)}")

    if _is_fp8_kv_dtype(kv_cache_dtype):
        fp8_dtype = torch.float8_e4m3fn
        if k_cache.dtype != fp8_dtype:
            k_cache = k_cache.view(fp8_dtype)
            v_cache = v_cache.view(fp8_dtype)
    return k_cache, v_cache


@dataclass
class TritonOpsLabV1Metadata:
    """Attention metadata passed from ``TritonOpsLabV1MetadataBuilder`` to ``Impl.forward``."""

    num_actual_tokens: int
    num_reqs: int
    max_query_len: int
    max_seq_len: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    causal: bool = True


class TritonOpsLabV1MetadataBuilder(_VllmAttentionMetadataBuilder):
    """CUDA-Graph-safe vLLM V1 metadata builder for ``TritonOpsLabV1AttentionBackend``."""

    _cudagraph_support: ClassVar[Any] = _VllmAttentionCGSupport.ALWAYS
    supports_draft_decode_metadata_update: bool = True

    def __init__(
        self,
        kv_cache_spec: Any,
        layer_names: list[str],
        vllm_config: Any,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.block_size = int(kv_cache_spec.block_size)

    def build_for_cudagraph_capture(self, common_attn_metadata: Any) -> TritonOpsLabV1Metadata:
        meta = self.build(0, common_attn_metadata)
        meta.seq_lens.fill_(1)
        return meta

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: Any,
        fast_build: bool = False,
    ) -> TritonOpsLabV1Metadata:
        del common_prefix_len, fast_build
        causal_raw = getattr(common_attn_metadata, "causal", True)
        causal = bool(causal_raw) if not isinstance(causal_raw, torch.Tensor) else True
        return TritonOpsLabV1Metadata(
            num_actual_tokens=int(common_attn_metadata.num_actual_tokens),
            num_reqs=int(common_attn_metadata.num_reqs),
            max_query_len=int(common_attn_metadata.max_query_len),
            max_seq_len=int(common_attn_metadata.max_seq_len),
            query_start_loc=common_attn_metadata.query_start_loc,
            seq_lens=common_attn_metadata.seq_lens,
            block_table=common_attn_metadata.block_table_tensor,
            causal=causal,
        )

    def update_draft_decode_metadata(self, _metadata: TritonOpsLabV1Metadata) -> None:
        pass


class TritonOpsLabV1AttentionImpl(_VllmAttentionImpl):
    """vLLM V1 ``AttentionImpl`` backed by ``triton_ops_lab`` paged GQA & SM80 FP8 kernels."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: Any = _VllmAttentionType.DECODER,
        kv_sharing_target_layer_name: Any = None,
        sinks: torch.Tensor | None = None,
        **extra_kwargs: Any,
    ) -> None:
        del kv_sharing_target_layer_name, extra_kwargs
        if alibi_slopes is not None:
            raise NotImplementedError("TritonOpsLabV1AttentionImpl does not support alibi_slopes")
        if logits_soft_cap is not None and logits_soft_cap > 0:
            raise NotImplementedError("TritonOpsLabV1AttentionImpl does not support logits_soft_cap")
        if sinks is not None:
            raise NotImplementedError("TritonOpsLabV1AttentionImpl does not support attention sinks")
        self.num_heads = int(num_heads)
        self.head_size = int(head_size)
        self.scale = float(scale)
        self.num_kv_heads = int(num_kv_heads)
        self.sliding_window = int(sliding_window) if sliding_window is not None and sliding_window > 0 else None
        self.kv_cache_dtype = str(kv_cache_dtype)
        self.attn_type = attn_type
        # Never request FP8 query quantization: we keep Q in BF16/FP16 and
        # decode FP8 KV online (zero-I2F on SM80, native on SM89+).
        self.supports_quant_query_input = False

    def fused_output_quant_supported(self, quant_key: Any) -> bool:
        del quant_key
        return False

    def do_kv_cache_update(
        self,
        layer: Any,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if key is None or value is None or slot_mapping is None or key.numel() == 0:
            return
        k_cache, v_cache = _split_vllm_kv_cache(kv_cache, self.head_size, self.kv_cache_dtype)
        is_fp8 = _is_fp8_kv_dtype(self.kv_cache_dtype)
        k_scale = getattr(layer, "_k_scale", None) if is_fp8 else None
        v_scale = getattr(layer, "_v_scale", None) if is_fp8 else None
        reshape_and_cache_paged(
            key,
            value,
            k_cache,
            v_cache,
            slot_mapping,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def forward(
        self,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor,
        attn_metadata: TritonOpsLabV1Metadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del key, value
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("Fused FP8 output quantization is not supported by TRITON_OPS_LAB")
        if attn_metadata is None:
            return output.fill_(0)

        num_actual = attn_metadata.num_actual_tokens
        if num_actual == 0:
            return output

        k_cache, v_cache = _split_vllm_kv_cache(kv_cache, self.head_size, self.kv_cache_dtype)
        is_fp8 = _is_fp8_kv_dtype(self.kv_cache_dtype)
        k_scale = getattr(layer, "_k_scale", None) if is_fp8 else None
        v_scale = getattr(layer, "_v_scale", None) if is_fp8 else None

        q_act = query[:num_actual]
        out_act = output[:num_actual]

        # Fast path: pure decode batch (1 query token per request) -> Head-Grouped
        # Wave-Quantized Split-KV Tensor Core kernel (CUDA Graph safe).
        if attn_metadata.max_query_len == 1 and num_actual == attn_metadata.num_reqs:
            gqa_paged_decode(
                q_act,
                k_cache,
                v_cache,
                attn_metadata.block_table[: attn_metadata.num_reqs],
                attn_metadata.seq_lens[: attn_metadata.num_reqs],
                k_scale=k_scale,
                v_scale=v_scale,
                scale=self.scale,
                split_kv="auto",
                window_size=self.sliding_window,
                out=out_act,
            )
            return output

        # General path: prefill / chunked prefill / prefix-cached / mixed batches.
        gqa_paged_prefill(
            q_act,
            k_cache,
            v_cache,
            attn_metadata.query_start_loc[: attn_metadata.num_reqs + 1],
            attn_metadata.seq_lens[: attn_metadata.num_reqs],
            attn_metadata.block_table[: attn_metadata.num_reqs],
            max_seqlen_q=attn_metadata.max_query_len,
            k_scale=k_scale,
            v_scale=v_scale,
            scale=self.scale,
            causal=attn_metadata.causal,
            window_size=self.sliding_window,
            out=out_act,
        )
        return output


class TritonOpsLabV1AttentionBackend(_VllmAttentionBackend):
    """Official vLLM V1 ``AttentionBackend`` descriptor for ``TRITON_OPS_LAB``."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
    ]
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "TRITON_OPS_LAB"

    @staticmethod
    def get_impl_cls() -> type[TritonOpsLabV1AttentionImpl]:
        return TritonOpsLabV1AttentionImpl

    @staticmethod
    def get_builder_cls() -> type[TritonOpsLabV1MetadataBuilder]:
        return TritonOpsLabV1MetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [32, 64, 128]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec: Any = None) -> list[int | Any]:
        del kv_cache_spec
        return [16, 32, 64]

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, int, int, int, int]:
        del cache_dtype_str
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        return block_size is None or block_size in SUPPORTED_BLOCK_SIZES

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: Any) -> bool:
        return str(attn_type) == str(_VllmAttentionType.DECODER)

    @classmethod
    def supports_compute_capability(cls, capability: Any) -> bool:
        if capability is None:
            return False
        major = getattr(capability, "major", None)
        if major is None and isinstance(capability, tuple) and len(capability) >= 1:
            major = capability[0]
        return major is not None and int(major) >= 8


def register() -> str:
    """Re-entrant ``vllm.general_plugins`` registration hook.

    Dynamically registers ``AttentionBackendEnum.TRITON_OPS_LAB`` so users can run:
    ``vllm serve <model> --attention-backend TRITON_OPS_LAB --kv-cache-dtype fp8``
    (including on NVIDIA A100 SM80!).
    """
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        register_backend,
    )

    cls_path = "triton_ops_lab.integrations.vllm_plugin.TritonOpsLabV1AttentionBackend"
    if "TRITON_OPS_LAB" not in AttentionBackendEnum._member_map_:
        register_backend("TRITON_OPS_LAB", cls_path)
    else:
        register_backend(AttentionBackendEnum["TRITON_OPS_LAB"], cls_path)

    if os.environ.get("VLLM_TRITON_OPS_LAB_OVERRIDE_TRITON_ATTN") == "1":
        register_backend(AttentionBackendEnum.TRITON_ATTN, cls_path)
        logger.info("Overrode vLLM TRITON_ATTN with %s", cls_path)
    return cls_path


__all__ = [
    "HAS_VLLM_V1",
    "TritonOpsLabV1AttentionBackend",
    "TritonOpsLabV1AttentionImpl",
    "TritonOpsLabV1Metadata",
    "TritonOpsLabV1MetadataBuilder",
    "gqa_paged_prefill",
    "register",
]
