"""Phase 14 tests for the vLLM V1 OOT Attention Backend plugin (``vllm_plugin.py``)."""

from __future__ import annotations

import math
import sys
import types
from dataclasses import dataclass

import pytest
import torch

from triton_ops_lab.integrations.vllm_plugin import (
    TritonOpsLabV1AttentionBackend,
    TritonOpsLabV1AttentionImpl,
    TritonOpsLabV1Metadata,
    TritonOpsLabV1MetadataBuilder,
    _split_vllm_kv_cache,
    gqa_paged_prefill,
    register,
)


def _reference_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    scale: float,
    causal: bool = True,
    window_size: int | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """Exact FP32 reference for variable-length paged GQA (prefill / chunked / mixed / decode)."""
    _, h_q, d = q.shape
    _, block_size, h_kv, _ = k_cache.shape
    group_size = h_q // h_kv
    out = torch.empty_like(q, dtype=torch.float32)
    num_reqs = cu_seqlens_q.numel() - 1
    for r in range(num_reqs):
        qs = int(cu_seqlens_q[r].item())
        qe = int(cu_seqlens_q[r + 1].item())
        q_len = qe - qs
        kv_len = int(seq_lens[r].item())
        ctx_len = kv_len - q_len
        num_blks = (kv_len + block_size - 1) // block_size
        blks = block_table[r, :num_blks].to(torch.long)
        k_seq = k_cache[blks].reshape(-1, h_kv, d)[:kv_len].to(torch.float32) * k_scale
        v_seq = v_cache[blks].reshape(-1, h_kv, d)[:kv_len].to(torch.float32) * v_scale
        k_rep = k_seq.repeat_interleave(group_size, dim=1).permute(1, 0, 2)  # [H_q, kv_len, D]
        v_rep = v_seq.repeat_interleave(group_size, dim=1).permute(1, 0, 2)
        q_req = q[qs:qe].to(torch.float32).permute(1, 0, 2)  # [H_q, q_len, D]
        scores = torch.matmul(q_req, k_rep.transpose(-1, -2)) * scale  # [H_q, q_len, kv_len]
        q_pos = torch.arange(ctx_len, ctx_len + q_len, device=q.device)[:, None]
        k_pos = torch.arange(kv_len, device=q.device)[None, :]
        mask = torch.ones((q_len, kv_len), dtype=torch.bool, device=q.device)
        if causal:
            mask &= k_pos <= q_pos
        if window_size is not None and window_size > 0:
            mask &= k_pos >= (q_pos - window_size + 1)
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o_req = torch.matmul(probs, v_rep).permute(1, 0, 2)
        out[qs:qe] = o_req
    return out.to(q.dtype)


# ---------------------------------------------------------------------------
# CPU Contract & Mock Plugin Registration Tests
# ---------------------------------------------------------------------------


def test_cpu_vllm_backend_descriptor_capabilities():
    assert TritonOpsLabV1AttentionBackend.get_name() == "TRITON_OPS_LAB"
    assert TritonOpsLabV1AttentionBackend.get_impl_cls() is TritonOpsLabV1AttentionImpl
    assert TritonOpsLabV1AttentionBackend.get_builder_cls() is TritonOpsLabV1MetadataBuilder
    assert TritonOpsLabV1AttentionBackend.forward_includes_kv_cache_update is False
    assert TritonOpsLabV1AttentionBackend.get_supported_head_sizes() == [32, 64, 128]
    assert TritonOpsLabV1AttentionBackend.supports_block_size(16)
    assert TritonOpsLabV1AttentionBackend.supports_block_size(32)
    assert TritonOpsLabV1AttentionBackend.supports_block_size(64)
    assert not TritonOpsLabV1AttentionBackend.supports_block_size(12)
    assert TritonOpsLabV1AttentionBackend.supports_compute_capability((8, 0))
    assert TritonOpsLabV1AttentionBackend.supports_compute_capability((8, 9))
    assert TritonOpsLabV1AttentionBackend.supports_compute_capability((9, 0))
    assert not TritonOpsLabV1AttentionBackend.supports_compute_capability((7, 5))
    assert "fp8" in TritonOpsLabV1AttentionBackend.supported_kv_cache_dtypes
    assert "fp8_e4m3" in TritonOpsLabV1AttentionBackend.supported_kv_cache_dtypes
    assert TritonOpsLabV1AttentionBackend.get_kv_cache_shape(10, 16, 4, 128) == (2, 10, 16, 4, 128)


def test_cpu_split_vllm_kv_cache_layouts():
    # 4D vLLM V1 logical layout: (num_blocks, num_kv_heads, block_size, 2 * head_size)
    kv4 = torch.empty((4, 8, 16, 256), dtype=torch.bfloat16)
    k4, v4 = _split_vllm_kv_cache(kv4, head_size=128, kv_cache_dtype="auto")
    assert k4.shape == (4, 16, 8, 128)
    assert v4.shape == (4, 16, 8, 128)
    assert k4.stride(-1) == 1 and v4.stride(-1) == 1

    # 4D uint8 storage viewed as float8_e4m3fn
    kv4_u8 = torch.empty((4, 8, 16, 256), dtype=torch.uint8)
    k4_fp8, v4_fp8 = _split_vllm_kv_cache(kv4_u8, head_size=128, kv_cache_dtype="fp8")
    assert k4_fp8.dtype == torch.float8_e4m3fn
    assert v4_fp8.dtype == torch.float8_e4m3fn
    assert k4_fp8.shape == (4, 16, 8, 128)

    # 5D layout: (2, num_blocks, block_size, num_kv_heads, head_size)
    kv5 = torch.empty((2, 4, 16, 8, 128), dtype=torch.bfloat16)
    k5, v5 = _split_vllm_kv_cache(kv5, head_size=128, kv_cache_dtype="auto")
    assert k5.shape == (4, 16, 8, 128)
    assert v5.shape == (4, 16, 8, 128)


def test_cpu_register_reentrant_with_mock_vllm(monkeypatch):
    registered: dict[str, str] = {}

    class _FakeEnum:
        _member_map_: dict[str, object] = {}
        TRITON_ATTN = "TRITON_ATTN"

        @classmethod
        def __class_getitem__(cls, name: str):
            return cls._member_map_[name]

    def _fake_register_backend(backend, class_path=None):
        key = backend if isinstance(backend, str) else str(backend)
        if isinstance(backend, str):
            _FakeEnum._member_map_[backend] = backend
        registered[key] = class_path

    fake_reg = types.ModuleType("vllm.v1.attention.backends.registry")
    fake_reg.AttentionBackendEnum = _FakeEnum  # type: ignore[attr-defined]
    fake_reg.register_backend = _fake_register_backend  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.v1", types.ModuleType("vllm.v1"))
    monkeypatch.setitem(sys.modules, "vllm.v1.attention", types.ModuleType("vllm.v1.attention"))
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends", types.ModuleType("vllm.v1.attention.backends"))
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", fake_reg)

    path1 = register()
    path2 = register()  # Must be idempotent / re-entrant
    assert path1 == path2
    assert path1.endswith("TritonOpsLabV1AttentionBackend")
    assert registered["TRITON_OPS_LAB"] == path1
    assert "TRITON_ATTN" not in registered


def test_cpu_metadata_builder_contract():
    @dataclass
    class _FakeSpec:
        block_size: int = 16

    @dataclass
    class _FakeCommon:
        num_actual_tokens: int
        num_reqs: int
        max_query_len: int
        max_seq_len: int
        query_start_loc: torch.Tensor
        seq_lens: torch.Tensor
        block_table_tensor: torch.Tensor
        causal: bool = True

    builder = TritonOpsLabV1MetadataBuilder(_FakeSpec(), ["layer.0"], None, torch.device("cpu"))
    common = _FakeCommon(
        num_actual_tokens=4,
        num_reqs=4,
        max_query_len=1,
        max_seq_len=64,
        query_start_loc=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32),
        seq_lens=torch.tensor([12, 32, 64, 5], dtype=torch.int32),
        block_table_tensor=torch.zeros((4, 4), dtype=torch.int32),
    )
    meta = builder.build(0, common)
    assert isinstance(meta, TritonOpsLabV1Metadata)
    assert meta.num_actual_tokens == 4 and meta.max_query_len == 1
    cg_meta = builder.build_for_cudagraph_capture(common)
    assert torch.all(cg_meta.seq_lens == 1)


# ---------------------------------------------------------------------------
# GPU Correctness Tests (BF16 + SM80 Zero-I2F FP8 KV + Chunked/Mixed + CUDAGraph)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("kv_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("layout", ["4d_v1", "5d"])
def test_gpu_vllm_plugin_mixed_prefill_chunked_and_decode(kv_dtype, layout):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(42)
    device = torch.device("cuda")
    h_q, h_kv, d, block_size = 32, 4, 128, 16
    scale = 1.0 / math.sqrt(d)

    # 3 requests:
    # req 0: pure prefill (q_len=37, seq_len=37)
    # req 1: chunked prefill with prefix cache (prefix=29, q_len=19 -> seq_len=48)
    # req 2: single-token decode in the same mixed batch (prefix=63, q_len=1 -> seq_len=64)
    q_lens = [37, 19, 1]
    seq_lens_list = [37, 48, 64]
    num_reqs = len(q_lens)
    total_q = sum(q_lens)
    max_blocks = 8
    num_blocks = num_reqs * max_blocks

    # Allocate vLLM-style KV cache
    cache_torch_dtype = torch.uint8 if kv_dtype == "fp8" else torch.bfloat16
    if layout == "4d_v1":
        kv_cache = torch.zeros((num_blocks, h_kv, block_size, 2 * d), dtype=cache_torch_dtype, device=device)
    else:
        kv_cache = torch.zeros((2, num_blocks, block_size, h_kv, d), dtype=cache_torch_dtype, device=device)

    class _FakeLayer:
        def __init__(self, ks: float, vs: float):
            self._k_scale = torch.tensor([ks], dtype=torch.float32, device=device)
            self._v_scale = torch.tensor([vs], dtype=torch.float32, device=device)

    layer = _FakeLayer(0.05 if kv_dtype == "fp8" else 1.0, 0.05 if kv_dtype == "fp8" else 1.0)
    impl = TritonOpsLabV1AttentionImpl(
        num_heads=h_q,
        head_size=d,
        scale=scale,
        num_kv_heads=h_kv,
        kv_cache_dtype=kv_dtype,
    )

    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(num_reqs, max_blocks)
    # Populate full history K/V tokens into paged cache via do_kv_cache_update
    all_k, all_v, all_slots = [], [], []
    for r, sl in enumerate(seq_lens_list):
        k_r = torch.randn((sl, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
        v_r = torch.randn((sl, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
        slots_r = torch.tensor(
            [int(block_table[r, pos // block_size].item()) * block_size + (pos % block_size) for pos in range(sl)],
            dtype=torch.int64,
            device=device,
        )
        all_k.append(k_r)
        all_v.append(v_r)
        all_slots.append(slots_r)
    impl.do_kv_cache_update(layer, torch.cat(all_k, dim=0), torch.cat(all_v, dim=0), kv_cache, torch.cat(all_slots, dim=0))

    # Build mixed batch forward
    q = torch.randn((total_q, h_q, d), dtype=torch.bfloat16, device=device) * 0.5
    cu_q = torch.tensor([0, 37, 56, 57], dtype=torch.int32, device=device)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    meta = TritonOpsLabV1Metadata(
        num_actual_tokens=total_q,
        num_reqs=num_reqs,
        max_query_len=max(q_lens),
        max_seq_len=max(seq_lens_list),
        query_start_loc=cu_q,
        seq_lens=seq_lens,
        block_table=block_table,
        causal=True,
    )
    impl.forward(layer, q, None, None, kv_cache, meta, out)

    k_view, v_view = _split_vllm_kv_cache(kv_cache, d, kv_dtype)
    ref = _reference_paged_attention(
        q,
        k_view,
        v_view,
        cu_q,
        seq_lens,
        block_table,
        scale=scale,
        causal=True,
        k_scale=float(layer._k_scale.item()) if kv_dtype == "fp8" else 1.0,
        v_scale=float(layer._v_scale.item()) if kv_dtype == "fp8" else 1.0,
    )
    cos = torch.nn.functional.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0).item()
    max_abs = (out.float() - ref.float()).abs().max().item()
    assert cos > 0.9995, f"mixed prefill cos={cos}, max_abs={max_abs}"
    assert max_abs < (0.03 if kv_dtype == "fp8" else 0.02), f"max_abs={max_abs}"

    # Pure decode path + CUDA Graph capture & replay
    q_dec = torch.randn((num_reqs, h_q, d), dtype=torch.bfloat16, device=device) * 0.5
    out_dec = torch.empty_like(q_dec)
    dec_meta = TritonOpsLabV1Metadata(
        num_actual_tokens=num_reqs,
        num_reqs=num_reqs,
        max_query_len=1,
        max_seq_len=max(seq_lens_list),
        query_start_loc=torch.arange(num_reqs + 1, dtype=torch.int32, device=device),
        seq_lens=seq_lens.clone(),
        block_table=block_table,
        causal=True,
    )
    # Warmup
    impl.forward(layer, q_dec, None, None, kv_cache, dec_meta, out_dec)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        impl.forward(layer, q_dec, None, None, kv_cache, dec_meta, out_dec)
    out_dec.zero_()
    g.replay()
    torch.cuda.synchronize()

    ref_dec = _reference_paged_attention(
        q_dec,
        k_view,
        v_view,
        dec_meta.query_start_loc,
        dec_meta.seq_lens,
        block_table,
        scale=scale,
        causal=True,
        k_scale=float(layer._k_scale.item()) if kv_dtype == "fp8" else 1.0,
        v_scale=float(layer._v_scale.item()) if kv_dtype == "fp8" else 1.0,
    )
    cos_dec = torch.nn.functional.cosine_similarity(out_dec.float().reshape(-1), ref_dec.float().reshape(-1), dim=0).item()
    assert cos_dec > 0.9995, f"cuda graph decode cos={cos_dec}"


@pytest.mark.gpu
def test_gpu_gqa_paged_prefill_sliding_window():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(7)
    device = torch.device("cuda")
    h_q, h_kv, d, bs, win = 16, 4, 64, 16, 20
    q = torch.randn((45, h_q, d), dtype=torch.bfloat16, device=device) * 0.5
    k_cache = torch.randn((8, bs, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
    v_cache = torch.randn((8, bs, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
    cu_q = torch.tensor([0, 45], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([45], dtype=torch.int32, device=device)
    bt = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    scale = 1.0 / math.sqrt(d)
    out = gqa_paged_prefill(q, k_cache, v_cache, cu_q, seq_lens, bt, scale=scale, causal=True, window_size=win)
    ref = _reference_paged_attention(q, k_cache, v_cache, cu_q, seq_lens, bt, scale=scale, causal=True, window_size=win)
    assert (out.float() - ref.float()).abs().max().item() < 0.02
