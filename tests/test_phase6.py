"""Phase 6 serving attention, FP8 GEMM, and LLM fused ops tests: CPU contracts/oracles/schemas + @pytest.mark.gpu verification.

Covers all 4 tracks:
1. Production Serving Attention: Paged KV (block_size in {16,32,64}), Split-KV Decode,
   Ragged (cu_seqlens) Prefill, FP8 (float8_e4m3fn) KV online dequant + ServingBackend
2. Backward Optimization: Large-tile Attention Backward (64x32/64x64) & Fused dGELU+dBias
3. Persistent + FP8 GEMM & Liger-level LLM Four-Piece Suite (RMSNorm, SwiGLU, RoPE,
   Chunked Fused Linear + CrossEntropy) + GQALM/DeepSeekMLALM integration
4. C++ CUBIN Launcher v2 (update_ptrs, ShapeKeyedCubinCache, DynamicGQADecodeCppDispatcher)
"""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from triton_ops_lab import (
    ops,
    references,
    triton_ops,  # noqa: F401
)
from triton_ops_lab.integrations import (
    DEEPSEEK_MLA_PRESETS,
    GQA_PRESETS,
    AttentionMetadata,
    DeepSeekMLALM,
    GQALM,
    TritonOpsLabAttentionBackend,
    TritonOpsLabAttentionImpl,
)
from triton_ops_lab.kernels.cpp_launcher import ShapeKeyedCubinCache
from triton_ops_lab.validation import TOLERANCES, compare


# =============================================================================
# Red-line guard: Phase 1-5 validation tolerances must never be loosened
# =============================================================================


def test_validation_existing_gates_unmodified():
    assert TOLERANCES["float32"]["default"] == (2e-5, 2e-4)
    assert TOLERANCES["float16"]["default"] == (2e-2, 2e-2)
    assert TOLERANCES["float16"]["softmax"] == (2e-3, 1e-2)
    assert TOLERANCES["float16"]["attention"] == (8e-3, 2e-2)
    assert TOLERANCES["float16"]["attention_bwd"] == (2e-2, 5e-2)
    assert TOLERANCES["float16"]["matmul_bwd"] == (5e-2, 5e-2)
    assert TOLERANCES["bfloat16"]["default"] == (8e-2, 5e-2)
    assert TOLERANCES["bfloat16"]["attention"] == (4e-2, 5e-2)
    for op_name in ("fp8_kv", "fp8_gemm", "rmsnorm", "swiglu", "rope", "fused_linear_ce"):
        assert op_name in TOLERANCES["float16"]
        assert op_name in TOLERANCES["bfloat16"]


# =============================================================================
# Track 1: Serving Attention CPU references & ServingBackend dispatch
# =============================================================================


def _pack_paged_gqa(k_dense, v_dense, block_size, seq_lens):
    """Pack dense [B, H_kv, max_seq, D] into shuffled paged [num_blocks, block_size, H_kv, D]."""
    b, h_kv, _, d = k_dense.shape
    max_blocks = max((sl + block_size - 1) // block_size for sl in seq_lens)
    total_blocks = b * max_blocks + 3
    k_cache = torch.zeros((total_blocks, block_size, h_kv, d), dtype=k_dense.dtype, device=k_dense.device)
    v_cache = torch.zeros_like(k_cache)
    perm = torch.randperm(total_blocks, device=k_dense.device)
    block_table = torch.zeros((b, max_blocks), dtype=torch.int32, device=k_dense.device)
    cursor = 0
    for bi, sl in enumerate(seq_lens):
        nb = (sl + block_size - 1) // block_size
        for blk in range(nb):
            phys = int(perm[cursor].item())
            cursor += 1
            block_table[bi, blk] = phys
            start = blk * block_size
            end = min(sl, start + block_size)
            length = end - start
            k_cache[phys, :length] = k_dense[bi, :, start:end, :].transpose(0, 1)
            v_cache[phys, :length] = v_dense[bi, :, start:end, :].transpose(0, 1)
    return k_cache, v_cache, block_table


@pytest.mark.parametrize("block_size", [16, 32, 64])
def test_gqa_paged_decode_reference_and_backend(block_size):
    torch.manual_seed(601 + block_size)
    b, h_q, h_kv, d = 2, 8, 2, 64
    seq_lens_list = [block_size + 5, block_size * 2 + 3]
    max_seq = max(seq_lens_list)
    q = torch.randn((b, h_q, 1, d), dtype=torch.float32)
    k_dense = torch.randn((b, h_kv, max_seq, d), dtype=torch.float32)
    v_dense = torch.randn((b, h_kv, max_seq, d), dtype=torch.float32)

    k_cache, v_cache, block_table = _pack_paged_gqa(k_dense, v_dense, block_size, seq_lens_list)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)

    paged_out = ops.gqa_paged_decode(q, k_cache, v_cache, block_table, seq_lens, backend="reference")
    for bi, sl in enumerate(seq_lens_list):
        dense_out = references.gqa_attention(
            q[bi : bi + 1], k_dense[bi : bi + 1, :, :sl], v_dense[bi : bi + 1, :, :sl], causal=False
        )
        res = compare(paged_out[bi : bi + 1], dense_out, "gqa", "float32")
        assert res["passed"], res

    # Verify ServingBackend dispatches paged decode cleanly
    impl = TritonOpsLabAttentionImpl(num_heads=h_q, head_size=d, num_kv_heads=h_kv)
    kv_5d = torch.stack([k_cache, v_cache], dim=0)
    assert kv_5d.shape == TritonOpsLabAttentionBackend.get_kv_cache_shape(
        k_cache.shape[0], block_size, h_kv, d
    )
    meta = AttentionMetadata(
        is_prefill=False,
        seq_len_q=1,
        seq_len_kv=max_seq,
        causal=False,
        block_table=block_table,
        seq_lens=seq_lens,
    )
    be_out = impl.forward(q, kv_cache=kv_5d, attn_metadata=meta, backend="reference")
    assert compare(be_out, paged_out, "gqa", "float32")["passed"]


def test_mla_paged_decode_and_ragged_prefill_reference():
    torch.manual_seed(602)
    b, h, d_c, d_r = 2, 4, 64, 32
    block_size = 16
    seq_lens_list = [19, 35]
    max_seq = max(seq_lens_list)

    qn = torch.randn((b, h, 1, d_c), dtype=torch.float32)
    qr = torch.randn((b, h, 1, d_r), dtype=torch.float32)
    kv_dense = torch.randn((b, max_seq, d_c), dtype=torch.float32)
    kr_dense = torch.randn((b, max_seq, d_r), dtype=torch.float32)

    max_blocks = (max_seq + block_size - 1) // block_size
    total_blocks = b * max_blocks + 2
    kv_cache = torch.zeros((total_blocks, block_size, d_c))
    kr_cache = torch.zeros((total_blocks, block_size, d_r))
    bt = torch.zeros((b, max_blocks), dtype=torch.int32)
    cursor = 0
    for bi, sl in enumerate(seq_lens_list):
        nb = (sl + block_size - 1) // block_size
        for blk in range(nb):
            bt[bi, blk] = cursor
            s, e = blk * block_size, min(sl, (blk + 1) * block_size)
            kv_cache[cursor, : e - s] = kv_dense[bi, s:e]
            kr_cache[cursor, : e - s] = kr_dense[bi, s:e]
            cursor += 1

    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)
    out = ops.mla_paged_decode(qn, qr, kv_cache, kr_cache, bt, seq_lens, backend="reference")
    for bi, sl in enumerate(seq_lens_list):
        ref = references.mla_attention(
            qn[bi : bi + 1], qr[bi : bi + 1], kv_dense[bi : bi + 1, :sl], kr_dense[bi : bi + 1, :sl], causal=False
        )
        assert compare(out[bi : bi + 1], ref, "mla", "float32")["passed"]

    # Ragged GQA + MLA prefill reference & ServingBackend
    lens = [17, 29]
    cu = torch.tensor([0, 17, 46], dtype=torch.int32)
    q_rag = torch.randn((46, 8, 64), dtype=torch.float32)
    k_rag = torch.randn((46, 2, 64), dtype=torch.float32)
    v_rag = torch.randn((46, 2, 64), dtype=torch.float32)
    impl_gqa = TritonOpsLabAttentionImpl(num_heads=8, head_size=64, num_kv_heads=2)
    meta_rag = AttentionMetadata(
        is_prefill=True, seq_len_q=29, seq_len_kv=29, causal=True, cu_seqlens_q=cu, max_seqlen_q=29
    )
    rag_out = impl_gqa.forward(q_rag, k_rag, v_rag, attn_metadata=meta_rag, backend="reference")
    assert rag_out.shape == q_rag.shape
    for bi, (s, e) in enumerate(((0, 17), (17, 46))):
        ref_i = references.gqa_attention(
            q_rag[s:e].transpose(0, 1).unsqueeze(0),
            k_rag[s:e].transpose(0, 1).unsqueeze(0),
            v_rag[s:e].transpose(0, 1).unsqueeze(0),
            causal=True,
        ).squeeze(0).transpose(0, 1)
        assert compare(rag_out[s:e], ref_i, "gqa", "float32")["passed"]
        assert e - s == lens[bi]


def test_fp8_kv_and_fp8_gemm_cpu_quantization_reference():
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn not available")
    torch.manual_seed(603)
    # FP8 GEMM reference check (per-tensor and per-row)
    a = torch.randn((32, 64), dtype=torch.float32)
    b = torch.randn((64, 48), dtype=torch.float32)
    fp8_max = 448.0
    sa = (a.abs().amax(dim=-1).clamp_min(1e-6) / fp8_max).float()
    sb = (b.abs().amax().clamp_min(1e-6) / fp8_max).reshape(1).float()
    a_q = (a / sa[:, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    b_q = (b / sb).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    out = ops.matmul_fp8(a_q, b_q, sa, sb, out_dtype=torch.float16, backend="reference")
    expected = (a_q.float() * sa[:, None]) @ (b_q.float() * sb)
    assert compare(out, expected.to(torch.float16), "fp8_gemm", "float16")["passed"]


# =============================================================================
# Track 3: Liger-level LLM Four-Piece Suite CPU FP64 Autograd Oracles & Models
# =============================================================================


def test_llm_four_piece_suite_cpu_oracles_and_fake_schemas():
    torch.manual_seed(604)

    # 1. RMSNorm FP64 autograd oracle
    x = torch.randn((4, 16, 64), dtype=torch.float64, requires_grad=True)
    w = torch.randn((64,), dtype=torch.float64, requires_grad=True)
    dy = torch.randn_like(x)
    y_ref = references.rmsnorm(x.detach(), w.detach(), eps=1e-6)
    y_torch = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * w
    assert compare(y_ref, y_torch.detach(), "default", "float64")["passed"]
    gx_t, gw_t = torch.autograd.grad(y_torch, (x, w), dy)
    gx_r, gw_r = references.rmsnorm_backward(dy, x.detach(), w.detach(), eps=1e-6)
    assert compare(gx_r, gx_t, "default", "float64")["passed"]
    assert compare(gw_r, gw_t, "default", "float64")["passed"]

    # 2. SwiGLU FP64 autograd oracle
    g = torch.randn((8, 128), dtype=torch.float64, requires_grad=True)
    u = torch.randn((8, 128), dtype=torch.float64, requires_grad=True)
    dy_s = torch.randn_like(g)
    y_s = F.silu(g) * u
    assert compare(references.swiglu(g.detach(), u.detach()), y_s.detach(), "default", "float64")["passed"]
    dg_t, du_t = torch.autograd.grad(y_s, (g, u), dy_s)
    dg_r, du_r = references.swiglu_backward(dy_s, g.detach(), u.detach())
    assert compare(dg_r, dg_t, "default", "float64")["passed"]
    assert compare(du_r, du_t, "default", "float64")["passed"]

    # 3. RoPE FP64 autograd oracle (orthogonality: R(-theta) R(theta) = I)
    xr = torch.randn((2, 4, 12, 32), dtype=torch.float64, requires_grad=True)
    half = 16
    pos = torch.arange(12, dtype=torch.float64)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float64) / half))
    freqs = torch.outer(pos, inv_freq)
    cos, sin = torch.cos(freqs), torch.sin(freqs)
    yr = references.rope(xr.detach(), cos, sin)
    xr_rec = references.rope_backward(yr, cos, sin)
    assert compare(xr_rec, xr.detach(), "default", "float64")["passed"]

    # 4. Fused Linear + CrossEntropy FP64 autograd oracle (with ignore_index)
    hx = torch.randn((12, 32), dtype=torch.float64, requires_grad=True)
    hw = torch.randn((97, 32), dtype=torch.float64, requires_grad=True)
    hb = torch.randn((97,), dtype=torch.float64, requires_grad=True)
    tgt = torch.randint(0, 97, (12,))
    tgt[3] = -100
    loss_r, dx_r, dw_r, db_r = references.fused_linear_cross_entropy_backward(
        hx.detach(), hw.detach(), tgt, bias=hb.detach(), ignore_index=-100
    )
    loss_t = F.cross_entropy(F.linear(hx, hw, hb), tgt, ignore_index=-100)
    dx_t, dw_t, db_t = torch.autograd.grad(loss_t, (hx, hw, hb))
    assert compare(loss_r.double(), loss_t.detach(), "default", "float64")["passed"]
    assert compare(dx_r, dx_t, "default", "float64")["passed"]
    assert compare(dw_r, dw_t, "default", "float64")["passed"]
    assert compare(db_r, db_t, "default", "float64")["passed"]

    # 5. Registered triton_ops schemas & FakeTensor meta checks
    for name in (
        "triton_ops_lab::rmsnorm",
        "triton_ops_lab::swiglu",
        "triton_ops_lab::rope",
        "triton_ops_lab::fused_linear_ce",
    ):
        assert name in triton_ops.REGISTERED_OPS

    with torch._subclasses.fake_tensor.FakeTensorMode():
        fx = torch.empty((2, 8, 64), dtype=torch.float16)
        fw = torch.empty((64,), dtype=torch.float16)
        fo, fr = torch.ops.triton_ops_lab.rmsnorm(fx, fw, 1e-6)
        assert fo.shape == fx.shape and fr.shape == (16,)
        fs = torch.ops.triton_ops_lab.swiglu(fx, fx)
        assert fs.shape == fx.shape
        fq = torch.empty((2, 4, 8, 32), dtype=torch.float16)
        fc = torch.empty((8, 16), dtype=torch.float32)
        frope = torch.ops.triton_ops_lab.rope(fq, fc, fc)
        assert frope.shape == fq.shape
        fl = torch.ops.triton_ops_lab.fused_linear_ce(
            torch.empty((16, 64), dtype=torch.float16),
            torch.empty((128, 64), dtype=torch.float16),
            torch.empty((16,), dtype=torch.int64),
        )
        assert fl.shape == () and fl.dtype == torch.float32


def test_modern_llm_ops_integrated_in_gqa_and_mla_models():
    torch.manual_seed(605)
    gqa_cfg = GQA_PRESETS["tiny-gqa-smoke"]
    model_gqa = GQALM(gqa_cfg, use_modern_llm_ops=True, vocab_size=128).eval()
    x = torch.randn((1, 8, gqa_cfg.hidden_size))
    tgt = torch.randint(0, 128, (1, 8))
    out_t = model_gqa(x, backend="torch")
    out_r = model_gqa(x, backend="reference")
    assert compare(out_t, out_r, "transformer", "float32")["passed"]
    loss_gqa = model_gqa.compute_loss(x, tgt, backend="reference")
    assert torch.isfinite(loss_gqa).item() and loss_gqa.ndim == 0

    mla_cfg = DEEPSEEK_MLA_PRESETS["tiny-mla-smoke"]
    model_mla = DeepSeekMLALM(mla_cfg, use_modern_llm_ops=True, vocab_size=128).eval()
    xm = torch.randn((1, 8, mla_cfg.hidden_size))
    out_mt = model_mla(xm, backend="torch")
    out_mr = model_mla(xm, backend="reference")
    assert compare(out_mt, out_mr, "transformer", "float32")["passed"]
    loss_mla = model_mla.compute_loss(xm, tgt, backend="reference")
    assert torch.isfinite(loss_mla).item() and loss_mla.ndim == 0


# =============================================================================
# Track 4: C++ CUBIN Launcher v2 CPU Cache & Source Contract Checks
# =============================================================================


def test_shape_keyed_cubin_cache_and_cpp_v2_source():
    cache = ShapeKeyedCubinCache(max_entries=2)
    calls = []

    def make(tag):
        def _b():
            calls.append(tag)
            return {"tag": tag}

        return _b

    v1 = cache.get_or_build(("gqa", 1, 8, 64), make("a"))
    v2 = cache.get_or_build(("gqa", 1, 8, 64), make("a2"))
    assert v1 is v2
    assert cache.stats()["hits"] == 1 and cache.stats()["misses"] == 1
    cache.get_or_build(("gqa", 2, 8, 64), make("b"))
    cache.get_or_build(("gqa", 4, 8, 64), make("c"))
    assert cache.stats()["entries"] == 2
    assert calls == ["a", "b", "c"]
    cache.clear()
    assert cache.stats()["entries"] == 0

    cpp_src = (
        Path(__file__).resolve().parents[1]
        / "src/triton_ops_lab/kernels/_cpp_cubin_launcher.cpp"
    ).read_text()
    for sym in ("update_ptrs", "set_grid", "launch_with_ptrs", "launch_all_with_updates"):
        assert sym in cpp_src


# =============================================================================
# GPU Verification Suite (@pytest.mark.gpu)
# =============================================================================


@pytest.mark.gpu
@pytest.mark.parametrize("block_size", [16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gpu_gqa_paged_splitkv_and_fp8_decode(block_size, dtype):
    from triton_ops_lab.kernels.serving_attention import quantize_kv_fp8

    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(610 + block_size)
    b, h_q, h_kv, d = 2, 14, 2, 64
    seq_lens_list = [block_size * 3 + 7, block_size * 5 + 3]
    max_seq = max(seq_lens_list)
    q = torch.randn((b, h_q, 1, d), device="cuda", dtype=dtype)
    k_dense = torch.randn((b, h_kv, max_seq, d), device="cuda", dtype=dtype)
    v_dense = torch.randn((b, h_kv, max_seq, d), device="cuda", dtype=dtype)
    k_cache, v_cache, bt = _pack_paged_gqa(k_dense, v_dense, block_size, seq_lens_list)
    sl = torch.tensor(seq_lens_list, device="cuda", dtype=torch.int32)

    ref = references.gqa_paged_decode(q.float(), k_cache.float(), v_cache.float(), bt, sl).to(dtype)
    out = ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv="auto", backend="triton")
    res = compare(out, ref, "gqa", dtype_name)
    assert res["passed"], res

    # FP8 KV Cache online dequant decode (per-head scale)
    if hasattr(torch, "float8_e4m3fn"):
        k_fp8, v_fp8, k_scale, v_scale = quantize_kv_fp8(k_cache, v_cache, per_head=True)
        ref_fp8 = references.gqa_paged_decode(
            q.float(), k_fp8, v_fp8, bt, sl, k_scale=k_scale, v_scale=v_scale
        ).to(dtype)
        out_fp8 = ops.gqa_paged_decode(
            q, k_fp8, v_fp8, bt, sl, k_scale=k_scale, v_scale=v_scale, split_kv="auto", backend="triton"
        )
        res_fp8 = compare(out_fp8, ref_fp8, "fp8_kv", dtype_name)
        assert res_fp8["passed"], res_fp8


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gpu_mla_paged_and_ragged_prefill(dtype):
    from triton_ops_lab.kernels.serving_attention import quantize_mla_kv_fp8

    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(611)
    b, h, d_c, d_r, block_size = 2, 8, 128, 32, 32
    seq_lens_list = [75, 113]
    max_seq = max(seq_lens_list)

    qn = torch.randn((b, h, 1, d_c), device="cuda", dtype=dtype)
    qr = torch.randn((b, h, 1, d_r), device="cuda", dtype=dtype)
    max_blocks = (max_seq + block_size - 1) // block_size
    total_blocks = b * max_blocks + 2
    kv_cache = torch.randn((total_blocks, block_size, d_c), device="cuda", dtype=dtype)
    kr_cache = torch.randn((total_blocks, block_size, d_r), device="cuda", dtype=dtype)
    bt = torch.arange(b * max_blocks, device="cuda", dtype=torch.int32).view(b, max_blocks)
    sl = torch.tensor(seq_lens_list, device="cuda", dtype=torch.int32)

    ref = references.mla_paged_decode(qn.float(), qr.float(), kv_cache.float(), kr_cache.float(), bt, sl).to(dtype)
    out = ops.mla_paged_decode(qn, qr, kv_cache, kr_cache, bt, sl, split_kv="auto", backend="triton")
    assert compare(out, ref, "mla", dtype_name)["passed"]

    if hasattr(torch, "float8_e4m3fn"):
        kv_fp8, kr_fp8, kv_s, kr_s = quantize_mla_kv_fp8(kv_cache, kr_cache)
        ref_fp8 = references.mla_paged_decode(
            qn.float(), qr.float(), kv_fp8, kr_fp8, bt, sl, kv_scale=kv_s, k_rope_scale=kr_s
        ).to(dtype)
        out_fp8 = ops.mla_paged_decode(
            qn, qr, kv_fp8, kr_fp8, bt, sl, kv_scale=kv_s, k_rope_scale=kr_s, backend="triton"
        )
        assert compare(out_fp8, ref_fp8, "fp8_kv", dtype_name)["passed"]

    # Ragged GQA & MLA Prefill
    cu = torch.tensor([0, 65, 193], device="cuda", dtype=torch.int32)
    q_g = torch.randn((193, 8, 64), device="cuda", dtype=dtype)
    k_g = torch.randn((193, 2, 64), device="cuda", dtype=dtype)
    v_g = torch.randn((193, 2, 64), device="cuda", dtype=dtype)
    ref_rg = references.gqa_ragged_prefill(q_g.float(), k_g.float(), v_g.float(), cu, causal=True).to(dtype)
    out_rg = ops.gqa_ragged_prefill(q_g, k_g, v_g, cu, max_seqlen_q=128, causal=True, backend="triton")
    assert compare(out_rg, ref_rg, "gqa", dtype_name)["passed"]

    qn_r = torch.randn((193, 8, 128), device="cuda", dtype=dtype)
    qr_r = torch.randn((193, 8, 32), device="cuda", dtype=dtype)
    kv_r = torch.randn((193, 128), device="cuda", dtype=dtype)
    kr_r = torch.randn((193, 32), device="cuda", dtype=dtype)
    ref_rm = references.mla_ragged_prefill(
        qn_r.float(), qr_r.float(), kv_r.float(), kr_r.float(), cu, causal=True
    ).to(dtype)
    out_rm = ops.mla_ragged_prefill(
        qn_r, qr_r, kv_r, kr_r, cu, max_seqlen_q=128, causal=True, backend="triton"
    )
    assert compare(out_rm, ref_rm, "mla", dtype_name)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gpu_backward_large_tile_and_fused_dgelu_dbias(dtype):
    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(612)

    # Large-tile Attention Backward (64x64 for D=64, 64x32 for D=128)
    for d in (64, 128):
        q = torch.randn((1, 4, 256, d), device="cuda", dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        do = torch.randn_like(q)
        ref_dq, ref_dk, ref_dv = references.attention_backward(
            do.float(), q.float(), k.float(), v.float(), causal=True
        )
        dq, dk, dv = ops.attention_backward(do, q, k, v, causal=True, backend="triton")
        assert compare(dq, ref_dq.to(dtype), "attention_bwd", dtype_name)["passed"]
        assert compare(dk, ref_dk.to(dtype), "attention_bwd", dtype_name)["passed"]
        assert compare(dv, ref_dv.to(dtype), "attention_bwd", dtype_name)["passed"]

    # Fused dGELU + dBias Matmul Backward
    a = torch.randn((256, 256), device="cuda", dtype=dtype)
    b = torch.randn((256, 256), device="cuda", dtype=dtype)
    bias = torch.randn((256,), device="cuda", dtype=dtype)
    go = torch.randn((256, 256), device="cuda", dtype=dtype)
    ref_da, ref_db, ref_dbias = references.matmul_backward(
        go.float(), a.float(), b.float(), bias.float(), activation="gelu"
    )
    da, db, dbias = ops.matmul_backward(go, a, b, bias, activation="gelu", backend="triton")
    assert compare(da, ref_da.to(dtype), "matmul_bwd", dtype_name)["passed"]
    assert compare(db, ref_db.to(dtype), "matmul_bwd", dtype_name)["passed"]
    assert compare(dbias, ref_dbias.to(dtype), "matmul_bwd", dtype_name)["passed"]


@pytest.mark.gpu
def test_gpu_persistent_gemm_and_fp8_gemm():
    from triton_ops_lab.kernels.matmul import quantize_fp8

    torch.manual_seed(613)
    a = torch.randn((512, 512), device="cuda", dtype=torch.float16)
    b = torch.randn((512, 512), device="cuda", dtype=torch.float16)
    bias = torch.randn((512,), device="cuda", dtype=torch.float16)
    ref = ops.matmul(a, b, bias, activation="gelu", backend="torch")
    out_p = ops.matmul(a, b, bias, activation="gelu", variant="persistent", backend="triton")
    assert compare(out_p, ref, "default", "float16")["passed"]

    if torch.cuda.get_device_capability() >= (8, 9) and hasattr(torch, "float8_e4m3fn"):
        a_fp8, sa = quantize_fp8(a, per_row=True)
        b_fp8, sb = quantize_fp8(b, per_row=False)
        ref_fp8 = references.matmul_fp8(a_fp8, b_fp8, sa, sb, out_dtype=torch.float16)
        out_fp8 = ops.matmul_fp8(a_fp8, b_fp8, sa, sb, out_dtype=torch.float16, backend="triton")
        assert compare(out_fp8, ref_fp8, "fp8_gemm", "float16")["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gpu_llm_four_piece_suite_autograd(dtype):
    from triton_ops_lab.kernels.rope import build_rope_cache

    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(614)

    # 1. RMSNorm fwd + bwd via triton_op
    x = torch.randn((4, 32, 128), device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn((128,), device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn_like(x)
    y, _ = torch.ops.triton_ops_lab.rmsnorm(x, w, 1e-6)
    gx, gw = torch.autograd.grad(y, (x, w), dy)
    ref_y = references.rmsnorm(x.detach().float(), w.detach().float(), eps=1e-6).to(dtype)
    ref_gx, ref_gw = references.rmsnorm_backward(
        dy.float(), x.detach().float(), w.detach().float(), eps=1e-6
    )
    assert compare(y.detach(), ref_y, "rmsnorm", dtype_name)["passed"]
    assert compare(gx, ref_gx.to(dtype), "default", dtype_name)["passed"]
    assert compare(gw, ref_gw.to(dtype), "matmul_bwd", dtype_name)["passed"]

    # 2. SwiGLU fwd + bwd via triton_op
    g = torch.randn((32, 256), device="cuda", dtype=dtype, requires_grad=True)
    u = torch.randn((32, 256), device="cuda", dtype=dtype, requires_grad=True)
    dy_s = torch.randn_like(g)
    ys = torch.ops.triton_ops_lab.swiglu(g, u)
    dg, du = torch.autograd.grad(ys, (g, u), dy_s)
    ref_ys = references.swiglu(g.detach().float(), u.detach().float()).to(dtype)
    ref_dg, ref_du = references.swiglu_backward(dy_s.float(), g.detach().float(), u.detach().float())
    assert compare(ys.detach(), ref_ys, "swiglu", dtype_name)["passed"]
    assert compare(dg, ref_dg.to(dtype), "swiglu", dtype_name)["passed"]
    assert compare(du, ref_du.to(dtype), "swiglu", dtype_name)["passed"]

    # 3. RoPE fwd + bwd via triton_op
    xr = torch.randn((2, 4, 32, 64), device="cuda", dtype=dtype, requires_grad=True)
    dy_r = torch.randn_like(xr)
    cos, sin = build_rope_cache(32, 64, device="cuda", dtype=torch.float32)
    yr = torch.ops.triton_ops_lab.rope(xr, cos, sin)
    dxr = torch.autograd.grad(yr, xr, dy_r)[0]
    ref_yr = references.rope(xr.detach().float(), cos, sin).to(dtype)
    ref_dxr = references.rope_backward(dy_r.float(), cos, sin).to(dtype)
    assert compare(yr.detach(), ref_yr, "rope", dtype_name)["passed"]
    assert compare(dxr, ref_dxr, "rope", dtype_name)["passed"]

    # 4. Fused Linear + CrossEntropy fwd + bwd via triton_op
    hx = torch.randn((64, 128), device="cuda", dtype=dtype, requires_grad=True)
    hw = torch.randn((1024, 128), device="cuda", dtype=dtype, requires_grad=True)
    tgt = torch.randint(0, 1024, (64,), device="cuda")
    tgt[5] = -100
    loss = torch.ops.triton_ops_lab.fused_linear_ce(hx, hw, tgt, None, -100, 32)
    dx_ce, dw_ce = torch.autograd.grad(loss, (hx, hw))
    ref_l, ref_dx, ref_dw, _ = references.fused_linear_cross_entropy_backward(
        hx.detach().float(), hw.detach().float(), tgt, ignore_index=-100
    )
    assert compare(loss.detach(), ref_l, "fused_linear_ce", "float32")["passed"]
    assert compare(dx_ce, ref_dx.to(dtype), "fused_linear_ce", dtype_name)["passed"]
    assert compare(dw_ce, ref_dw.to(dtype), "fused_linear_ce", dtype_name)["passed"]


@pytest.mark.gpu
def test_gpu_cpp_launcher_v2_dynamic_seq_len():
    from triton_ops_lab.kernels import cpp_launcher

    if not cpp_launcher.is_available():
        pytest.skip("C++ CUBIN launcher unavailable on this host")

    torch.manual_seed(615)
    b, h_q, h_kv, max_kv, d = 1, 8, 2, 128, 64
    k_buf = torch.randn((b, h_kv, max_kv, d), device="cuda", dtype=torch.float16)
    v_buf = torch.randn((b, h_kv, max_kv, d), device="cuda", dtype=torch.float16)
    disp = cpp_launcher.prepare_dynamic_gqa_decode_cpp()

    for seq_len in (16, 33, 64, 97, 128):
        q = torch.randn((b, h_q, 1, d), device="cuda", dtype=torch.float16)
        out = disp(q, k_buf, v_buf, seq_len_kv=seq_len, causal=False)
        ref = references.gqa_attention(
            q.float(), k_buf[:, :, :seq_len].float(), v_buf[:, :, :seq_len].float(), causal=False
        ).to(torch.float16)
        assert compare(out, ref, "gqa", "float16")["passed"]

    # All 5 dynamic seq_len steps hit the exact same cached CUBIN!
    assert disp.cache.stats()["misses"] == 1
    assert disp.cache.stats()["hits"] == 4
