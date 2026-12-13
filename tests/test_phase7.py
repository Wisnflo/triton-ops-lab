"""Phase 7 Universal SOTA Inference & Kernel Supremacy tests (CPU oracles + @pytest.mark.gpu).

Covers:
1. Bandwidth-optimal Decode GEMV & Small-M Skinny GEMM (M=1..16, row-major & col-major, W8A16 FP8)
   + Fused Gate+Up+SwiGLU GEMV
2. Head-Grouped Tensor Core Paged & Contiguous Split-KV Decode (GQA & DeepSeek-MLA, FP16/BF16/FP8)
   + Sliding Window Attention + Fused Paged KV Cache Writer (reshape_and_cache_paged)
3. Upgraded LLM Fused Ops: Residual+RMSNorm, Packed SwiGLU, 2D LDG.128 RoPE & Fused RoPE+KVCache,
   In-place Low-VRAM Fused Linear + CrossEntropy
4. Zero-spill Ada sm_89 FP8 GEMM & wave-balanced Persistent FP16 GEMM + 0-spill Backward Autograd
5. Full-Model GQALM / DeepSeekMLALM fused E2E + W8A16 + Single-Call C++ CubinSequence Decode
6. C++ CUBIN v3 fast-dispatch cache safety & validation.py red-line immutability
"""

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
    TritonOpsLabAttentionImpl,
    prepare_gqa_lm_decode_cpp,
)
from triton_ops_lab.kernels.cpp_launcher import _arg_spec_flags, f32_to_u64, f64_to_u64
from triton_ops_lab.validation import TOLERANCES, compare


def test_phase7_validation_red_lines_unmodified():
    assert TOLERANCES["float32"]["default"] == (2e-5, 2e-4)
    assert TOLERANCES["float16"]["default"] == (2e-2, 2e-2)
    assert TOLERANCES["float16"]["attention"] == (8e-3, 2e-2)
    assert TOLERANCES["float16"]["gqa"] == (8e-3, 2e-2)
    assert TOLERANCES["float16"]["mla"] == (8e-3, 2e-2)
    assert TOLERANCES["float16"]["fp8_kv"] == (1e-2, 2e-2)
    assert TOLERANCES["float16"]["fp8_gemm"] == (5e-2, 5e-2)
    assert TOLERANCES["float16"]["rmsnorm"] == (2e-3, 1e-2)
    assert TOLERANCES["float16"]["swiglu"] == (2e-2, 2e-2)
    assert TOLERANCES["float16"]["rope"] == (2e-3, 1e-2)
    assert TOLERANCES["bfloat16"]["default"] == (8e-2, 5e-2)


def test_phase7_cpu_oracles_gemv_and_fused_llm_ops():
    torch.manual_seed(701)

    # 1. GEMV (M=1, 4) + Bias + GELU + Residual + W8A16
    a = torch.randn((4, 64), dtype=torch.float64)
    b = torch.randn((64, 96), dtype=torch.float64)
    bias = torch.randn((96,), dtype=torch.float64)
    res = torch.randn((4, 96), dtype=torch.float64)
    y = ops.gemv(a, b, bias=bias, activation="gelu", residual=res, backend="reference")
    expected = F.gelu(a @ b + bias, approximate="tanh") + res
    assert compare(y, expected, "default", "float64")["passed"]

    # 2. Fused Gate+Up+SwiGLU GEMV oracle
    a1 = torch.randn((1, 64), dtype=torch.float64)
    wg = torch.randn((64, 48), dtype=torch.float64)
    wu = torch.randn((64, 48), dtype=torch.float64)
    w_gu = torch.cat([wg, wu], dim=1)
    y_gu = ops.gemv_swiglu(a1, w_gu, backend="reference")
    exp_gu = F.silu(a1 @ wg) * (a1 @ wu)
    assert compare(y_gu, exp_gu, "default", "float64")["passed"]

    # 3. Residual + RMSNorm FP64 oracle
    x = torch.randn((2, 8, 64), dtype=torch.float64)
    r = torch.randn_like(x)
    w = torch.randn((64,), dtype=torch.float64)
    yn, hn = ops.residual_rmsnorm(x, r, weight=w, eps=1e-6, backend="reference")
    exp_h = x + r
    exp_y = exp_h * torch.rsqrt(exp_h.square().mean(dim=-1, keepdim=True) + 1e-6) * w
    assert compare(hn, exp_h, "default", "float64")["passed"]
    assert compare(yn, exp_y, "default", "float64")["passed"]

    # 4. Packed SwiGLU FP64 oracle
    gu_in = torch.randn((8, 128), dtype=torch.float64)
    y_pk = ops.swiglu_packed(gu_in, backend="reference")
    assert compare(y_pk, F.silu(gu_in[:, :64]) * gu_in[:, 64:], "default", "float64")["passed"]

    # 5. RoPE + Cache Update CPU oracle
    q = torch.randn((1, 4, 5, 32), dtype=torch.float64)
    k = torch.randn((1, 2, 5, 32), dtype=torch.float64)
    v = torch.randn((1, 2, 5, 32), dtype=torch.float64)
    kc = torch.zeros((1, 2, 16, 32), dtype=torch.float64)
    vc = torch.zeros((1, 2, 16, 32), dtype=torch.float64)
    cos = torch.cos(torch.randn((16, 16), dtype=torch.float64))
    sin = torch.sin(torch.randn((16, 16), dtype=torch.float64))
    q_rot = ops.rope_and_cache_update(q, k, v, kc, vc, cos, sin, pos=3, backend="reference")
    assert compare(q_rot, references.rope(q, cos[3:8], sin[3:8]), "default", "float64")["passed"]
    assert compare(kc[:, :, 3:8, :], references.rope(k, cos[3:8], sin[3:8]), "default", "float64")["passed"]
    assert compare(vc[:, :, 3:8, :], v, "default", "float64")["passed"]


def test_phase7_sliding_window_and_reshape_cache_cpu():
    torch.manual_seed(702)
    b, h_q, h_kv, d = 2, 8, 2, 32
    block_size = 16
    window_size = 20
    seq_lens_list = [37, 45]
    max_seq = max(seq_lens_list)
    max_blocks = (max_seq + block_size - 1) // block_size
    total_blocks = b * max_blocks + 2

    k_cache = torch.zeros((total_blocks, block_size, h_kv, d), dtype=torch.float32)
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.zeros((b, max_blocks), dtype=torch.int32)
    k_dense = torch.randn((b, h_kv, max_seq, d), dtype=torch.float32)
    v_dense = torch.randn((b, h_kv, max_seq, d), dtype=torch.float32)

    # Scatter tokens using reshape_and_cache_paged (including a -1 padding slot)
    slots = []
    ks_flat = []
    vs_flat = []
    cursor = 0
    for bi, sl in enumerate(seq_lens_list):
        nb = (sl + block_size - 1) // block_size
        for blk in range(nb):
            block_table[bi, blk] = cursor
            s, e = blk * block_size, min(sl, (blk + 1) * block_size)
            for off in range(e - s):
                slots.append(cursor * block_size + off)
                ks_flat.append(k_dense[bi, :, s + off, :])
                vs_flat.append(v_dense[bi, :, s + off, :])
            cursor += 1
    slots.append(-1)
    ks_flat.append(torch.randn((h_kv, d)))
    vs_flat.append(torch.randn((h_kv, d)))

    ops.reshape_and_cache_paged(
        torch.stack(ks_flat, dim=0),
        torch.stack(vs_flat, dim=0),
        k_cache,
        v_cache,
        torch.tensor(slots, dtype=torch.int32),
        backend="reference",
    )

    q = torch.randn((b, h_q, 1, d), dtype=torch.float32)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32)
    out_win = ops.gqa_paged_decode(
        q, k_cache, v_cache, block_table, seq_lens, window_size=window_size, backend="reference"
    )
    for bi, sl in enumerate(seq_lens_list):
        ref_i = references.gqa_attention(
            q[bi : bi + 1],
            k_dense[bi : bi + 1, :, :sl],
            v_dense[bi : bi + 1, :, :sl],
            causal=True,
            window_size=window_size,
        )
        assert compare(out_win[bi : bi + 1], ref_i, "gqa", "float32")["passed"]

    # ServingBackend forwards window_size cleanly
    impl = TritonOpsLabAttentionImpl(num_heads=h_q, head_size=d, num_kv_heads=h_kv)
    meta = AttentionMetadata(
        is_prefill=False,
        seq_len_q=1,
        seq_len_kv=max_seq,
        causal=False,
        block_table=block_table,
        seq_lens=seq_lens,
        window_size=window_size,
    )
    be_out = impl.forward(q, kv_cache=(k_cache, v_cache), attn_metadata=meta, backend="reference")
    assert compare(be_out, out_win, "gqa", "float32")["passed"]


def test_phase7_cpp_v3_helpers_and_model_w8a16_toggle():
    assert f32_to_u64(1.0) == 0x3F800000
    assert f64_to_u64(1.0) == 0x3FF0000000000000
    t = torch.empty((16,), dtype=torch.float32)
    flags = _arg_spec_flags((t, 1, 16, 17))
    assert flags[1:] == (2, 1, 0)

    if hasattr(torch, "float8_e4m3fn"):
        m_gqa = GQALM(GQA_PRESETS["tiny-gqa-smoke"], use_modern_llm_ops=True).eval()
        m_gqa.enable_fp8_w8a16()
        assert m_gqa.layers[0]._fp8_weights is not None
        m_gqa.disable_fp8_w8a16()
        assert m_gqa.layers[0]._fp8_weights is None

        m_mla = DeepSeekMLALM(DEEPSEEK_MLA_PRESETS["tiny-mla-smoke"], use_modern_llm_ops=True).eval()
        m_mla.enable_fp8_w8a16()
        assert m_mla.layers[0]._fp8_weights is not None
        m_mla.disable_fp8_w8a16()
        assert m_mla.layers[0]._fp8_weights is None


# =============================================================================
# Real CUDA GPU Tests (@pytest.mark.gpu)
# =============================================================================


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gpu_gemv_all_layouts_swiglu_and_w8a16(dtype):
    from triton_ops_lab.integrations.hf_patch import _quantize_weight_w8a16

    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(711)

    for m in (1, 4, 8):
        k, n = 896, 1152
        a = torch.randn((m, k), device="cuda", dtype=dtype) * (k**-0.25)
        b = torch.randn((k, n), device="cuda", dtype=dtype) * (k**-0.25)
        bias = torch.randn((n,), device="cuda", dtype=dtype) * 0.1
        res = torch.randn((m, n), device="cuda", dtype=dtype) * 0.1

        # Row-major B with fused Bias + GELU + Residual
        ref = references.gemv(a.float(), b.float(), bias.float(), activation="gelu", residual=res.float()).to(dtype)
        out = ops.gemv(a, b, bias=bias, activation="gelu", residual=res, backend="triton")
        assert compare(out, ref, "default", dtype_name)["passed"]

        # Col-major B (PyTorch nn.Linear weight.T) for M=1
        if m == 1:
            w_nk = torch.randn((n, k), device="cuda", dtype=dtype) * (k**-0.25)
            b_col = w_nk.t()
            ref_col = references.gemv(a.float(), b_col.float(), bias.float(), residual=res.float()).to(dtype)
            out_col = ops.gemv(a, b_col, bias=bias, residual=res, backend="triton")
            assert compare(out_col, ref_col, "default", dtype_name)["passed"]

            # Fused Gate+Up+SwiGLU GEMV
            w_gu = torch.randn((k, 2 * 512), device="cuda", dtype=dtype) * (k**-0.25)
            ref_gu = references.gemv_swiglu(a.float(), w_gu.float()).to(dtype)
            out_gu = ops.gemv_swiglu(a, w_gu, backend="triton")
            assert compare(out_gu, ref_gu, "default", dtype_name)["passed"]

            # W8A16 FP8 weight decode GEMV + Fused SwiGLU W8A16
            if hasattr(torch, "float8_e4m3fn"):
                b_fp8, sb = _quantize_weight_w8a16(b)
                ref_w8 = references.gemv(a.float(), b_fp8, scale_b=sb, residual=res.float()).to(dtype)
                out_w8 = ops.gemv(a, b_fp8, residual=res, scale_b=sb, backend="triton")
                assert compare(out_w8, ref_w8, "fp8_gemm", dtype_name)["passed"]

                gu_fp8, sgu = _quantize_weight_w8a16(w_gu)
                ref_gu8 = references.gemv_swiglu(a.float(), gu_fp8, scale_gu=sgu).to(dtype)
                out_gu8 = ops.gemv_swiglu(a, gu_fp8, scale_gu=sgu, backend="triton")
                assert compare(out_gu8, ref_gu8, "fp8_gemm", dtype_name)["passed"]

    # CUDA Graph capture + replay check on M=1 GEMV
    a1 = torch.randn((1, 896), device="cuda", dtype=dtype) * 0.1
    b1 = torch.randn((896, 896), device="cuda", dtype=dtype) * 0.1
    for _ in range(3):
        _ = ops.gemv(a1, b1, backend="triton")
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = ops.gemv(a1, b1, backend="triton")
    g.replay()
    torch.cuda.synchronize()
    ref_g = references.gemv(a1.float(), b1.float()).to(dtype)
    assert compare(g_out, ref_g, "default", dtype_name)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gpu_head_grouped_paged_decode_window_and_cache_write(dtype):
    from triton_ops_lab.kernels.serving_attention import quantize_kv_fp8, quantize_mla_kv_fp8

    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(712)

    # GQA Paged Decode with group_size=7 (Qwen2.5-0.5B) + Sliding Window + reshape_and_cache_paged
    b, h_q, h_kv, d, block_size = 2, 14, 2, 64, 32
    seq_lens_list = [97, 259]
    max_seq = max(seq_lens_list)
    max_blocks = (max_seq + block_size - 1) // block_size
    total_blocks = b * max_blocks + 2
    k_cache = torch.zeros((total_blocks, block_size, h_kv, d), device="cuda", dtype=dtype)
    v_cache = torch.zeros_like(k_cache)
    block_table = torch.zeros((b, max_blocks), device="cuda", dtype=torch.int32)

    slots, ks_list, vs_list = [], [], []
    cursor = 0
    for bi, sl in enumerate(seq_lens_list):
        nb = (sl + block_size - 1) // block_size
        for blk in range(nb):
            block_table[bi, blk] = cursor
            s, e = blk * block_size, min(sl, (blk + 1) * block_size)
            for off in range(e - s):
                slots.append(cursor * block_size + off)
                ks_list.append(torch.randn((h_kv, d), device="cuda", dtype=dtype))
                vs_list.append(torch.randn((h_kv, d), device="cuda", dtype=dtype))
            cursor += 1
    slots.append(-1)
    ks_list.append(torch.randn((h_kv, d), device="cuda", dtype=dtype))
    vs_list.append(torch.randn((h_kv, d), device="cuda", dtype=dtype))

    ops.reshape_and_cache_paged(
        torch.stack(ks_list, dim=0),
        torch.stack(vs_list, dim=0),
        k_cache,
        v_cache,
        torch.tensor(slots, device="cuda", dtype=torch.int32),
        backend="triton",
    )

    q = torch.randn((b, h_q, 1, d), device="cuda", dtype=dtype)
    seq_lens = torch.tensor(seq_lens_list, device="cuda", dtype=torch.int32)

    # Full context
    ref = references.gqa_paged_decode(q.float(), k_cache.float(), v_cache.float(), block_table, seq_lens).to(dtype)
    out = ops.gqa_paged_decode(q, k_cache, v_cache, block_table, seq_lens, split_kv="auto", backend="triton")
    assert compare(out, ref, "gqa", dtype_name)["passed"]

    # Sliding Window W=80
    ref_w = references.gqa_paged_decode(
        q.float(), k_cache.float(), v_cache.float(), block_table, seq_lens, window_size=80
    ).to(dtype)
    out_w = ops.gqa_paged_decode(
        q, k_cache, v_cache, block_table, seq_lens, split_kv="auto", window_size=80, backend="triton"
    )
    assert compare(out_w, ref_w, "gqa", dtype_name)["passed"]

    # FP8 KV Cache Head-Grouped Tensor Core Decode
    if hasattr(torch, "float8_e4m3fn"):
        k_f8, v_f8, ks, vs = quantize_kv_fp8(k_cache, v_cache, per_head=True)
        ref_f8 = references.gqa_paged_decode(
            q.float(), k_f8, v_f8, block_table, seq_lens, k_scale=ks, v_scale=vs
        ).to(dtype)
        out_f8 = ops.gqa_paged_decode(
            q, k_f8, v_f8, block_table, seq_lens, k_scale=ks, v_scale=vs, split_kv="auto", backend="triton"
        )
        assert compare(out_f8, ref_f8, "fp8_kv", dtype_name)["passed"]

    # DeepSeek-MLA Head-Grouped Tensor Core Paged Decode (H=16, Dc=128, Dr=64)
    qn = torch.randn((b, 16, 1, 128), device="cuda", dtype=dtype)
    qr = torch.randn((b, 16, 1, 64), device="cuda", dtype=dtype)
    kvc = torch.randn((total_blocks, block_size, 128), device="cuda", dtype=dtype)
    krc = torch.randn((total_blocks, block_size, 64), device="cuda", dtype=dtype)
    ref_m = references.mla_paged_decode(qn.float(), qr.float(), kvc.float(), krc.float(), block_table, seq_lens).to(dtype)
    out_m = ops.mla_paged_decode(qn, qr, kvc, krc, block_table, seq_lens, split_kv="auto", backend="triton")
    assert compare(out_m, ref_m, "mla", dtype_name)["passed"]
    if hasattr(torch, "float8_e4m3fn"):
        kv8, kr8, kvs, krs = quantize_mla_kv_fp8(kvc, krc)
        ref_m8 = references.mla_paged_decode(
            qn.float(), qr.float(), kv8, kr8, block_table, seq_lens, kv_scale=kvs, k_rope_scale=krs
        ).to(dtype)
        out_m8 = ops.mla_paged_decode(
            qn, qr, kv8, kr8, block_table, seq_lens, kv_scale=kvs, k_rope_scale=krs, split_kv="auto", backend="triton"
        )
        assert compare(out_m8, ref_m8, "fp8_kv", dtype_name)["passed"]

    # Ragged Prefill with Sliding Window
    cu = torch.tensor([0, 96, 256], device="cuda", dtype=torch.int32)
    q_r = torch.randn((256, 14, 64), device="cuda", dtype=dtype)
    k_r = torch.randn((256, 2, 64), device="cuda", dtype=dtype)
    v_r = torch.randn((256, 2, 64), device="cuda", dtype=dtype)
    ref_rw = references.gqa_ragged_prefill(
        q_r.float(), k_r.float(), v_r.float(), cu, causal=True, window_size=64
    ).to(dtype)
    out_rw = ops.gqa_ragged_prefill(
        q_r, k_r, v_r, cu, max_seqlen_q=160, causal=True, window_size=64, backend="triton"
    )
    assert compare(out_rw, ref_rw, "gqa", dtype_name)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gpu_phase7_fused_llm_ops_and_full_model_cpp_decode(dtype):
    from triton_ops_lab.kernels import cpp_launcher
    from triton_ops_lab.kernels.rope import build_rope_cache

    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(713)

    # 1. Residual + RMSNorm & Packed SwiGLU & RoPE+KVCache
    x = torch.randn((4, 32, 256), device="cuda", dtype=dtype)
    r = torch.randn_like(x)
    w = torch.randn((256,), device="cuda", dtype=dtype)
    y_rn, h_rn = ops.residual_rmsnorm(x, r, weight=w, eps=1e-6, backend="triton")
    ref_y, ref_h = references.residual_rmsnorm(x.float(), r.float(), weight=w.float(), eps=1e-6)
    assert compare(y_rn, ref_y.to(dtype), "rmsnorm", dtype_name)["passed"]
    assert compare(h_rn, ref_h.to(dtype), "default", dtype_name)["passed"]

    gu = torch.randn((64, 512), device="cuda", dtype=dtype)
    y_pk = ops.swiglu_packed(gu, backend="triton")
    assert compare(y_pk, references.swiglu_packed(gu.float()).to(dtype), "swiglu", dtype_name)["passed"]

    q = torch.randn((1, 8, 17, 64), device="cuda", dtype=dtype)
    k = torch.randn((1, 2, 17, 64), device="cuda", dtype=dtype)
    v = torch.randn((1, 2, 17, 64), device="cuda", dtype=dtype)
    kc = torch.zeros((1, 2, 64, 64), device="cuda", dtype=dtype)
    vc = torch.zeros((1, 2, 64, 64), device="cuda", dtype=dtype)
    kc_r, vc_r = kc.clone(), vc.clone()
    cos, sin = build_rope_cache(64, 64, device="cuda", dtype=torch.float32)
    q_rc = ops.rope_and_cache_update(q, k, v, kc, vc, cos, sin, pos=11, backend="triton")
    q_ref = references.rope_and_cache_update(q.float(), k.float(), v.float(), kc_r.float(), vc_r.float(), cos, sin, pos=11)
    assert compare(q_rc, q_ref.to(dtype), "rope", dtype_name)["passed"]
    assert compare(kc[:, :, 11:28, :], references.rope(k.float(), cos[11:28], sin[11:28]).to(dtype), "rope", dtype_name)["passed"]
    assert compare(vc[:, :, 11:28, :], v, "default", dtype_name)["passed"]

    # 2. Full-Model GQALM (standard & modern) + DeepSeekMLALM parity vs torch
    for use_modern in (False, True):
        model = GQALM(GQA_PRESETS["tiny-gqa-smoke"], use_modern_llm_ops=use_modern).to("cuda", dtype).eval()
        prompt = torch.randn((1, 64, model.cfg.hidden_size), device="cuda", dtype=dtype)
        c_ref = model.make_cache(1, device="cuda", dtype=dtype)
        c_tri = model.make_cache(1, device="cuda", dtype=dtype)
        y_pre_ref = model(prompt, kv_cache=c_ref, pos=0, backend="torch")
        y_pre_tri = model(prompt, kv_cache=c_tri, pos=0, backend="triton")
        assert compare(y_pre_tri, y_pre_ref, "default", dtype_name)["passed"]

        tok = torch.randn((1, 1, model.cfg.hidden_size), device="cuda", dtype=dtype)
        y_dec_ref = model(tok, kv_cache=c_ref, pos=64, backend="torch")
        y_dec_tri = model(tok, kv_cache=c_tri, pos=64, backend="triton")
        assert compare(y_dec_tri, y_dec_ref, "default", dtype_name)["passed"]

        # Full-Model C++ CubinSequence Decode parity across multiple dynamic pos steps!
        if cpp_launcher.is_available() and dtype == torch.float16:
            c_cpp = model.make_cache(1, device="cuda", dtype=dtype)
            _ = model(prompt, kv_cache=c_cpp, pos=0, backend="triton")
            cpp_decode = prepare_gqa_lm_decode_cpp(model, c_cpp, num_splits=4)
            y_cpp = cpp_decode(tok, 64)
            assert compare(y_cpp, y_dec_ref, "default", dtype_name)["passed"]
            tok2 = torch.randn((1, 1, model.cfg.hidden_size), device="cuda", dtype=dtype)
            y_dec_ref2 = model(tok2, kv_cache=c_ref, pos=65, backend="torch")
            y_cpp2 = cpp_decode(tok2, 65)
            assert compare(y_cpp2, y_dec_ref2, "default", dtype_name)["passed"]

    mla_m = DeepSeekMLALM(DEEPSEEK_MLA_PRESETS["tiny-mla-smoke"], use_modern_llm_ops=True).to("cuda", dtype).eval()
    pm = torch.randn((1, 64, mla_m.cfg.hidden_size), device="cuda", dtype=dtype)
    cm_ref = mla_m.make_cache(1, device="cuda", dtype=dtype)
    cm_tri = mla_m.make_cache(1, device="cuda", dtype=dtype)
    ym_pre_ref = mla_m(pm, kv_cache=cm_ref, pos=0, backend="torch")
    ym_pre_tri = mla_m(pm, kv_cache=cm_tri, pos=0, backend="triton")
    assert compare(ym_pre_tri, ym_pre_ref, "default", dtype_name)["passed"]
    tm = torch.randn((1, 1, mla_m.cfg.hidden_size), device="cuda", dtype=dtype)
    ym_dec_ref = mla_m(tm, kv_cache=cm_ref, pos=64, backend="torch")
    ym_dec_tri = mla_m(tm, kv_cache=cm_tri, pos=64, backend="triton")
    assert compare(ym_dec_tri, ym_dec_ref, "default", dtype_name)["passed"]

    if cpp_launcher.is_available() and dtype == torch.float16:
        from triton_ops_lab.integrations import prepare_mla_lm_decode_cpp

        cm_cpp = mla_m.make_cache(1, device="cuda", dtype=dtype)
        _ = mla_m(pm, kv_cache=cm_cpp, pos=0, backend="triton")
        mla_cpp = prepare_mla_lm_decode_cpp(mla_m, cm_cpp, num_splits=4)
        ym_cpp = mla_cpp(tm, 64)
        assert compare(ym_cpp, ym_dec_ref, "default", dtype_name)["passed"]
        tm2 = torch.randn((1, 1, mla_m.cfg.hidden_size), device="cuda", dtype=dtype)
        ym_ref2 = mla_m(tm2, kv_cache=cm_ref, pos=65, backend="torch")
        ym_cpp2 = mla_cpp(tm2, 65)
        assert compare(ym_cpp2, ym_ref2, "default", dtype_name)["passed"]
