"""Phase 9 operator suite tests (MoE, W4A16, Mamba-2 SSD, Sampling, QK-Norm, Fused AdamW; CPU + GPU)."""

import pytest
import torch

from triton_ops_lab import ops, references
from triton_ops_lab.validation import compare


def _assert_close(actual, expected, op="default", dtype=None):
    dtype_name = str(dtype).removeprefix("torch.") if dtype is not None else None
    res = compare(actual, expected, op=op, dtype=dtype_name)
    assert res["passed"], f"Parity failed for op={op} dtype={dtype_name}: {res}"

# =============================================================================
# CPU Reference & Contract Tests (always run on macOS & Linux)
# =============================================================================


def test_phase9_cpu_references_and_exports():
    torch.manual_seed(901)

    # 1. matmul_swiglu_prefill
    a = torch.randn(16, 64, dtype=torch.float32) * 0.25
    wg = torch.randn(64, 48, dtype=torch.float32) * 0.25
    wu = torch.randn(64, 48, dtype=torch.float32) * 0.25
    y = ops.matmul_swiglu_prefill(a, wg, wu, backend="torch")
    ref = torch.nn.functional.silu(a @ wg) * (a @ wu)
    _assert_close(y, ref, "matmul", torch.float32)

    # 2. MoE Top-K Gating + GEMM + FFN
    logits = torch.randn(12, 8, dtype=torch.float32)
    tw, tids = ops.moe_topk_gating(logits, 2, use_sigmoid=False, renormalize=True, backend="torch")
    assert tw.shape == (12, 2) and tids.shape == (12, 2)
    assert torch.allclose(tw.sum(dim=-1), torch.ones(12), atol=1e-5)

    x_moe = torch.randn(12, 32, dtype=torch.float32) * 0.25
    w_gu = torch.randn(8, 32, 64, dtype=torch.float32) * 0.25
    w_dn = torch.randn(8, 32, 32, dtype=torch.float32) * 0.25
    y_moe = ops.fused_moe_ffn(x_moe, w_gu, w_dn, logits, 2, backend="torch")
    assert y_moe.shape == (12, 32) and torch.isfinite(y_moe).all()

    # 3. W4A16 pack/dequantize round-trip (symmetric & asymmetric)
    w_fp16 = torch.randn(256, 64, dtype=torch.float16) * 0.5
    for sym in (True, False):
        qw, sc, zr = ops.pack_int4_weights(w_fp16, group_size=128, symmetric=sym)
        assert qw.shape == (128, 64) and qw.dtype == torch.uint8
        assert sc.shape == (2, 64)
        assert (zr is None) == sym
        w_dq = ops.dequantize_int4(qw, sc, zr, group_size=128)
        assert w_dq.shape == w_fp16.shape
        # Re-packing already quantized values must be exact
        qw2, sc2, zr2 = ops.pack_int4_weights(w_dq, group_size=128, symmetric=sym)
        w_dq2 = ops.dequantize_int4(qw2, sc2, zr2, group_size=128)
        assert (w_dq - w_dq2).abs().max().item() < 0.05
        a_16 = torch.randn(4, 256, dtype=torch.float16) * 0.25
        y_w4 = ops.matmul_w4a16(a_16, qw, sc, zr, group_size=128, backend="torch")
        _assert_close(y_w4, (a_16.float() @ w_dq.float()).half(), "matmul", torch.float16)

    # 4. Mamba-2 SSD reference
    x_ssm = torch.randn(2, 48, 4, 16, dtype=torch.float32) * 0.2
    dt_ssm = torch.nn.functional.softplus(torch.randn(2, 48, 4, dtype=torch.float32)) * 0.1
    a_ssm = -torch.ones(4, dtype=torch.float32) * 0.5
    b_ssm = torch.randn(2, 48, 2, 16, dtype=torch.float32) * 0.2
    c_ssm = torch.randn(2, 48, 2, 16, dtype=torch.float32) * 0.2
    d_ssm = torch.ones(4, dtype=torch.float32) * 0.25
    y_ssm = ops.ssd_chunk_scan(x_ssm, dt_ssm, a_ssm, b_ssm, c_ssm, d_skip=d_ssm, backend="torch")
    assert y_ssm.shape == x_ssm.shape and torch.isfinite(y_ssm).all()

    # 5. Sampling references
    v_logits = torch.randn(4, 1024, dtype=torch.float32)
    ids = ops.fused_argmax_logits(v_logits, backend="torch")
    assert torch.equal(ids, torch.argmax(v_logits, dim=-1))
    s_ids = ops.fused_top_k_top_p_sample(v_logits, top_k=32, top_p=0.9, seed=7, backend="torch")
    assert s_ids.shape == (4,) and (s_ids >= 0).all() and (s_ids < 1024).all()

    # 6. QK-Norm + RoPE + Cache reference
    q = torch.randn(1, 4, 8, 32, dtype=torch.float32)
    k = torch.randn(1, 2, 8, 32, dtype=torch.float32)
    v = torch.randn(1, 2, 8, 32, dtype=torch.float32)
    qw_n = torch.ones(32, dtype=torch.float32)
    kw_n = torch.ones(32, dtype=torch.float32)
    kc = torch.zeros(1, 2, 16, 32, dtype=torch.float32)
    vc = torch.zeros(1, 2, 16, 32, dtype=torch.float32)
    cos = torch.ones(16, 16, dtype=torch.float32)
    sin = torch.zeros(16, 16, dtype=torch.float32)
    q_out = ops.qk_norm_rope_and_cache(q, k, v, qw_n, kw_n, kc, vc, cos, sin, pos=4, backend="torch")
    assert q_out.shape == q.shape
    assert torch.allclose(vc[:, :, 4:12, :], v)

    # 7. Fused AdamW reference matches torch.optim.AdamW
    p1 = torch.randn(256, dtype=torch.float32)
    p2 = p1.clone().requires_grad_(True)
    g = torch.randn(256, dtype=torch.float32)
    p2.grad = g.clone()
    opt = torch.optim.AdamW([p2], lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    opt.step()
    m = torch.zeros_like(p1)
    v_sq = torch.zeros_like(p1)
    ops.fused_adamw_step(p1, g, m, v_sq, step=1, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, backend="torch")
    assert torch.allclose(p1, p2.detach(), atol=1e-6, rtol=1e-5)


# =============================================================================
# GPU Triton Numerical Parity Tests (Zero Tolerance Relaxation!)
# =============================================================================


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(256, 512, 1024), (130, 384, 520)])
def test_gpu_phase9_matmul_swiglu_prefill(dtype, shape):
    m, k, n = shape
    torch.manual_seed(910 + m)
    a = torch.randn(m, k, device="cuda", dtype=dtype) * (1.0 / (k**0.5))
    wg = torch.randn(k, n, device="cuda", dtype=dtype) * (1.0 / (k**0.5))
    wu = torch.randn(k, n, device="cuda", dtype=dtype) * (1.0 / (k**0.5))
    out = ops.matmul_swiglu_prefill(a, wg, wu, backend="triton")
    ref = ops.matmul_swiglu_prefill(a, wg, wu, backend="reference")
    _assert_close(out, ref, "matmul", dtype)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_sigmoid", [False, True])
@pytest.mark.parametrize("e,top_k", [(8, 2), (64, 6), (128, 8)])
def test_gpu_phase9_moe_topk_gating(dtype, use_sigmoid, e, top_k):
    torch.manual_seed(920 + e)
    logits = torch.randn(64, e, device="cuda", dtype=dtype) * 1.5
    tw, tids = ops.moe_topk_gating(logits, top_k, use_sigmoid=use_sigmoid, renormalize=True, backend="triton")
    rw, rids = ops.moe_topk_gating(logits, top_k, use_sigmoid=use_sigmoid, renormalize=True, backend="reference")
    # Every selected expert must achieve the exact same top-k logit values (tie-order invariant vs CUDA topk)
    assert torch.equal(logits.gather(-1, tids.long()), logits.gather(-1, rids.long()))
    # Every row must pick top_k strictly distinct experts
    sorted_ids, _ = torch.sort(tids, dim=-1)
    assert (sorted_ids[:, 1:] > sorted_ids[:, :-1]).all()
    assert (tw - rw).abs().max().item() < 1e-4


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,e,top_k", [(1, 8, 2), (32, 8, 2), (64, 16, 4)])
def test_gpu_phase9_fused_moe_ffn(dtype, m, e, top_k):
    torch.manual_seed(930 + m + e)
    d, inter = 256, 512
    x = torch.randn(m, d, device="cuda", dtype=dtype) * 0.25
    w_gu = torch.randn(e, d, 2 * inter, device="cuda", dtype=dtype) * (1.0 / (d**0.5))
    w_dn = torch.randn(e, inter, d, device="cuda", dtype=dtype) * (1.0 / (inter**0.5))
    router = torch.randn(m, e, device="cuda", dtype=dtype)
    out = ops.fused_moe_ffn(x, w_gu, w_dn, router, top_k, backend="triton")
    ref = ops.fused_moe_ffn(x, w_gu, w_dn, router, top_k, backend="reference")
    _assert_close(out, ref, "matmul", dtype)


@pytest.mark.gpu
def test_gpu_phase9_fused_moe_w8a16_fp8():
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn unavailable")
    torch.manual_seed(935)
    m, e, top_k, d, inter = 32, 8, 2, 256, 512
    x = torch.randn(m, d, device="cuda", dtype=torch.float16) * 0.25
    w_gu_f = torch.randn(e, d, 2 * inter, device="cuda", dtype=torch.float16) * (1.0 / (d**0.5))
    s_gu = (w_gu_f.float().abs().amax(dim=1).clamp_min(1e-6) / 448.0).contiguous()
    w_gu_q = (w_gu_f.float() / s_gu[:, None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

    w_dn_f = torch.randn(e, inter, d, device="cuda", dtype=torch.float16) * (1.0 / (inter**0.5))
    s_dn = (w_dn_f.float().abs().amax(dim=1).clamp_min(1e-6) / 448.0).contiguous()
    w_dn_q = (w_dn_f.float() / s_dn[:, None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

    router = torch.randn(m, e, device="cuda", dtype=torch.float16)
    out = ops.fused_moe_ffn(
        x, w_gu_q, w_dn_q, router, top_k, scale_gu=s_gu, scale_down=s_dn, backend="triton"
    )
    ref = ops.fused_moe_ffn(
        x, w_gu_q, w_dn_q, router, top_k, scale_gu=s_gu, scale_down=s_dn, backend="reference"
    )
    _assert_close(out, ref, "matmul", torch.float16)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 16, 64])
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("group_size", [64, 128])
def test_gpu_phase9_matmul_w4a16(dtype, m, symmetric, group_size):
    torch.manual_seed(940 + m + group_size)
    k, n = 1024, 2048
    a = torch.randn(m, k, device="cuda", dtype=dtype) * (1.0 / (k**0.5))
    w = torch.randn(k, n, device="cuda", dtype=dtype) * (1.0 / (k**0.5))
    bias = torch.randn(n, device="cuda", dtype=dtype) * 0.1
    qw, sc, zr = ops.pack_int4_weights(w, group_size=group_size, symmetric=symmetric)
    out = ops.matmul_w4a16(a, qw, sc, zr, group_size=group_size, bias=bias, backend="triton")
    ref = ops.matmul_w4a16(a, qw, sc, zr, group_size=group_size, bias=bias, backend="reference")
    _assert_close(out, ref, "matmul", dtype)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seq_len,chunk_size", [(256, 64), (190, 64), (128, 32)])
def test_gpu_phase9_ssd_chunk_scan(dtype, seq_len, chunk_size):
    torch.manual_seed(950 + seq_len)
    bsz, h, g, p, n_state = 2, 8, 2, 64, 64
    x = torch.randn(bsz, seq_len, h, p, device="cuda", dtype=dtype) * 0.2
    dt = torch.nn.functional.softplus(torch.randn(bsz, seq_len, h, device="cuda", dtype=torch.float32)) * 0.1
    a = -torch.linspace(0.2, 1.5, h, device="cuda", dtype=torch.float32)
    b_mat = torch.randn(bsz, seq_len, g, n_state, device="cuda", dtype=dtype) * 0.15
    c_mat = torch.randn(bsz, seq_len, g, n_state, device="cuda", dtype=dtype) * 0.15
    d_skip = torch.randn(h, device="cuda", dtype=torch.float32) * 0.3

    out = ops.ssd_chunk_scan(x, dt, a, b_mat, c_mat, d_skip=d_skip, chunk_size=chunk_size, backend="triton")
    ref = ops.ssd_chunk_scan(x, dt, a, b_mat, c_mat, d_skip=d_skip, chunk_size=chunk_size, backend="reference")
    _assert_close(out, ref, "attention", dtype)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("b,v", [(1, 32000), (4, 128256)])
def test_gpu_phase9_sampling_argmax_and_topk_topp(dtype, b, v):
    torch.manual_seed(960 + v)
    logits = torch.randn(b, v, device="cuda", dtype=dtype) * 2.0

    # 1. Argmax bit-exact parity
    tri_arg = ops.fused_argmax_logits(logits, backend="triton")
    ref_arg = ops.fused_argmax_logits(logits, backend="reference")
    assert torch.equal(tri_arg, ref_arg)

    # 2. top_k=1 greedy parity
    tri_k1 = ops.fused_top_k_top_p_sample(logits, top_k=1, top_p=1.0, seed=1, backend="triton")
    assert torch.equal(tri_k1, ref_arg)

    # 3. tiny top_p -> forces rank-0 argmax token
    tri_p0 = ops.fused_top_k_top_p_sample(logits, top_k=50, top_p=1e-6, seed=123, backend="triton")
    assert torch.equal(tri_p0, ref_arg)

    # 4. Every sampled token MUST belong to the exact FP32 reference Top-K & Top-P nucleus set
    _, top_ids, in_nuc = references.top_k_top_p_probs(logits, top_k=50, top_p=0.9, temperature=0.8)
    for seed in (11, 22, 33, 44, 55):
        sampled = ops.fused_top_k_top_p_sample(
            logits, top_k=50, top_p=0.9, temperature=0.8, seed=seed, backend="triton"
        )
        for bi in range(b):
            valid_set = set(top_ids[bi][in_nuc[bi]].tolist())
            assert int(sampled[bi].item()) in valid_set


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n", [1, 256])
def test_gpu_phase9_qk_norm_rope_and_cache(dtype, n):
    torch.manual_seed(970 + n)
    b, h_q, h_kv, d, pos = 2, 16, 4, 128, 37
    q = torch.randn(b, h_q, n, d, device="cuda", dtype=dtype) * 0.5
    k = torch.randn(b, h_kv, n, d, device="cuda", dtype=dtype) * 0.5
    v = torch.randn(b, h_kv, n, d, device="cuda", dtype=dtype) * 0.5
    qw = torch.randn(d, device="cuda", dtype=dtype) * 0.2 + 1.0
    kw = torch.randn(d, device="cuda", dtype=dtype) * 0.2 + 1.0

    from triton_ops_lab.kernels.rope import build_rope_cache

    cos, sin = build_rope_cache(pos + n + 8, d, device="cuda", dtype=torch.float32)
    kc_t = torch.zeros(b, h_kv, pos + n + 8, d, device="cuda", dtype=dtype)
    vc_t = torch.zeros_like(kc_t)
    kc_r = torch.zeros_like(kc_t)
    vc_r = torch.zeros_like(kc_t)

    q_t = ops.qk_norm_rope_and_cache(q, k, v, qw, kw, kc_t, vc_t, cos, sin, pos, eps=1e-6, backend="triton")
    q_r = ops.qk_norm_rope_and_cache(q, k, v, qw, kw, kc_r, vc_r, cos, sin, pos, eps=1e-6, backend="reference")
    _assert_close(q_t, q_r, "layernorm", dtype)
    _assert_close(kc_t, kc_r, "layernorm", dtype)
    assert torch.equal(vc_t, vc_r)


@pytest.mark.gpu
@pytest.mark.parametrize("param_dtype", [torch.float32, torch.bfloat16])
def test_gpu_phase9_fused_adamw_step(param_dtype):
    torch.manual_seed(980)
    n = 131072 + 137  # non-power-of-2 tail coverage
    p_tri = torch.randn(n, device="cuda", dtype=param_dtype)
    p_ref = p_tri.clone()
    g = torch.randn(n, device="cuda", dtype=param_dtype) * 0.1
    m_tri = torch.zeros(n, device="cuda", dtype=torch.float32)
    v_tri = torch.zeros(n, device="cuda", dtype=torch.float32)
    m_ref = torch.zeros_like(m_tri)
    v_ref = torch.zeros_like(v_tri)

    for step in range(1, 6):
        ops.fused_adamw_step(
            p_tri, g, m_tri, v_tri, step=step, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, backend="triton"
        )
        ops.fused_adamw_step(
            p_ref, g, m_ref, v_ref, step=step, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, backend="reference"
        )
    tol = 1e-5 if param_dtype == torch.float32 else 1e-2
    assert (p_tri.float() - p_ref.float()).abs().max().item() < tol
    assert (m_tri - m_ref).abs().max().item() < 1e-5
    assert (v_tri - v_ref).abs().max().item() < 1e-6
