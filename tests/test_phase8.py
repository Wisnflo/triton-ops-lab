"""Phase 8 Frontier Triton unit & real-GPU tests:
- Vocab-Tiled Flash Linear + CrossEntropy (zero CPU sync, L2-resident V-slicing, exact parity)
- DeepSeek-V3 Blockwise Scaled FP8 GEMM (1x128 A-scale x 128x128 B-scale)
- Register-lean _gemm_fp8 (32-bit offsets + EVEN_MN) & _gemm (EVEN_MN Prefill)
- Small-N single-kernel Decode GEMV (qwen05b-qkv-m1 1x896x1152)
- Fused kv_cache_update & Full-Model Prefill C++ CubinSequence (prepare_gqa_lm_prefill_cpp)
"""

from __future__ import annotations

import pytest
import torch

from triton_ops_lab import (
    fused_linear_cross_entropy,
    gemv,
    matmul,
    matmul_fp8,
    matmul_fp8_blockwise,
    references,
)
from triton_ops_lab.integrations import (
    GQA_PRESETS,
    GQALM,
    prepare_gqa_lm_prefill_cpp,
)
from triton_ops_lab.validation import compare


# ---------------------------------------------------------------------------
# CPU Contract & Reference Tests
# ---------------------------------------------------------------------------


def test_quantize_and_reference_fp8_blockwise_tighter_than_pertensor():
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn unavailable")

    torch.manual_seed(42)
    m, k, n = 128, 512, 256
    # Inject massive-activation sink outlier (row 0 = 5000.0 vs ~0.044 normal -> >10^5 ratio):
    # under per-tensor e4m3fn (min subnormal 2^-9 vs max 448), normal tokens flush to zero,
    # whereas DeepSeek-V3 1x128 blockwise isolates the outlier to row 0 block 0.
    a = torch.randn(m, k, dtype=torch.float32) * (1.0 / (k**0.5))
    a[0, :16] = 15000.0
    b = torch.randn(k, n, dtype=torch.float32) * (1.0 / (k**0.5))
    exact = (a @ b).to(torch.float16)

    qa_pt, sa_pt = references.quantize_fp8(a)
    qb_pt, sb_pt = references.quantize_fp8(b)
    out_pt = references.matmul_fp8(qa_pt, qb_pt, sa_pt, sb_pt, out_dtype=torch.float16)

    qa_bk, sa_bk, qb_bk, sb_bk = references.quantize_fp8_blockwise(a, b)
    out_bk = matmul_fp8_blockwise(qa_bk, qb_bk, sa_bk, sb_bk, out_dtype=torch.float16, backend="reference")

    # Compare normal-token error (rows 1:) where per-tensor dynamic range is crushed by sink row 0.
    err_pt = (out_pt[1:].float() - exact[1:].float()).abs().max().item()
    err_bk = (out_bk[1:].float() - exact[1:].float()).abs().max().item()
    assert err_bk < err_pt * 0.25, f"Expected blockwise err ({err_bk}) << per-tensor ({err_pt})"


def test_matmul_fp8_blockwise_cpu_contract():
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn unavailable")

    torch.manual_seed(7)
    a = torch.randn(37, 192, dtype=torch.float32) * 0.05
    b = torch.randn(192, 160, dtype=torch.float32) * 0.05
    bias = torch.randn(160, dtype=torch.float16) * 0.1
    res = torch.randn(37, 160, dtype=torch.float16) * 0.1
    qa, sa, qb, sb = references.quantize_fp8_blockwise(a, b)
    out = matmul_fp8_blockwise(
        qa, qb, sa, sb, bias=bias, activation="gelu", residual=res, out_dtype=torch.float16, backend="reference"
    )
    assert out.shape == (37, 160)
    assert out.dtype == torch.float16
    with pytest.raises(ValueError):
        matmul_fp8_blockwise(qa, qb, sa, sb, backend="invalid")


@pytest.mark.gpu
def test_vocab_tiled_ce_budget_selection():
    from triton_ops_lab.kernels.fused_linear_ce import _choose_vocab_and_m_tiles

    mc, vt = _choose_vocab_and_m_tiles(2048, 32000, 2, 256)
    assert mc == 2048 and vt == 4096
    assert mc * vt * 2 <= 16 * 1024 * 1024

    mc_l3, vt_l3 = _choose_vocab_and_m_tiles(2048, 128256, 2, 256)
    assert mc_l3 == 2048 and vt_l3 == 4096
    assert mc_l3 * vt_l3 * 2 <= 16 * 1024 * 1024

    mc_huge, vt_huge = _choose_vocab_and_m_tiles(16384, 32000, 2, 256)
    assert mc_huge < 16384 and vt_huge == 1024
    assert mc_huge * vt_huge * 2 <= 16 * 1024 * 1024


def test_llama3_8b_presets():
    assert "llama3-8b" in GQA_PRESETS
    assert "llama3-8b-4l" in GQA_PRESETS
    cfg = GQA_PRESETS["llama3-8b-4l"]
    assert cfg.hidden_size == 4096
    assert cfg.intermediate_size == 14336
    assert cfg.num_attention_heads == 32
    assert cfg.num_key_value_heads == 8
    assert cfg.head_dim == 128
    assert cfg.num_hidden_layers == 4


@pytest.mark.gpu
def test_wave_quantized_decode_splits_gpu():
    from triton_ops_lab.kernels.serving_attention import choose_decode_splits

    # On L4 (58 SMs): multi-CTA occupancy (2 CTAs/SM -> 116 slots) avoids 1-CTA/SM L2 stalls
    assert choose_decode_splits(1, 8, 8192, 32, 58, "auto", ctas_per_sm=2) == 14
    assert choose_decode_splits(1, 8, 8192, 32, 58, "auto", ctas_per_sm=1) == 7
    # High-batch B=32, Hkv=2, N=2048 balances Stage-1 waves and Stage-2 reduce cost -> s=5
    assert choose_decode_splits(32, 2, 2048, 32, 58, "auto", ctas_per_sm=3) == 5
    # Single-req Qwen2.5-0.5B B=1, Hkv=2, N=2048 -> s=16; N=8192 -> s=37 (74 CTAs, 7 blk/split)
    assert choose_decode_splits(1, 2, 2048, 32, 58, "auto", ctas_per_sm=3) == 16
    assert choose_decode_splits(1, 2, 8192, 32, 58, "auto", ctas_per_sm=3) == 37


# ---------------------------------------------------------------------------
# GPU Kernel Correctness & Frontier Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m,h,v,with_bias", [(64, 128, 513, True), (512, 256, 8192, False), (2048, 256, 12000, True)])
def test_vocab_tiled_flash_linear_ce_gpu(dtype, m, h, v, with_bias):
    torch.manual_seed(123)
    dtype_name = str(dtype).removeprefix("torch.")
    x = (torch.randn(m, h, device="cuda", dtype=dtype) * 0.25).requires_grad_(True)
    w = (torch.randn(v, h, device="cuda", dtype=dtype) * (1.0 / (h**0.5))).requires_grad_(True)
    b = (torch.randn(v, device="cuda", dtype=dtype) * 0.05).requires_grad_(True) if with_bias else None
    targets = torch.randint(0, v, (m,), device="cuda", dtype=torch.int64)
    targets[::17] = -100

    # Exact FP32 autograd reference
    xr = x.detach().float().requires_grad_(True)
    wr = w.detach().float().requires_grad_(True)
    br = b.detach().float().requires_grad_(True) if with_bias else None
    loss_ref = torch.nn.functional.cross_entropy(
        torch.nn.functional.linear(xr, wr, br), targets, ignore_index=-100
    )
    loss_ref.backward()
    gx_ref = xr.grad.to(dtype)
    gw_ref = wr.grad.to(dtype)
    gb_ref = br.grad.to(dtype) if br is not None else None

    from triton_ops_lab.kernels.fused_linear_ce import fused_linear_cross_entropy_fwd_bwd

    loss_tri, gx_tri, gw_tri, gb_tri = fused_linear_cross_entropy_fwd_bwd(
        x.detach(),
        w.detach(),
        targets,
        bias=b.detach() if b is not None else None,
        ignore_index=-100,
        chunk_size=256,
        compute_grad=True,
    )
    assert compare(loss_tri.reshape(1), loss_ref.detach().reshape(1), "fused_linear_ce", dtype_name)["passed"]
    assert compare(gx_tri, gx_ref, "fused_linear_ce", dtype_name)["passed"]
    assert compare(gw_tri, gw_ref, "fused_linear_ce", dtype_name)["passed"]
    if with_bias:
        assert compare(gb_tri, gb_ref, "fused_linear_ce", dtype_name)["passed"]

    # Also verify single-pass autograd wrapper (both unit grad_loss=1.0 and scaled grad_loss=2.5)
    from triton_ops_lab.kernels.fused_linear_ce import fused_linear_cross_entropy_autograd

    loss_pub = fused_linear_cross_entropy_autograd(
        x, w, targets, bias=b, ignore_index=-100, chunk_size=256
    )
    loss_pub.backward()
    assert compare(x.grad, gx_ref, "fused_linear_ce", dtype_name)["passed"]
    assert compare(w.grad, gw_ref, "fused_linear_ce", dtype_name)["passed"]
    if with_bias:
        assert compare(b.grad, gb_ref, "fused_linear_ce", dtype_name)["passed"]

    x2 = x.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    loss_scaled = fused_linear_cross_entropy_autograd(
        x2, w2, targets, bias=None, ignore_index=-100, chunk_size=256
    )
    (loss_scaled * 2.5).backward()
    assert torch.isfinite(x2.grad).all() and torch.isfinite(w2.grad).all()

    # And verify public inference-only ops.fused_linear_cross_entropy on detached tensors
    loss_inf = fused_linear_cross_entropy(
        x.detach(),
        w.detach(),
        targets,
        bias=b.detach() if b is not None else None,
        ignore_index=-100,
        chunk_size=256,
        backend="triton",
    )
    assert compare(loss_inf.reshape(1), loss_ref.detach().reshape(1), "fused_linear_ce", dtype_name)["passed"]


@pytest.mark.gpu
def test_vocab_tiled_flash_linear_ce_all_ignored_gpu():
    from triton_ops_lab.kernels.fused_linear_ce import fused_linear_cross_entropy_fwd_bwd

    x = torch.randn(64, 128, device="cuda", dtype=torch.float16) * 0.2
    w = torch.randn(512, 128, device="cuda", dtype=torch.float16) * 0.1
    targets = torch.full((64,), -100, device="cuda", dtype=torch.int64)
    loss, gx, gw, _ = fused_linear_cross_entropy_fwd_bwd(x, w, targets, ignore_index=-100, compute_grad=True)
    assert float(loss.item()) == 0.0
    assert float(gx.abs().max().item()) == 0.0
    assert float(gw.abs().max().item()) == 0.0


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(512, 512, 512), (2048, 2048, 2048), (300, 384, 400)])
def test_matmul_fp8_blockwise_gpu(shape):
    if torch.cuda.get_device_capability() < (8, 9) or not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("Requires Ada sm_89+ with float8_e4m3fn")
    from triton_ops_lab.kernels.matmul import quantize_fp8_blockwise

    m, k, n = shape
    torch.manual_seed(99)
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
    b = torch.randn(k, n, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
    qa, sa, qb, sb = quantize_fp8_blockwise(a, b)
    out_tri = matmul_fp8_blockwise(qa, qb, sa, sb, out_dtype=torch.float16, backend="triton")
    out_ref = matmul_fp8_blockwise(qa, qb, sa, sb, out_dtype=torch.float16, backend="reference")
    assert compare(out_tri, out_ref, "fp8_gemm", "float16")["passed"]


@pytest.mark.gpu
def test_matmul_fp8_register_lean_and_scaled_mm_parity_gpu():
    if torch.cuda.get_device_capability() < (8, 9) or not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("Requires Ada sm_89+ with float8_e4m3fn")
    from triton_ops_lab.kernels.matmul import quantize_fp8

    torch.manual_seed(77)
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16) * (1.0 / 32.0)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16) * (1.0 / 32.0)
    qa, sa = quantize_fp8(a)
    qb_row, sb = quantize_fp8(b)
    qb_col = qb_row.t().contiguous().t()

    out_tri = matmul_fp8(qa, qb_col, sa, sb, out_dtype=torch.float16, backend="triton")
    out_ref = matmul_fp8(qa, qb_col, sa, sb, out_dtype=torch.float16, backend="reference")
    assert compare(out_tri, out_ref, "fp8_gemm", "float16")["passed"]

    if hasattr(torch, "_scaled_mm"):
        out_cublas = torch._scaled_mm(qa, qb_col, scale_a=sa, scale_b=sb, out_dtype=torch.float16)
        assert compare(out_tri, out_cublas, "fp8_gemm", "float16")["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(512, 896, 1152), (512, 896, 4864), (512, 4864, 896)])
def test_prefill_even_mn_gemm_gpu(shape):
    m, k, n = shape
    torch.manual_seed(11)
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
    b = torch.randn(k, n, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
    bias = torch.randn(n, device="cuda", dtype=torch.float16) * 0.05
    out_tri = matmul(a, b, bias=bias, activation="gelu", variant="fused", backend="triton")
    out_ref = references.matmul(a, b, bias=bias, activation="gelu")
    assert compare(out_tri, out_ref, "matmul", "float16")["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(1, 896, 1152), (1, 896, 896), (1, 4864, 896)])
def test_small_n_single_kernel_gemv_gpu(shape):
    m, k, n = shape
    torch.manual_seed(21)
    a = torch.randn(m, k, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
    b = torch.randn(k, n, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
    out_tri = gemv(a, b, backend="triton")
    out_ref = references.gemv(a, b)
    assert compare(out_tri, out_ref, "matmul", "float16")["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("modern", [False, True])
def test_prepare_gqa_lm_prefill_cpp_gpu(modern):
    torch.manual_seed(33)
    cfg = GQA_PRESETS["tiny-gqa-smoke"]
    model = GQALM(cfg, use_modern_llm_ops=modern).to(device="cuda", dtype=torch.float16).eval()
    x = torch.randn(1, 128, cfg.hidden_size, device="cuda", dtype=torch.float16) * 0.25

    c_ref = model.make_cache(1, device="cuda", dtype=torch.float16)
    y_ref = model(x, kv_cache=c_ref, pos=0, backend="torch")

    c_cpp = model.make_cache(1, device="cuda", dtype=torch.float16)
    runner = prepare_gqa_lm_prefill_cpp(model, c_cpp, 128)
    y_cpp = runner(x)

    max_abs = float((y_cpp.float() - y_ref.float()).abs().max().item())
    assert max_abs < 0.03, f"Prefill CubinSequence mismatch: max_abs={max_abs}"
    kv_err = float((c_cpp.k[0][:, :, :128] - c_ref.k[0][:, :, :128]).abs().max().item())
    assert kv_err < 0.02, f"Prefill KV cache mismatch: kv_err={kv_err}"
