"""Phase 11 P0 Safety, Correctness & Architecture Hardening Tests (CPU + GPU)."""

from __future__ import annotations

import math

import pytest
import torch

from triton_ops_lab import ops, references
from triton_ops_lab.kernels import cpp_launcher, launch
from triton_ops_lab.references import quantize_kv_fp8
from triton_ops_lab.validation import compare


def _assert_close(actual, expected, op="default", dtype=None):
    dtype_name = str(dtype).removeprefix("torch.") if dtype is not None else None
    res = compare(actual, expected, op=op, dtype=dtype_name)
    assert res["passed"], f"Parity failed for op={op} dtype={dtype_name}: {res}"


# =============================================================================
# CPU Tests (always run on macOS & Linux)
# =============================================================================


def test_phase11_device_profile_classification(monkeypatch):
    """Verify DeviceProfile separates 128-SM 99KB consumer GPUs (RTX 4090) from A100/H100."""
    l4 = launch.DeviceProfile(
        sm_count=58, capability=(8, 9), max_smem_optin=99 * 1024, l2_cache_bytes=48 * 1024 * 1024
    )
    a10 = launch.DeviceProfile(
        sm_count=72, capability=(8, 6), max_smem_optin=99 * 1024, l2_cache_bytes=6 * 1024 * 1024
    )
    rtx4090 = launch.DeviceProfile(
        sm_count=128, capability=(8, 9), max_smem_optin=99 * 1024, l2_cache_bytes=72 * 1024 * 1024
    )
    a100 = launch.DeviceProfile(
        sm_count=108, capability=(8, 0), max_smem_optin=163 * 1024, l2_cache_bytes=40 * 1024 * 1024
    )
    h100 = launch.DeviceProfile(
        sm_count=132, capability=(9, 0), max_smem_optin=227 * 1024, l2_cache_bytes=50 * 1024 * 1024
    )

    assert not l4.has_large_smem and not l4.is_datacenter_high_bw and l4.supports_native_fp8
    assert not a10.has_large_smem and not a10.is_datacenter_high_bw and not a10.supports_native_fp8
    # Crucial regression check: RTX 4090 has 128 SMs (>=100) but only 99 KB opt-in SMEM!
    assert not rtx4090.has_large_smem
    assert not rtx4090.is_datacenter_high_bw
    assert rtx4090.supports_native_fp8
    assert a100.has_large_smem and a100.is_datacenter_high_bw and not a100.supports_native_fp8
    assert h100.has_large_smem and h100.is_datacenter_high_bw and h100.supports_native_fp8

    # Verify device_profile() respects current_device() when device.index is None
    class _FakeProps:
        multi_processor_count = 128
        major = 8
        minor = 9
        shared_memory_per_block_optin = 101376
        L2_cache_size = 75497472

    launch._PROFILE_CACHE.clear()
    launch._SM_COUNT_CACHE.clear()
    launch._CAPABILITY_CACHE.clear()
    try:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: _FakeProps())
        prof = launch.device_profile(torch.device("cuda"))
        assert prof.sm_count == 128
        assert not prof.has_large_smem
        assert not prof.is_datacenter_high_bw
        assert 2 in launch._PROFILE_CACHE
        assert launch.device_sm_count(torch.device("cuda")) == 128
        assert launch.device_capability(torch.device("cuda")) == (8, 9)
    finally:
        launch._PROFILE_CACHE.clear()
        launch._SM_COUNT_CACHE.clear()
        launch._CAPABILITY_CACHE.clear()


def test_phase11_quantize_kv_fp8_layouts():
    """Verify quantize_kv_fp8 reduces over the right head axis for paged, bhnd, and thd layouts."""
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn unavailable")

    torch.manual_seed(1101)
    # Give each of the 4 KV heads dramatically different magnitudes [1, 10, 100, 1000]
    head_scales = torch.tensor([1.0, 10.0, 100.0, 1000.0], dtype=torch.float32)

    # 1. paged: [num_blocks=2, block_size=16, H_kv=4, D=32]
    k_paged = torch.randn(2, 16, 4, 32, dtype=torch.float16) * head_scales.view(1, 1, 4, 1).half()
    v_paged = torch.randn(2, 16, 4, 32, dtype=torch.float16) * head_scales.view(1, 1, 4, 1).half()
    kq, vq, ks, vs = quantize_kv_fp8(k_paged, v_paged, per_head=True, layout="paged")
    assert kq.shape == k_paged.shape and ks.shape == (4,) and vs.shape == (4,)
    assert ks[3].item() > ks[2].item() * 3.0 > ks[1].item() * 9.0 > ks[0].item() * 27.0

    # 2. bhnd: [B=2, H_kv=4, N=16, D=32]
    k_bhnd = torch.randn(2, 4, 16, 32, dtype=torch.float16) * head_scales.view(1, 4, 1, 1).half()
    v_bhnd = torch.randn(2, 4, 16, 32, dtype=torch.float16) * head_scales.view(1, 4, 1, 1).half()
    kq2, vq2, ks2, vs2 = quantize_kv_fp8(k_bhnd, v_bhnd, per_head=True, layout="bhnd")
    assert kq2.shape == k_bhnd.shape and ks2.shape == (4,) and vs2.shape == (4,)
    assert ks2[3].item() > ks2[2].item() * 3.0 > ks2[1].item() * 9.0 > ks2[0].item() * 27.0
    # Verify dequantized bhnd round-trip stays accurate on head 0 (not crushed by head 3's 1000x!)
    k_dq0 = kq2[:, 0].float() * ks2[0]
    assert (k_dq0 - k_bhnd[:, 0].float()).abs().max().item() < 0.25

    # 3. thd: [T=24, H_kv=4, D=32]
    k_thd = torch.randn(24, 4, 32, dtype=torch.float16) * head_scales.view(1, 4, 1).half()
    v_thd = torch.randn(24, 4, 32, dtype=torch.float16) * head_scales.view(1, 4, 1).half()
    kq3, vq3, ks3, vs3 = quantize_kv_fp8(k_thd, v_thd, per_head=True, layout="thd")
    assert kq3.shape == k_thd.shape and ks3.shape == (4,) and vs3.shape == (4,)
    assert ks3[3].item() > ks3[2].item() * 3.0 > ks3[1].item() * 9.0 > ks3[0].item() * 27.0

    # 4. per-tensor mode & invalid layout guard
    _, _, ks_t, vs_t = quantize_kv_fp8(k_bhnd, v_bhnd, per_head=False, layout="bhnd")
    assert ks_t.shape == (1,) and vs_t.shape == (1,)
    with pytest.raises(ValueError):
        quantize_kv_fp8(k_bhnd, v_bhnd, layout="invalid")
    with pytest.raises(ValueError):
        quantize_kv_fp8(k_thd, v_thd, layout="bhnd")


def test_phase11_sampling_cpu_edge_cases():
    """Verify temperature=0, pure Top-P (top_k=None/-1), top_k>128, and NaN/Inf safety on CPU."""
    torch.manual_seed(1102)
    logits = torch.randn(4, 512, dtype=torch.float32)

    # Greedy temperature=0.0 matches argmax
    arg = ops.fused_argmax_logits(logits, backend="torch")
    greedy = ops.fused_top_k_top_p_sample(logits, top_k=50, top_p=0.9, temperature=0.0, backend="torch")
    assert torch.equal(greedy, arg)

    # Pure Top-P (top_k=None, top_k=-1, top_k=0) and large top_k > 128
    for tk in (None, -1, 0, 256):
        probs, ids, in_nuc = references.top_k_top_p_probs(logits, top_k=tk, top_p=0.85, temperature=0.9)
        assert torch.isfinite(probs).all()
        assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-5)
        sampled = ops.fused_top_k_top_p_sample(
            logits, top_k=tk, top_p=0.85, temperature=0.9, seed=19, backend="torch"
        )
        for bi in range(4):
            valid_set = set(ids[bi][in_nuc[bi]].tolist())
            assert int(sampled[bi].item()) in valid_set

    # Pathological NaN / +inf / -inf rows
    edge = torch.full((4, 64), float("-inf"), dtype=torch.float32)
    edge[0] = float("nan")  # all NaN
    edge[1, 0] = float("nan")
    edge[1, 17] = 3.5  # mixed NaN + finite
    edge[2, 42] = float("inf")  # +inf
    # row 3 stays all -inf

    edge_arg = ops.fused_argmax_logits(edge, backend="torch")
    assert edge_arg.tolist() == [0, 17, 42, 0]

    for tk in (16, None):
        edge_s = ops.fused_top_k_top_p_sample(
            edge, top_k=tk, top_p=0.9, temperature=1.0, seed=7, backend="torch"
        )
        assert (edge_s >= 0).all() and (edge_s < 64).all()
        assert int(edge_s[1].item()) == 17
        assert int(edge_s[2].item()) == 42

    with pytest.raises(ValueError):
        ops.fused_top_k_top_p_sample(logits, temperature=-0.1, backend="torch")


def test_phase11_qk_norm_rope_weight_offset_cpu():
    """Verify Gemma-3 zero-centered (1.0 + weight) QK-Norm reference path on CPU."""
    torch.manual_seed(1103)
    b, h_q, h_kv, n, d, pos = 1, 4, 2, 8, 32, 4
    q = torch.randn(b, h_q, n, d, dtype=torch.float32)
    k = torch.randn(b, h_kv, n, d, dtype=torch.float32)
    v = torch.randn(b, h_kv, n, d, dtype=torch.float32)
    qw = torch.randn(d, dtype=torch.float32) * 0.1
    kw = torch.randn(d, dtype=torch.float32) * 0.1
    cos = torch.ones(pos + n + 4, d // 2, dtype=torch.float32)
    sin = torch.zeros(pos + n + 4, d // 2, dtype=torch.float32)

    kc1, vc1 = torch.zeros(b, h_kv, pos + n + 4, d), torch.zeros(b, h_kv, pos + n + 4, d)
    kc2, vc2 = torch.zeros_like(kc1), torch.zeros_like(vc1)

    q_off = ops.qk_norm_rope_and_cache(
        q, k, v, qw, kw, kc1, vc1, cos, sin, pos, eps=1e-6, weight_offset=1.0, backend="torch"
    )
    q_exp = ops.qk_norm_rope_and_cache(
        q, k, v, qw + 1.0, kw + 1.0, kc2, vc2, cos, sin, pos, eps=1e-6, weight_offset=0.0, backend="torch"
    )
    assert torch.allclose(q_off, q_exp, atol=1e-6, rtol=1e-6)
    assert torch.allclose(kc1, kc2, atol=1e-6, rtol=1e-6)
    assert torch.equal(vc1, vc2)


def test_phase11_cpp_launcher_arg_spec_and_flags_cpu(monkeypatch):
    """Verify _arg_spec_flags distinguishes tensor dtypes, tuple arity, and int32/int64 widths."""
    t_f16 = torch.empty(16, dtype=torch.float16)
    t_bf16 = torch.empty(16, dtype=torch.bfloat16)
    t_f32 = torch.empty(16, dtype=torch.float32)

    f1 = cpp_launcher._arg_spec_flags((t_f16, 16))
    f2 = cpp_launcher._arg_spec_flags((t_bf16, 16))
    f3 = cpp_launcher._arg_spec_flags((t_f32, 16))
    f4 = cpp_launcher._arg_spec_flags((t_f16, 16, 1))
    assert f1 != f2 and f1 != f3 and f2 != f3
    assert f1 != f4

    # Int width classes: signed int32 vs >2^31-1 unsigned vs >2^32-1 or <-2^31 int64
    w_s32 = cpp_launcher._arg_spec_flags((t_f16, 1024))
    w_u32 = cpp_launcher._arg_spec_flags((t_f16, (1 << 31) + 16))
    w_i64_pos = cpp_launcher._arg_spec_flags((t_f16, (1 << 32) + 16))
    w_i64_neg = cpp_launcher._arg_spec_flags((t_f16, -(1 << 31) - 16))
    assert w_s32 != w_u32 and w_s32 != w_i64_pos and w_u32 != w_i64_pos
    assert w_i64_pos == w_i64_neg  # both map to 64-bit integer width class
    assert cpp_launcher._arg_spec_flags((t_f16, 1, 16, 17))[1:] == (2, 1, 0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    assert cpp_launcher._resolve_device_index(torch.device("cuda", 1)) == 1
    assert cpp_launcher._resolve_device_index(torch.device("cuda")) == 2
    assert cpp_launcher._resolve_device_index(3) == 3


# =============================================================================
# GPU Hardening & Regression Tests (Run on Colab A100 + compute-sanitizer)
# =============================================================================


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n", [160, 190, 191, 224, 255])
def test_gpu_phase11_attention_bwd_causal_d128_non_aligned(dtype, n):
    """Exact reproducer for the P0 attention_bwd D=128 causal dK/dV double-counting bug."""
    torch.manual_seed(1110 + n)
    b, h, d = 2, 4, 128
    q = torch.randn(b, h, n, d, device="cuda", dtype=dtype) * (1.0 / math.sqrt(d))
    k = torch.randn(b, h, n, d, device="cuda", dtype=dtype) * (1.0 / math.sqrt(d))
    v = torch.randn(b, h, n, d, device="cuda", dtype=dtype) * (1.0 / math.sqrt(d))
    do = torch.randn(b, h, n, d, device="cuda", dtype=dtype) * 0.5

    dq_t, dk_t, dv_t = ops.attention_backward(do, q, k, v, causal=True, backend="triton")
    dq_r, dk_r, dv_r = ops.attention_backward(do, q, k, v, causal=True, backend="reference")

    _assert_close(dq_t, dq_r, "attention_bwd", dtype)
    _assert_close(dk_t, dk_r, "attention_bwd", dtype)
    _assert_close(dv_t, dv_r, "attention_bwd", dtype)

    # Also verify explicit non-contiguous LSE tensor works cleanly
    from triton_ops_lab.kernels.attention_bwd import attention_backward as kern_bwd
    from triton_ops_lab.kernels.attention_bwd import attention_fwd_lse

    out_fwd, lse = attention_fwd_lse(q, k, v, causal=True)
    lse_nc = lse.transpose(0, 1).contiguous().transpose(0, 1)
    assert not lse_nc.is_contiguous()
    dq_nc, dk_nc, dv_nc = kern_bwd(do, q, k, v, out_fwd, lse_nc, causal=True)
    assert torch.equal(dq_nc, dq_t)
    assert torch.equal(dk_nc, dk_t)
    assert torch.equal(dv_nc, dv_t)


@pytest.mark.gpu
@pytest.mark.parametrize("k_per_head,v_per_head", [(True, False), (False, True)])
def test_gpu_phase11_reshape_and_cache_mixed_per_head_scalar_scale(k_per_head, v_per_head):
    """Exact reproducer for the P0 OOB read when K/V FP8 scales mix per-head and scalar tensors."""
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn unavailable")

    torch.manual_seed(1120)
    t, h_kv, d = 24, 8, 64
    num_blocks, block_size = 8, 16
    k = torch.randn(t, h_kv, d, device="cuda", dtype=torch.float16) * 1.5
    v = torch.randn(t, h_kv, d, device="cuda", dtype=torch.float16) * 1.5
    slot_mapping = torch.randperm(num_blocks * block_size, device="cuda", dtype=torch.int32)[:t]

    k_scale = (
        torch.linspace(0.01, 0.08, h_kv, device="cuda", dtype=torch.float32)
        if k_per_head
        else torch.tensor([0.04], device="cuda", dtype=torch.float32)
    )
    v_scale = (
        torch.linspace(0.02, 0.09, h_kv, device="cuda", dtype=torch.float32)
        if v_per_head
        else torch.tensor([0.05], device="cuda", dtype=torch.float32)
    )

    kc_t = torch.zeros((num_blocks, block_size, h_kv, d), device="cuda", dtype=torch.float8_e4m3fn)
    vc_t = torch.zeros_like(kc_t)
    kc_r = torch.zeros_like(kc_t)
    vc_r = torch.zeros_like(kc_t)

    ops.reshape_and_cache_paged(
        k, v, kc_t, vc_t, slot_mapping, k_scale=k_scale, v_scale=v_scale, backend="triton"
    )
    ops.reshape_and_cache_paged(
        k, v, kc_r, vc_r, slot_mapping, k_scale=k_scale, v_scale=v_scale, backend="reference"
    )
    # Verify exact FP8 quantization parity: Triton uses x * (1/scale) vs ref x / scale, so
    # every written element must match within <= 1 FP8 ULP (<= 1 raw E4M3FN code step; a wrong
    # per-head vs scalar scale would diverge by 10-80+ ULPs).
    def _fp8_code(t):
        u = t.view(torch.uint8)
        return torch.where(u == 0x80, torch.zeros_like(u), u).to(torch.int16)

    k_ulp_diff = (_fp8_code(kc_t) - _fp8_code(kc_r)).abs()
    v_ulp_diff = (_fp8_code(vc_t) - _fp8_code(vc_r)).abs()
    assert int(k_ulp_diff.max().item()) <= 1
    assert int(v_ulp_diff.max().item()) <= 1
    assert (k_ulp_diff == 0).float().mean().item() > 0.99
    assert (v_ulp_diff == 0).float().mean().item() > 0.99


@pytest.mark.gpu
def test_gpu_phase11_serving_attention_mixed_fp8_bf16_mla_and_seqlen_clamp():
    """Verify mixed FP8 kv_latent + BF16 k_rope MLA decode and seq_lens OOB clamping."""
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn unavailable")

    torch.manual_seed(1130)
    b, h, d_c, d_r = 2, 16, 128, 64
    block_size, blocks_per_seq = 16, 6
    num_blocks = b * blocks_per_seq

    q_nope = torch.randn(b, h, d_c, device="cuda", dtype=torch.bfloat16) * 0.25
    q_rope = torch.randn(b, h, d_r, device="cuda", dtype=torch.bfloat16) * 0.25
    kv_bf16 = torch.randn(num_blocks, block_size, d_c, device="cuda", dtype=torch.bfloat16) * 0.5
    kr_bf16 = torch.randn(num_blocks, block_size, d_r, device="cuda", dtype=torch.bfloat16) * 0.5

    kv_scale = (kv_bf16.float().abs().amax().clamp_min(1e-6) / 448.0).reshape(1).to(torch.float32)
    kv_fp8 = (kv_bf16.float() / kv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

    block_table = torch.arange(num_blocks, device="cuda", dtype=torch.int32).view(b, blocks_per_seq)
    seq_lens = torch.tensor([73, 96], device="cuda", dtype=torch.int32)

    out_t = ops.mla_paged_decode(
        q_nope, q_rope, kv_fp8, kr_bf16, block_table, seq_lens, kv_scale=kv_scale, backend="triton"
    )
    out_r = ops.mla_paged_decode(
        q_nope, q_rope, kv_fp8, kr_bf16, block_table, seq_lens, kv_scale=kv_scale, backend="reference"
    )
    _assert_close(out_t, out_r, "attention", torch.bfloat16)

    # GQA seq_lens clamping (out-of-range seq_lens > blocks_per_seq * block_size must not read OOB)
    h_q, h_kv, d = 16, 4, 64
    q_gqa = torch.randn(b, h_q, d, device="cuda", dtype=torch.float16) * 0.25
    kc = torch.randn(num_blocks, block_size, h_kv, d, device="cuda", dtype=torch.float16) * 0.25
    vc = torch.randn(num_blocks, block_size, h_kv, d, device="cuda", dtype=torch.float16) * 0.25
    huge_lens = torch.tensor([blocks_per_seq * block_size + 500, 999999], device="cuda", dtype=torch.int32)
    clamped_lens = torch.full((b,), blocks_per_seq * block_size, device="cuda", dtype=torch.int32)
    out_huge = ops.gqa_paged_decode(q_gqa, kc, vc, block_table, huge_lens, backend="triton")
    out_clamp = ops.gqa_paged_decode(q_gqa, kc, vc, block_table, clamped_lens, backend="triton")
    assert torch.isfinite(out_huge).all()
    assert torch.equal(out_huge, out_clamp)

    # Validation guards: h_q % h_kv != 0 and 4D q with N_q != 1
    with pytest.raises(ValueError):
        ops.gqa_paged_decode(
            torch.randn(b, 15, d, device="cuda", dtype=torch.float16),
            kc,
            vc,
            block_table,
            clamped_lens,
            backend="triton",
        )
    with pytest.raises(ValueError):
        ops.gqa_paged_decode(
            torch.randn(b, h_q, 2, d, device="cuda", dtype=torch.float16),
            kc,
            vc,
            block_table,
            clamped_lens,
            backend="triton",
        )


@pytest.mark.gpu
def test_gpu_phase11_fp8_emul_exhaustive_256_and_nan():
    """Exhaustively verify all 256 FP8 E4M3FN byte values (-0.0, NaN, subnormals, normals)."""
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn unavailable")

    import triton
    import triton.language as tl

    from triton_ops_lab.kernels.fp8_emul import fp8_e4m3fn_u8_to_fp16, fp32_to_fp8_e4m3fn_u8

    @triton.jit
    def _test_decode_all(InPtr, OutPtr):
        offs = tl.arange(0, 256)
        u = tl.load(InPtr + offs)
        y = fp8_e4m3fn_u8_to_fp16(u)
        tl.store(OutPtr + offs, y)

    @triton.jit
    def _test_encode(InPtr, OutPtr, N: tl.constexpr):
        offs = tl.arange(0, N)
        x = tl.load(InPtr + offs)
        u = fp32_to_fp8_e4m3fn_u8(x)
        tl.store(OutPtr + offs, u)

    all_u8 = torch.arange(256, device="cuda", dtype=torch.uint8)
    dec_tri = torch.empty(256, device="cuda", dtype=torch.float16)
    _test_decode_all[(1,)](all_u8, dec_tri)

    dec_ref = all_u8.view(torch.float8_e4m3fn).to(torch.float16)
    # 0x7F (+NaN) and 0xFF (-NaN) MUST decode to NaN (never +/-480.0!)
    assert torch.isnan(dec_tri[0x7F]) and torch.isnan(dec_tri[0xFF])
    # All 254 non-NaN values (including 0x80 = -0.0!) must match bit-for-bit in FP16!
    non_nan = torch.ones(256, device="cuda", dtype=torch.bool)
    non_nan[0x7F] = False
    non_nan[0xFF] = False
    assert torch.equal(dec_tri.view(torch.int16)[non_nan], dec_ref.view(torch.int16)[non_nan])
    # Explicitly verify -0.0 preservation (0x8000 == -32768 in int16)
    assert (int(dec_tri.view(torch.int16)[0x80].item()) & 0xFFFF) == 0x8000

    # Encode test: NaNs -> 0x7F/0xFF (NaN), +inf/-inf -> +/-448.0 (0x7E/0xFE), exact roundtrip on finites
    test_vals = torch.zeros(256, device="cuda", dtype=torch.float32)
    test_vals[:254] = dec_ref[non_nan].float()
    test_vals[254] = float("nan")
    test_vals[255] = float("-nan")
    enc_tri = torch.empty(256, device="cuda", dtype=torch.uint8)
    _test_encode[(1,)](test_vals, enc_tri, N=256)

    assert torch.equal(enc_tri[:254], all_u8[non_nan])
    assert (int(enc_tri[254].item()) & 0x7F) == 0x7F  # NaN
    assert (int(enc_tri[255].item()) & 0x7F) == 0x7F  # NaN


@pytest.mark.gpu
@pytest.mark.parametrize("m,e,top_k", [(1, 128, 8), (16, 16, 4)])
def test_gpu_phase11_moe_cuda_graph_zero_sync_and_nan_logits(m, e, top_k):
    """Prove full fused_moe_ffn captures & replays inside CUDA Graph (0 CPU sync) + NaN guard."""
    torch.manual_seed(1140 + m + e)
    d, inter = 256, 512
    x = torch.randn(m, d, device="cuda", dtype=torch.float16) * 0.25
    w_gu = torch.randn(e, d, 2 * inter, device="cuda", dtype=torch.float16) * (1.0 / math.sqrt(d))
    w_dn = torch.randn(e, inter, d, device="cuda", dtype=torch.float16) * (1.0 / math.sqrt(inter))
    router = torch.randn(m, e, device="cuda", dtype=torch.float16)

    # Warmup on a side stream before CUDA Graph capture (PyTorch CUDAGraph best practice)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        warm = ops.fused_moe_ffn(x, w_gu, w_dn, router, top_k, backend="triton")
    torch.cuda.current_stream().wait_stream(s)
    ref0 = ops.fused_moe_ffn(x, w_gu, w_dn, router, top_k, backend="reference")
    _assert_close(warm, ref0, "matmul", torch.float16)
    torch.cuda.synchronize()

    # Capture entire MoE FFN (gating + sort/binary-search align + GEMM1 + SwiGLU + GEMM2) into CUDA Graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = ops.fused_moe_ffn(x, w_gu, w_dn, router, top_k, backend="triton")

    # Mutate inputs in-place (changing routing decisions!) and replay graph
    x.copy_(torch.randn_like(x) * 0.25)
    router.copy_(torch.randn_like(router) * 2.0)
    g.replay()
    torch.cuda.synchronize()

    ref1 = ops.fused_moe_ffn(x, w_gu, w_dn, router, top_k, backend="reference")
    _assert_close(g_out, ref1, "matmul", torch.float16)

    # NaN router logits must never produce OOB expert IDs (>= E) or NaN weights
    nan_router = torch.randn(8, e, device="cuda", dtype=torch.float16)
    nan_router[0] = float("nan")
    nan_router[1, : e // 2] = float("nan")
    nan_router[2] = float("-inf")
    tw, tids = ops.moe_topk_gating(nan_router, top_k, use_sigmoid=False, renormalize=True, backend="triton")
    assert torch.isfinite(tw).all()
    assert (tids >= 0).all() and (tids < e).all()
    sorted_ids, _ = torch.sort(tids, dim=-1)
    assert (sorted_ids[:, 1:] > sorted_ids[:, :-1]).all()


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("v,top_k", [(152064, 100), (256000, 128)])
def test_gpu_phase11_sampling_large_vocab_qwen_gemma(dtype, v, top_k):
    """Verify Qwen2.5/3 (V=152K, top_k=100) and Gemma-2/3 (V=256K, top_k=128) succeed with exact nucleus."""
    torch.manual_seed(1150 + v)
    b = 2
    logits = torch.randn(b, v, device="cuda", dtype=dtype) * 2.0

    _, top_ids, in_nuc = references.top_k_top_p_probs(logits, top_k=top_k, top_p=0.9, temperature=0.8)
    for seed in (13, 37, 73):
        sampled = ops.fused_top_k_top_p_sample(
            logits, top_k=top_k, top_p=0.9, temperature=0.8, seed=seed, backend="triton"
        )
        for bi in range(b):
            valid_set = set(top_ids[bi][in_nuc[bi]].tolist())
            assert int(sampled[bi].item()) in valid_set


@pytest.mark.gpu
def test_gpu_phase11_sampling_pure_topp_greedy_nan_strided():
    """Verify pure Top-P, temp=0, NaN/+inf/-inf safety, and strided logits[:, -1, :] zero-copy."""
    torch.manual_seed(1155)
    b, seq, v = 4, 5, 32000
    logits_3d = torch.randn(b, seq, v, device="cuda", dtype=torch.float16) * 2.0
    strided = logits_3d[:, -1, :]
    assert not strided.is_contiguous() and strided.stride(-1) == 1

    # 1. Strided zero-copy parity
    arg_s = ops.fused_argmax_logits(strided, backend="triton")
    arg_c = ops.fused_argmax_logits(strided.contiguous(), backend="reference")
    assert torch.equal(arg_s, arg_c)

    # 2. temperature=0.0 greedy shortcut
    greedy = ops.fused_top_k_top_p_sample(strided, top_k=50, top_p=0.9, temperature=0.0, backend="triton")
    assert torch.equal(greedy, arg_c)

    # 3. Pure Top-P (top_k=None, top_k=-1) and top_k > 128
    for tk in (None, -1, 256):
        _, top_ids, in_nuc = references.top_k_top_p_probs(strided, top_k=tk, top_p=0.9, temperature=0.85)
        sampled = ops.fused_top_k_top_p_sample(
            strided, top_k=tk, top_p=0.9, temperature=0.85, seed=99, backend="triton"
        )
        for bi in range(b):
            valid_set = set(top_ids[bi][in_nuc[bi]].tolist())
            assert int(sampled[bi].item()) in valid_set

    # 4. Pathological NaN / +inf / -inf rows (must never emit OOB token V or crash)
    edge = torch.full((4, 4096), float("-inf"), device="cuda", dtype=torch.float16)
    edge[0] = float("nan")
    edge[1, 100] = float("nan")
    edge[1, 2500] = 6.0
    edge[2, 3333] = float("inf")
    # row 3 stays all -inf

    e_arg = ops.fused_argmax_logits(edge, backend="triton")
    assert e_arg.tolist() == [0, 2500, 3333, 0]

    for tk in (50, None):
        e_samp = ops.fused_top_k_top_p_sample(
            edge, top_k=tk, top_p=0.9, temperature=1.0, seed=17, backend="triton"
        )
        assert (e_samp >= 0).all() and (e_samp < 4096).all()
        assert int(e_samp[1].item()) == 2500
        assert int(e_samp[2].item()) == 3333


@pytest.mark.gpu
def test_gpu_phase11_swiglu_packed_large_m_gt_65535():
    """Exact reproducer for CUDA gridDim.y <= 65535 crash on 128K-context swiglu_packed."""
    torch.manual_seed(1160)
    m, d = 70000, 256
    gu = torch.randn(m, 2 * d, device="cuda", dtype=torch.float16) * 0.5
    out = ops.swiglu_packed(gu, backend="triton")
    ref = ops.swiglu_packed(gu, backend="reference")
    _assert_close(out, ref, "swiglu", torch.float16)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n", [1, 64])
def test_gpu_phase11_qk_norm_rope_weight_offset_gemma3(dtype, n):
    """Verify Gemma-3 zero-centered (1.0 + weight) QK-RMSNorm + RoPE + KV Cache kernel."""
    torch.manual_seed(1170 + n)
    b, h_q, h_kv, d, pos = 2, 16, 4, 128, 29
    q = torch.randn(b, h_q, n, d, device="cuda", dtype=dtype) * 0.5
    k = torch.randn(b, h_kv, n, d, device="cuda", dtype=dtype) * 0.5
    v = torch.randn(b, h_kv, n, d, device="cuda", dtype=dtype) * 0.5
    qw = torch.randn(d, device="cuda", dtype=dtype) * 0.15
    kw = torch.randn(d, device="cuda", dtype=dtype) * 0.15

    from triton_ops_lab.kernels.rope import build_rope_cache

    cos, sin = build_rope_cache(pos + n + 8, d, device="cuda", dtype=torch.float32)
    kc_t = torch.zeros(b, h_kv, pos + n + 8, d, device="cuda", dtype=dtype)
    vc_t = torch.zeros_like(kc_t)
    kc_r = torch.zeros_like(kc_t)
    vc_r = torch.zeros_like(kc_t)

    q_t = ops.qk_norm_rope_and_cache(
        q, k, v, qw, kw, kc_t, vc_t, cos, sin, pos, eps=1e-6, weight_offset=1.0, backend="triton"
    )
    q_r = ops.qk_norm_rope_and_cache(
        q, k, v, qw, kw, kc_r, vc_r, cos, sin, pos, eps=1e-6, weight_offset=1.0, backend="reference"
    )
    _assert_close(q_t, q_r, "layernorm", dtype)
    _assert_close(kc_t, kc_r, "layernorm", dtype)
    assert torch.equal(vc_t, vc_r)


@pytest.mark.gpu
def test_gpu_phase11_multistream_scratch_isolation():
    """Verify concurrent CUDA streams running Split-KV GQA & Split-K GEMV never corrupt scratch."""
    torch.manual_seed(1180)
    # 1. Two independent GEMV workloads (Split-K scratch buffer)
    a1 = torch.randn(1, 4096, device="cuda", dtype=torch.float16) * 0.1
    b1 = torch.randn(4096, 2048, device="cuda", dtype=torch.float16) * 0.1
    a2 = torch.randn(1, 4096, device="cuda", dtype=torch.float16) * 0.1 - 0.3
    b2 = torch.randn(4096, 2048, device="cuda", dtype=torch.float16) * 0.1 + 0.2

    # 2. Two independent GQA Paged Decode workloads (Split-KV scratch buffer)
    bsz, h_q, h_kv, d, blk_sz, n_blks = 2, 16, 4, 64, 16, 64
    q1 = torch.randn(bsz, h_q, d, device="cuda", dtype=torch.float16) * 0.2
    kc1 = torch.randn(n_blks, blk_sz, h_kv, d, device="cuda", dtype=torch.float16) * 0.2
    vc1 = torch.randn(n_blks, blk_sz, h_kv, d, device="cuda", dtype=torch.float16) * 0.2
    q2 = torch.randn(bsz, h_q, d, device="cuda", dtype=torch.float16) * 0.2 + 0.5
    kc2 = torch.randn(n_blks, blk_sz, h_kv, d, device="cuda", dtype=torch.float16) * 0.2 - 0.5
    vc2 = torch.randn(n_blks, blk_sz, h_kv, d, device="cuda", dtype=torch.float16) * 0.2 + 0.3
    bt = torch.arange(n_blks, device="cuda", dtype=torch.int32).view(bsz, n_blks // bsz)
    sl = torch.full((bsz,), (n_blks // bsz) * blk_sz, device="cuda", dtype=torch.int32)

    ref_g1 = ops.gemv(a1, b1, split_k=8, backend="reference")
    ref_g2 = ops.gemv(a2, b2, split_k=8, backend="reference")
    ref_a1 = ops.gqa_paged_decode(q1, kc1, vc1, bt, sl, split_kv=8, backend="reference")
    ref_a2 = ops.gqa_paged_decode(q2, kc2, vc2, bt, sl, split_kv=8, backend="reference")

    # Warmup on default stream before concurrent stress
    _ = ops.gemv(a1, b1, split_k=8, backend="triton")
    _ = ops.gqa_paged_decode(q1, kc1, vc1, bt, sl, split_kv=8, backend="triton")
    torch.cuda.synchronize()

    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    outs_1 = []
    outs_2 = []
    for _ in range(16):
        with torch.cuda.stream(s1):
            g1 = ops.gemv(a1, b1, split_k=8, backend="triton")
            o1 = ops.gqa_paged_decode(q1, kc1, vc1, bt, sl, split_kv=8, backend="triton")
            outs_1.append((g1, o1))
        with torch.cuda.stream(s2):
            g2 = ops.gemv(a2, b2, split_k=8, backend="triton")
            o2 = ops.gqa_paged_decode(q2, kc2, vc2, bt, sl, split_kv=8, backend="triton")
            outs_2.append((g2, o2))
    s1.synchronize()
    s2.synchronize()

    for g1, o1 in outs_1:
        _assert_close(g1, ref_g1, "matmul", torch.float16)
        _assert_close(o1, ref_a1, "attention", torch.float16)
    for g2, o2 in outs_2:
        _assert_close(g2, ref_g2, "matmul", torch.float16)
        _assert_close(o2, ref_a2, "attention", torch.float16)


@pytest.mark.gpu
def test_gpu_phase11_cpp_launcher_safety_and_cudagraph_eviction():
    """Verify fast_dispatch dtype guard, arity guard, int32 range guard, and CUDA Graph eviction safety."""
    if not cpp_launcher.is_available():
        pytest.skip("C++ CUBIN launcher unavailable")
    import triton
    import triton.language as tl

    @triton.jit
    def _scale_kernel(X, Out, N, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        val = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Out + offs, val * 2.0, mask=mask)

    # 1. Mixed-dtype safety even when caller reuses an IDENTICAL op_key!
    x_f16 = torch.randn(256, device="cuda", dtype=torch.float16)
    o_f16 = torch.empty_like(x_f16)
    x_bf16 = torch.randn(256, device="cuda", dtype=torch.bfloat16)
    o_bf16 = torch.empty_like(x_bf16)

    shared_key = ("phase11_shared_dtype_test", 256)
    assert cpp_launcher.fast_launch_cubin(
        shared_key, _scale_kernel, (1,), (x_f16, o_f16, 256, 256), num_warps=4, num_stages=2
    )
    assert torch.allclose(o_f16, x_f16 * 2.0, atol=1e-3, rtol=1e-3)

    # Now launch bfloat16 under the EXACT SAME op_key -> C++ fast_dispatch must detect dtype mismatch
    # and dispatch the secondary bfloat16 CUBIN instead of corrupting BF16 memory as FP16!
    assert cpp_launcher.fast_launch_cubin(
        shared_key, _scale_kernel, (1,), (x_bf16, o_bf16, 256, 256), num_warps=4, num_stages=2
    )
    assert torch.allclose(o_bf16, x_bf16 * 2.0, atol=1e-2, rtol=1e-2)

    # 2. Direct C++ fast_dispatch arity mismatch, dtype mismatch, and int32 overflow rejection
    dev_idx = cpp_launcher._resolve_device_index(x_f16.device)
    entry = cpp_launcher._FAST_CUBIN_CACHE.get((shared_key, dev_idx, 4, 2, None))
    assert entry is not None
    ck = entry["cpp_kernel"]
    stream_ptr = cpp_launcher.current_cuda_stream_ptr(dev_idx)
    # Wrong tuple arity must return False cleanly (never segfault!)
    assert ck.fast_dispatch(1, 1, 1, (x_f16, o_f16), stream_ptr) is False
    # Wrong tensor dtype must return False cleanly
    assert ck.fast_dispatch(1, 1, 1, (x_bf16, o_bf16, 256, 256), stream_ptr) is False
    # 32-bit integer overflow (> 2^32-1) must return False cleanly regardless of .s32/.u32 PTX type
    assert ck.fast_dispatch(1, 1, 1, (x_f16, o_f16, (1 << 32) + 16, 256), stream_ptr) is False

    # 3. CUDA Graph replay MUST survive clear_fast_cubin_cache(unload_modules=False) (no CUmodule UAF!)
    x_rms = torch.randn(32, 256, device="cuda", dtype=torch.float16)
    w_rms = torch.randn(256, device="cuda", dtype=torch.float16)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = ops.rmsnorm(x_rms, w_rms, backend="triton")
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_g = ops.rmsnorm(x_rms, w_rms, backend="triton")

    # Evict/clear fast CUBIN cache while the CUDA Graph is still alive!
    cpp_launcher.clear_fast_cubin_cache(unload_modules=False)
    x_rms.copy_(torch.randn_like(x_rms))
    g.replay()
    torch.cuda.synchronize()

    y_ref = ops.rmsnorm(x_rms, w_rms, backend="reference")
    _assert_close(y_g, y_ref, "layernorm", torch.float16)
