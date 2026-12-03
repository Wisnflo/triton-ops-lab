"""Phase 4 unit and GPU tests: Triton 3.7-3.9 ABI, C++ CUBIN Launcher, Backward, GQA, MLA."""

from pathlib import Path
import struct
import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from triton_ops_lab import (
    attention_backward,
    gqa_attention,
    matmul_backward,
    mla_attention,
    ops,
    references,
    triton_ops,
    validation,
)
from triton_ops_lab.kernels import cpp_launcher, launch


def test_triton_version_tuple_and_approx_fdiv():
    assert launch.triton_version_tuple("3.4.0") == (3, 4, 0)
    assert launch.triton_version_tuple("3.7.1") == (3, 7, 1)
    assert launch.triton_version_tuple("3.8.0+gitabcdef") == (3, 8, 0)
    assert launch.triton_version_tuple("3.9.0a1") == (3, 9, 0)
    assert launch.triton_version_tuple("invalid") == (0, 0, 0)
    assert isinstance(launch.has_approx_fdiv(), bool)


def test_extract_cubin_metadata_dual_abi():
    ptx_sample = """
    .visible .entry _demo_kernel(
        .param .u64 _demo_kernel_param_0,
        .param .u64 _demo_kernel_param_1,
        .param .u32 _demo_kernel_param_2
    )
    """
    compiled_340 = types.SimpleNamespace(
        asm={"cubin": b"ELF_DEMO", "ptx": ptx_sample},
        metadata=types.SimpleNamespace(
            name="_demo_kernel",
            num_warps=4,
            shared=4096,
            num_ctas=1,
            global_scratch_size=0,
            profile_scratch_size=0,
        ),
    )
    meta = launch.extract_cubin_metadata(compiled_340)
    assert meta["cubin"] == b"ELF_DEMO"
    assert meta["name"] == "_demo_kernel"
    assert meta["num_warps"] == 4
    assert meta["shared"] == 4096

    # Triton 3.9+ dict-style metadata without explicit name -> fallback to PTX entry name.
    compiled_390 = types.SimpleNamespace(
        asm={"cubin": b"ELF_39", "ptx": ptx_sample},
        metadata={"num_warps": 8, "shared": 8192, "global_scratch_size": 128},
    )
    meta2 = launch.extract_cubin_metadata(compiled_390)
    assert meta2["name"] == "_demo_kernel"
    assert meta2["num_warps"] == 8
    assert meta2["global_scratch_size"] == 128


def test_cpp_launcher_ptx_param_parsing_and_slots():
    ptx = """
    .visible .entry _softmax_kernel(
        .param .u64 _softmax_kernel_param_0,
        .param .u64 _softmax_kernel_param_1,
        .param .u32 _softmax_kernel_param_2,
        .param .f32 _softmax_kernel_param_3,
        .param .u64 _softmax_kernel_param_4
    )
    """
    name, params = cpp_launcher.parse_ptx_entry_params(ptx)
    assert name == "_softmax_kernel"
    assert params == ["u64", "u64", "u32", "f32", "u64"]

    x = torch.randn(4, 8)
    out = torch.empty_like(x)
    jit_fn = types.SimpleNamespace(arg_names=["X", "Out", "M", "Scale", "BLOCK_C"])
    compiled = types.SimpleNamespace(
        asm={"cubin": b"CUBIN", "ptx": ptx},
        metadata={"name": "_softmax_kernel", "num_warps": 4, "shared": 0},
        src=types.SimpleNamespace(
            signature={0: "*fp32", 1: "*fp32", 2: "i32", 3: "fp32", 4: "constexpr"},
            constants={},
        ),
    )
    spec = cpp_launcher.build_arg_spec(jit_fn, compiled, (x, out, 4, 1.5, 16), out_index=1)
    assert spec["func_name"] == "_softmax_kernel"
    assert spec["out_slot"] == 1
    assert spec["runtime_indices"] == (0, 1, 2, 3)
    # 4 runtime args + 1 trailing global_scratch u64 param = 5 * 8 = 40 bytes.
    assert len(spec["arg_slots_bytes"]) == 40
    unpacked_x = struct.unpack_from("<Q", spec["arg_slots_bytes"], 0)[0]
    unpacked_out = struct.unpack_from("<Q", spec["arg_slots_bytes"], 8)[0]
    unpacked_m = struct.unpack_from("<I", spec["arg_slots_bytes"], 16)[0]
    unpacked_scale = struct.unpack_from("<f", spec["arg_slots_bytes"], 24)[0]
    unpacked_scratch = struct.unpack_from("<Q", spec["arg_slots_bytes"], 32)[0]
    assert unpacked_x == x.data_ptr()
    assert unpacked_out == out.data_ptr()
    assert unpacked_m == 4
    assert abs(unpacked_scale - 1.5) < 1e-6
    assert unpacked_scratch == 0


def test_cpp_launcher_graceful_skip_without_cuda():
    if not torch.cuda.is_available():
        assert cpp_launcher.is_available() is False
        with pytest.raises(cpp_launcher.CppLauncherUnavailable):
            cpp_launcher.ensure_extension()


def test_envs_triton39_isolation():
    root = Path(__file__).resolve().parents[1]
    env_pyproject = root / "envs" / "triton39" / "pyproject.toml"
    env_reqs = root / "envs" / "triton39" / "requirements-cuda.txt"
    root_pyproject = root / "pyproject.toml"
    assert env_pyproject.is_file()
    assert env_reqs.is_file()
    assert "triton>=3.7.0,<4.0" in env_pyproject.read_text()
    assert "triton>=3.7.0,<4.0" in env_reqs.read_text()
    # Root baseline must stay locked to torch==2.8.0 (Triton 3.4.0).
    assert 'torch==2.8.0' in root_pyproject.read_text()


def test_validation_existing_gates_unchanged():
    # Sealed Phase 1-3.5 gates must never be relaxed.
    assert validation.TOLERANCES["float64"]["default"] == (1e-9, 1e-8)
    assert validation.TOLERANCES["float32"]["default"] == (2e-5, 2e-4)
    assert validation.TOLERANCES["float32"]["transformer"] == (1e-4, 5e-4)
    assert validation.TOLERANCES["float16"]["default"] == (2e-2, 2e-2)
    assert validation.TOLERANCES["float16"]["softmax"] == (2e-3, 1e-2)
    assert validation.TOLERANCES["float16"]["attention"] == (8e-3, 2e-2)
    assert validation.TOLERANCES["bfloat16"]["default"] == (8e-2, 5e-2)
    assert validation.TOLERANCES["bfloat16"]["softmax"] == (8e-3, 3e-2)
    assert validation.TOLERANCES["bfloat16"]["attention"] == (4e-2, 5e-2)
    # Phase 4 new op keys must be present.
    for dt in ("float32", "float16", "bfloat16"):
        for op in ("matmul_bwd", "attention_bwd", "gqa", "mla"):
            assert op in validation.TOLERANCES[dt]


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("activation", [None, "gelu"])
def test_matmul_backward_cpu_reference_vs_autograd(with_bias, activation):
    torch.manual_seed(42)
    a = torch.randn(19, 23, dtype=torch.float64, requires_grad=True)
    b = torch.randn(23, 17, dtype=torch.float64, requires_grad=True)
    bias = torch.randn(17, dtype=torch.float64, requires_grad=True) if with_bias else None
    grad_out = torch.randn(19, 17, dtype=torch.float64)

    y = a @ b
    if bias is not None:
        y = y + bias
    if activation == "gelu":
        y = torch.nn.functional.gelu(y, approximate="tanh")
    inputs = (a, b, bias) if with_bias else (a, b)
    expected_grads = torch.autograd.grad(y, inputs, grad_out)

    da, db, dbias = matmul_backward(
        grad_out.detach(),
        a.detach(),
        b.detach(),
        bias=bias.detach() if with_bias else None,
        activation=activation,
        backend="reference",
    )
    assert validation.compare(da, expected_grads[0], "default", "float64")["passed"]
    assert validation.compare(db, expected_grads[1], "default", "float64")["passed"]
    if with_bias:
        assert validation.compare(dbias, expected_grads[2], "default", "float64")["passed"]
    else:
        assert dbias is None


@pytest.mark.parametrize("causal", [False, True])
def test_attention_backward_cpu_reference_vs_autograd(causal):
    torch.manual_seed(43)
    q = torch.randn(1, 2, 19, 32, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 2, 19, 32, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 2, 19, 32, dtype=torch.float64, requires_grad=True)
    grad_out = torch.randn_like(q)

    out = references.attention_explicit(q, k, v, causal=causal)
    eq, ek, ev = torch.autograd.grad(out, (q, k, v), grad_out)

    dq, dk, dv = attention_backward(
        grad_out.detach(), q.detach(), k.detach(), v.detach(), causal=causal, backend="reference"
    )
    assert validation.compare(dq, eq, "default", "float64")["passed"]
    assert validation.compare(dk, ek, "default", "float64")["passed"]
    assert validation.compare(dv, ev, "default", "float64")["passed"]


@pytest.mark.parametrize("h_kv", [1, 2])
@pytest.mark.parametrize("causal", [False, True])
def test_gqa_attention_cpu_reference_and_strided(h_kv, causal):
    torch.manual_seed(44)
    # Strided BNHD -> transpose(1,2) -> BHND views
    q = torch.randn(2, 19, 8, 32, dtype=torch.float32).transpose(1, 2)
    k = torch.randn(2, 19, h_kv, 32, dtype=torch.float32).transpose(1, 2)
    v = torch.randn(2, 19, h_kv, 32, dtype=torch.float32).transpose(1, 2)
    assert not q.is_contiguous() and q.stride(-1) == 1

    ref = gqa_attention(q, k, v, causal=causal, backend="reference")
    eager = gqa_attention(q, k, v, causal=causal, backend="torch")
    assert validation.compare(eager, ref, "gqa", "float32")["passed"]

    # Decode shape N_q=1, N_kv=37
    q_dec = torch.randn(1, 8, 1, 32, dtype=torch.float32)
    k_dec = torch.randn(1, h_kv, 37, 32, dtype=torch.float32)
    v_dec = torch.randn(1, h_kv, 37, 32, dtype=torch.float32)
    ref_dec = gqa_attention(q_dec, k_dec, v_dec, causal=causal, backend="reference")
    eager_dec = gqa_attention(q_dec, k_dec, v_dec, causal=causal, backend="torch")
    assert validation.compare(eager_dec, ref_dec, "gqa", "float32")["passed"]


@pytest.mark.parametrize("causal", [False, True])
def test_mla_attention_cpu_reference_and_strided(causal):
    torch.manual_seed(45)
    # Strided BNHD views for q_nope and q_rope
    q_nope = torch.randn(2, 17, 4, 64, dtype=torch.float64).transpose(1, 2)
    q_rope = torch.randn(2, 17, 4, 32, dtype=torch.float64).transpose(1, 2)
    kv_latent = torch.randn(2, 17, 64, dtype=torch.float64)
    k_rope = torch.randn(2, 17, 32, dtype=torch.float64)
    assert not q_nope.is_contiguous() and q_nope.stride(-1) == 1

    out = mla_attention(q_nope, q_rope, kv_latent, k_rope, causal=causal, backend="reference")
    assert out.shape == (2, 4, 17, 64)
    assert torch.isfinite(out).all()

    # Decode shape N_q=1, N_kv=37
    qn_dec = torch.randn(1, 4, 1, 64, dtype=torch.float64)
    qr_dec = torch.randn(1, 4, 1, 32, dtype=torch.float64)
    kv_dec = torch.randn(1, 37, 64, dtype=torch.float64)
    kr_dec = torch.randn(1, 37, 32, dtype=torch.float64)
    out_dec = mla_attention(qn_dec, qr_dec, kv_dec, kr_dec, causal=causal, backend="torch")
    assert out_dec.shape == (1, 4, 1, 64)
    assert torch.isfinite(out_dec).all()


def test_triton_ops_phase4_fake_tensors_and_autograd_schema():
    assert "triton_ops_lab::attention_lse" in triton_ops.REGISTERED_OPS
    assert "triton_ops_lab::gqa_attention" in triton_ops.REGISTERED_OPS
    assert "triton_ops_lab::mla_attention" in triton_ops.REGISTERED_OPS

    with FakeTensorMode():
        q = torch.empty((1, 8, 33, 64), dtype=torch.float16)
        k_gqa = torch.empty((1, 2, 33, 64), dtype=torch.float16)
        v_gqa = torch.empty((1, 2, 33, 64), dtype=torch.float16)
        out_gqa = torch.ops.triton_ops_lab.gqa_attention(q, k_gqa, v_gqa, True)
        assert out_gqa.shape == (1, 8, 33, 64)

        q_n = torch.empty((1, 4, 19, 128), dtype=torch.float16)
        q_r = torch.empty((1, 4, 19, 32), dtype=torch.float16)
        kv_l = torch.empty((1, 37, 128), dtype=torch.float16)
        k_r = torch.empty((1, 37, 32), dtype=torch.float16)
        out_mla = torch.ops.triton_ops_lab.mla_attention(q_n, q_r, kv_l, k_r, True)
        assert out_mla.shape == (1, 4, 19, 128)

        out_lse, lse = torch.ops.triton_ops_lab.attention_lse(q, q, q, True)
        assert out_lse.shape == (1, 8, 33, 64)
        assert lse.shape == (1, 8, 33)
        assert lse.dtype == torch.float32


# ---------------------------------------------------------------------------
# GPU Tests (Linux NVIDIA CUDA CC >= 8.0)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cpp_launcher_softmax_attention_and_tinytransformer_gpu(dtype):
    ops.require_cuda()
    if not cpp_launcher.is_available():
        pytest.skip("C++ CUBIN launcher unavailable on this host")
    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(101)

    # 1. Softmax
    x = torch.randn((64, 37), device="cuda", dtype=dtype)
    ref_s = references.softmax(x.float()).to(dtype)
    fn_s = cpp_launcher.prepare_softmax_cpp(x)
    assert validation.compare(fn_s(), ref_s, "softmax", dtype_name)["passed"]

    # 2. Attention
    q = torch.randn((1, 2, 65, 32), device="cuda", dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    ref_a = references.attention(q.float(), k.float(), v.float(), causal=True).to(dtype)
    fn_a = cpp_launcher.prepare_attention_cpp(q, k, v, causal=True)
    assert validation.compare(fn_a(), ref_a, "attention", dtype_name)["passed"]

    # 3. TinyTransformer 5-kernel CubinSequence
    from triton_ops_lab.models import TinyTransformer

    model = TinyTransformer(width=64, heads=2).to(device="cuda", dtype=dtype).eval()
    inp = torch.randn((1, 127, 64), device="cuda", dtype=dtype)
    ref_t = model(inp, backend="torch")
    fn_t = cpp_launcher.prepare_tiny_transformer_cpp(model, inp, fused_ln_mm=True)
    assert fn_t.kernel_count == 5
    assert validation.compare(fn_t(), ref_t, "transformer", dtype_name)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("activation", [None, "gelu"])
def test_matmul_backward_triton_and_autograd_gpu(dtype, activation):
    ops.require_cuda()
    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(102)
    a = torch.randn((67, 64), device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn((64, 96), device="cuda", dtype=dtype, requires_grad=True)
    bias = torch.randn((96,), device="cuda", dtype=dtype, requires_grad=True)
    grad_out = torch.randn((67, 96), device="cuda", dtype=dtype)

    # FP32 Oracle
    ref_da, ref_db, ref_dbias = references.matmul_backward(
        grad_out.float(), a.detach().float(), b.detach().float(), bias.detach().float(), activation
    )

    # Autograd via torch.library.register_autograd
    y = torch.ops.triton_ops_lab.matmul(a, b, bias, None, activation or "")
    da, db, dbias = torch.autograd.grad(y, (a, b, bias), grad_out)
    assert validation.compare(da, ref_da.to(dtype), "matmul_bwd", dtype_name)["passed"]
    assert validation.compare(db, ref_db.to(dtype), "matmul_bwd", dtype_name)["passed"]
    assert validation.compare(dbias, ref_dbias.to(dtype), "matmul_bwd", dtype_name)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_attention_backward_triton_and_autograd_gpu(dtype, causal):
    ops.require_cuda()
    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(103)
    q = torch.randn((1, 2, 65, 32), device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn((1, 2, 65, 32), device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn((1, 2, 65, 32), device="cuda", dtype=dtype, requires_grad=True)
    grad_out = torch.randn_like(q)

    ref_dq, ref_dk, ref_dv = references.attention_backward(
        grad_out.float(), q.detach().float(), k.detach().float(), v.detach().float(), causal=causal
    )

    out, _lse = torch.ops.triton_ops_lab.attention_lse(q, k, v, causal)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
    assert validation.compare(dq, ref_dq.to(dtype), "attention_bwd", dtype_name)["passed"]
    assert validation.compare(dk, ref_dk.to(dtype), "attention_bwd", dtype_name)["passed"]
    assert validation.compare(dv, ref_dv.to(dtype), "attention_bwd", dtype_name)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_gqa_attention_triton_and_prepared_gpu(dtype, causal):
    ops.require_cuda()
    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(104)
    # Strided BNHD -> transpose(1,2) -> BHND views
    q = torch.randn((1, 65, 8, 64), device="cuda", dtype=dtype).transpose(1, 2)
    k = torch.randn((1, 65, 2, 64), device="cuda", dtype=dtype).transpose(1, 2)
    v = torch.randn((1, 65, 2, 64), device="cuda", dtype=dtype).transpose(1, 2)
    ref = references.gqa_attention(q.float(), k.float(), v.float(), causal=causal).to(dtype)
    out = ops.gqa_attention(q, k, v, causal=causal, backend="triton")
    assert validation.compare(out, ref, "gqa", dtype_name)["passed"]

    fn = ops.prepare_gqa_attention(q, k, v, causal=causal)
    assert validation.compare(fn(), ref, "gqa", dtype_name)["passed"]

    # Decode N_q=1, N_kv=129
    q_d = torch.randn((1, 8, 1, 64), device="cuda", dtype=dtype)
    k_d = torch.randn((1, 2, 129, 64), device="cuda", dtype=dtype)
    v_d = torch.randn((1, 2, 129, 64), device="cuda", dtype=dtype)
    ref_d = references.gqa_attention(q_d.float(), k_d.float(), v_d.float(), causal=causal).to(dtype)
    assert validation.compare(
        ops.gqa_attention(q_d, k_d, v_d, causal=causal, backend="triton"), ref_d, "gqa", dtype_name
    )["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_mla_attention_triton_and_prepared_gpu(dtype, causal):
    ops.require_cuda()
    dtype_name = str(dtype).removeprefix("torch.")
    torch.manual_seed(105)
    q_nope = torch.randn((1, 65, 4, 64), device="cuda", dtype=dtype).transpose(1, 2)
    q_rope = torch.randn((1, 65, 4, 32), device="cuda", dtype=dtype).transpose(1, 2)
    kv_latent = torch.randn((1, 65, 64), device="cuda", dtype=dtype)
    k_rope = torch.randn((1, 65, 32), device="cuda", dtype=dtype)
    ref = references.mla_attention(
        q_nope.float(), q_rope.float(), kv_latent.float(), k_rope.float(), causal=causal
    ).to(dtype)

    out = ops.mla_attention(q_nope, q_rope, kv_latent, k_rope, causal=causal, backend="triton")
    assert validation.compare(out, ref, "mla", dtype_name)["passed"]

    fn = ops.prepare_mla_attention(q_nope, q_rope, kv_latent, k_rope, causal=causal)
    assert validation.compare(fn(), ref, "mla", dtype_name)["passed"]

    # Decode N_q=1, N_kv=129
    qn_d = torch.randn((1, 4, 1, 64), device="cuda", dtype=dtype)
    qr_d = torch.randn((1, 4, 1, 32), device="cuda", dtype=dtype)
    kv_d = torch.randn((1, 129, 64), device="cuda", dtype=dtype)
    kr_d = torch.randn((1, 129, 32), device="cuda", dtype=dtype)
    ref_d = references.mla_attention(
        qn_d.float(), qr_d.float(), kv_d.float(), kr_d.float(), causal=causal
    ).to(dtype)
    assert validation.compare(
        ops.mla_attention(qn_d, qr_d, kv_d, kr_d, causal=causal, backend="triton"),
        ref_d,
        "mla",
        dtype_name,
    )["passed"]
