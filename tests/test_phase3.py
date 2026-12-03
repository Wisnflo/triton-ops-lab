"""Phase 3 tests: Strided Attention, LayerNorm/Residual fusion, TinyTransformer/TinyCNN prepared, triton_op, policy-v2."""

import hashlib
import json
import sys

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from triton_ops_lab import (
    attention,
    layernorm,
    matmul,
    prepare_layernorm,
    prepare_residual_layernorm,
    prepare_tiny_cnn,
    prepare_tiny_transformer,
    residual_layernorm,
)
from triton_ops_lab.artifacts import project_root
from triton_ops_lab.benchmarks.cases import applicable, make_callable, make_inputs, oracle
from triton_ops_lab.benchmarks.selection import candidates_for_arch
from triton_ops_lab.models import TinyCNN, TinyTransformer
from triton_ops_lab.ops import UnsupportedBackend
from triton_ops_lab.policy import FrozenPolicy, features
from triton_ops_lab.policy_v2 import (
    ARCH_PROFILES,
    POLICY_V2_SCHEMA,
    FrozenPolicyV2,
    detect_arch,
    prune_candidates,
)
from triton_ops_lab.references import attention_explicit
from triton_ops_lab.validation import compare


# ---------------------------------------------------------------------------
# CPU / Contract / Reference / Schema Unit Tests (always run locally)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("backend", ["torch", "reference"])
def test_phase3_strided_attention_and_bnhd_out_cpu(causal, backend):
    torch.manual_seed(0)
    b, n, h, d = 2, 19, 2, 32
    qkv = torch.randn(b, n, 3, h, d, dtype=torch.float32)
    q = qkv[:, :, 0].transpose(1, 2)
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)
    assert not q.is_contiguous() and q.stride(-1) == 1

    out_bnhd = torch.empty((b, n, h, d), dtype=torch.float32)
    out_view = out_bnhd.transpose(1, 2)
    res = attention(q, k, v, causal=causal, backend=backend, out=out_view)
    assert res is out_view
    expected = attention_explicit(q.double(), k.double(), v.double(), causal=causal)
    assert compare(out_view, expected, "attention", "float32")["passed"]


def test_phase3_strided_attention_rejects_nonunit_last_stride():
    q = torch.randn(1, 2, 8, 64)[..., ::2]
    assert q.shape == (1, 2, 8, 32) and q.stride(-1) == 2
    with pytest.raises(ValueError, match="stride\\(-1\\) == 1"):
        attention(q, q, q, backend="torch")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("affine", [False, True])
def test_phase3_layernorm_and_residual_layernorm_reference(dtype, affine):
    torch.manual_seed(1)
    x = torch.randn(2, 17, 64, dtype=dtype)
    r = torch.randn(2, 17, 64, dtype=dtype)
    w = torch.randn(64, dtype=dtype) if affine else None
    b = torch.randn(64, dtype=dtype) if affine else None

    y_ref = layernorm(x, w, b, eps=1e-5, backend="reference")
    y_torch = layernorm(x, w, b, eps=1e-5, backend="torch")
    assert compare(y_ref, y_torch, "default")["passed"]

    ry_ref, rh_ref = residual_layernorm(x, r, w, b, eps=1e-5, backend="reference")
    ry_torch, rh_torch = residual_layernorm(x, r, w, b, eps=1e-5, backend="torch")
    assert compare(rh_ref, rh_torch, "default")["passed"]
    assert compare(ry_ref, ry_torch, "default")["passed"]


def test_phase3_layernorm_validation():
    x = torch.randn(4, 32)
    with pytest.raises(ValueError, match=">=2D"):
        layernorm(torch.randn(32))
    with pytest.raises(ValueError, match="positive float"):
        layernorm(x, eps=0.0)
    with pytest.raises(ValueError, match="match x shape"):
        residual_layernorm(x, torch.randn(4, 16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("epilogue", [False, True])
def test_phase3_matmul_residual_reference(dtype, epilogue):
    torch.manual_seed(2)
    a = torch.randn(19, 33, dtype=dtype)
    b = torch.randn(33, 25, dtype=dtype)
    bias = torch.randn(25, dtype=dtype) if epilogue else None
    res = torch.randn(19, 25, dtype=dtype)
    actual = matmul(
        a,
        b,
        bias,
        activation="gelu" if epilogue else None,
        residual=res,
        backend="reference",
    )
    expected = a.double() @ b.double()
    if epilogue:
        expected = F.gelu(expected + bias.double(), approximate="tanh")
    expected = expected + res.double()
    assert compare(actual, expected, "matmul")["passed"]
    assert compare(
        matmul(
            a,
            b,
            bias,
            activation="gelu" if epilogue else None,
            residual=res,
            backend="torch",
        ),
        expected,
        "matmul",
    )["passed"]
    with pytest.raises(ValueError, match="residual must be a contiguous"):
        matmul(a, b, residual=torch.randn(19, 10, dtype=dtype))


def test_phase3_prepare_helpers_have_no_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(UnsupportedBackend, match="no CPU fallback"):
        prepare_layernorm(torch.randn(4, 64))
    with pytest.raises(UnsupportedBackend, match="no CPU fallback"):
        prepare_residual_layernorm(torch.randn(4, 64), torch.randn(4, 64))
    with pytest.raises(UnsupportedBackend, match="no CPU fallback"):
        prepare_tiny_transformer(TinyTransformer(), torch.randn(1, 7, 64))
    with pytest.raises(UnsupportedBackend, match="no CPU fallback"):
        prepare_tiny_cnn(TinyCNN(), torch.randn(1, 3, 9, 11))


def test_phase3_prepared_benchmark_routing_for_models(monkeypatch):
    import triton_ops_lab.benchmarks.cases as cases_mod

    seen = []
    monkeypatch.setattr(
        cases_mod,
        "prepare_tiny_transformer",
        lambda model, x, plan=None: (lambda: seen.append(("transformer", plan)) or "tt"),
    )
    monkeypatch.setattr(
        cases_mod,
        "prepare_tiny_cnn",
        lambda model, x, plan=None: (lambda: seen.append(("cnn", plan)) or "cnn"),
    )
    for op, shape, model in (
        ("transformer", [1, 7, 64], TinyTransformer()),
        ("cnn", [1, 3, 9, 11], TinyCNN()),
    ):
        case = dict(op=op, shape=shape, dtype="float16")
        assert applicable(case, "triton_prepared")
        assert applicable(case, "triton_prepared_rule")
        fn = make_callable(case, (torch.empty(shape, dtype=torch.float16),), model, "triton_prepared")
        assert fn() in {"tt", "cnn"}
    assert [s[0] for s in seen] == ["transformer", "cnn"]


def test_phase3_triton_op_registration_and_fake_kernels():
    import triton_ops_lab.triton_ops as triton_ops

    # Importing triton_ops must never eagerly import triton (allows CPU/macOS schema tests).
    assert "triton" not in sys.modules or sys.platform == "linux"
    for qualified in triton_ops.REGISTERED_OPS:
        ns, name = qualified.split("::")
        assert hasattr(getattr(torch.ops, ns), name)

    with FakeTensorMode():
        a = torch.empty((127, 64), dtype=torch.float16)
        b = torch.empty((64, 128), dtype=torch.float16)
        bias = torch.empty((128,), dtype=torch.float16)
        res = torch.empty((127, 128), dtype=torch.float16)
        mm_out = torch.ops.triton_ops_lab.matmul(a, b, bias, res, "gelu")
        assert mm_out.shape == (127, 128) and mm_out.dtype == torch.float16

        q = torch.empty((1, 2, 127, 32), dtype=torch.float16)
        attn_bhnd = torch.ops.triton_ops_lab.attention(q, q, q, True, False)
        attn_bnhd = torch.ops.triton_ops_lab.attention(q, q, q, True, True)
        assert attn_bhnd.shape == (1, 2, 127, 32)
        assert attn_bnhd.shape == (1, 127, 2, 32)

        x = torch.empty((1, 127, 64), dtype=torch.float16)
        ln_out = torch.ops.triton_ops_lab.layernorm(x)
        assert ln_out.shape == (1, 127, 64)
        ry, rh = torch.ops.triton_ops_lab.residual_layernorm(x, x)
        assert ry.shape == (1, 127, 64) and rh.shape == (1, 127, 64)

        img = torch.empty((1, 3, 31, 29), dtype=torch.float16)
        w3 = torch.empty((8, 3, 3, 3), dtype=torch.float16)
        c_out = torch.ops.triton_ops_lab.conv2d(img, w3, 1, 1, "relu")
        assert c_out.shape == (1, 8, 31, 29)


def test_phase3_policy_v2_arch_and_protocol_pruning():
    assert detect_arch((8, 6)) == "sm_86"
    assert detect_arch((8, 9)) == "sm_89"
    assert detect_arch((8, 0)) == "sm_80"
    assert detect_arch((9, 0)) == "sm_90a"
    assert ARCH_PROFILES["sm_90a"]["supports_tma"] is True
    assert ARCH_PROFILES["sm_90a"]["warp_specialize"] is True

    for arch in ("sm_86", "sm_89"):
        for protocol in ("cuda_event", "cuda_graph"):
            mm_pool = candidates_for_arch("matmul", [127, 192, 64], arch=arch, protocol=protocol)
            assert mm_pool
            assert all(c["stages"] <= 3 and c["warps"] == 4 for c in mm_pool)
            assert all(c["group"] in {4, 8} for c in mm_pool)
            attn_pool = prune_candidates("attention", [1, 2, 127, 32], arch=arch, protocol=protocol)
            assert attn_pool
            assert all(c["stages"] <= 3 and c["warps"] == 4 for c in attn_pool)

    # A100 (sm_80) supports deeper stages 3..5 and warps in (4, 8)
    a100_pool = prune_candidates("matmul", [256, 256, 256], arch="sm_80", protocol="cuda_graph")
    assert all(3 <= c["stages"] <= 5 and c["warps"] in {4, 8} for c in a100_pool)
    assert any(c["warps"] == 8 for c in a100_pool)
    assert any(c["stages"] >= 4 for c in a100_pool)

    # Event vs Graph differentiation on sm_86/sm_89
    ev_pool = prune_candidates("matmul", [256, 256, 256], arch="sm_86", protocol="cuda_event")
    gr_pool = prune_candidates("matmul", [256, 256, 256], arch="sm_86", protocol="cuda_graph")
    assert ev_pool != gr_pool

    # v1 cryptographic seal must remain intact
    v1 = FrozenPolicy.load(project_root() / "configs/policy-v1.json")
    assert v1.sha256


def test_phase3_frozen_policy_v2_load_rank_and_fallback(tmp_path):
    case = dict(op="matmul", shape=[127, 192, 64], dtype="float16")
    pool = prune_candidates("matmul", case["shape"], arch="sm_86", protocol="cuda_graph")
    costs = [1.5] * len(pool)
    costs[1] = 1.0
    policy_v2_src = project_root() / "src/triton_ops_lab/policy_v2.py"
    data = dict(
        schema_version=POLICY_V2_SCHEMA,
        purpose="development_only",
        policy_id="arch-protocol-v2-sm_86",
        default_arch="sm_86",
        neighbors=3,
        shortlist=2,
        feature_implementation_sha256=hashlib.sha256(policy_v2_src.read_bytes()).hexdigest(),
        groups={
            "sm_86:cuda_graph:matmul:float16": dict(
                pool=pool,
                samples=[dict(identity="donor-1", features=features(case), relative_costs=costs)],
            )
        },
    )
    out = tmp_path / "policy-v2.json"
    out.write_text(json.dumps(data))
    loaded = FrozenPolicyV2.load(out)
    assert loaded.choose(case, arch="sm_86", protocol="cuda_graph") == pool[1]
    # Protocol fallback to cuda_graph when cuda_event group is absent
    assert loaded.choose(case, arch="sm_86", protocol="cuda_event") == pool[1]
    assert len(loaded.shortlist(case, arch="sm_86", protocol="cuda_graph")) >= 2
    with pytest.raises(ValueError, match="no coverage"):
        loaded.choose(case, arch="sm_80", protocol="cuda_graph")


# ---------------------------------------------------------------------------
# GPU Tests (A10 / L4 / A100 — also executed under compute-sanitizer)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("n,d,split_kv", [(65, 32, 1), (127, 32, 1), (257, 64, "auto")])
def test_gpu_phase3_strided_attention_and_bnhd_out(dtype, causal, n, d, split_kv):
    torch.manual_seed(10)
    b, h = 1, 2
    qkv = torch.randn((b, n, 3, h, d), device="cuda", dtype=dtype)
    q = qkv[:, :, 0].transpose(1, 2)
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)
    assert not q.is_contiguous() and q.stride(-1) == 1

    out_bnhd = torch.empty((b, n, h, d), device="cuda", dtype=dtype)
    out_view = out_bnhd.transpose(1, 2)
    res = attention(q, k, v, causal=causal, backend="triton", split_kv=split_kv, out=out_view)
    assert res is out_view
    expected = attention_explicit(q.float(), k.float(), v.float(), causal=causal)
    name = str(dtype).removeprefix("torch.")
    assert compare(out_view, expected, "attention", name)["passed"]

    from triton_ops_lab.ops import prepare_attention

    fn = prepare_attention(q, k, v, causal=causal, split_kv=split_kv, out_layout="bnhd")
    out_prep = fn()
    assert out_prep.shape == (b, h, n, d) and out_prep.transpose(1, 2).is_contiguous()
    assert compare(out_prep, expected, "attention", name)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("affine", [False, True])
def test_gpu_phase3_layernorm_and_residual_layernorm(dtype, affine):
    torch.manual_seed(11)
    x = torch.randn((1, 127, 64), device="cuda", dtype=dtype)
    r = torch.randn((1, 127, 64), device="cuda", dtype=dtype)
    w = torch.randn((64,), device="cuda", dtype=dtype) if affine else None
    b = torch.randn((64,), device="cuda", dtype=dtype) if affine else None
    name = str(dtype).removeprefix("torch.")

    y = layernorm(x, w, b, backend="triton")
    y_exp = F.layer_norm(
        x.float(), (64,), w.float() if w is not None else None, b.float() if b is not None else None
    )
    assert compare(y, y_exp, "default", name)["passed"]

    fn_ln = prepare_layernorm(x, w, b)
    assert compare(fn_ln(), y_exp, "default", name)["passed"]

    ry, rh = residual_layernorm(x, r, w, b, backend="triton")
    h_exp = x + r
    ry_exp = F.layer_norm(
        h_exp.float(),
        (64,),
        w.float() if w is not None else None,
        b.float() if b is not None else None,
    )
    assert compare(rh, h_exp.float(), "default", name)["passed"]
    assert compare(ry, ry_exp, "default", name)["passed"]

    fn_rln = prepare_residual_layernorm(x, r, w, b)
    ry_p, rh_p = fn_rln()
    assert compare(rh_p, h_exp.float(), "default", name)["passed"]
    assert compare(ry_p, ry_exp, "default", name)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("split_k", [1, 4])
def test_gpu_phase3_matmul_residual_epilogue(dtype, split_k):
    torch.manual_seed(12)
    a = torch.randn((127, 128), device="cuda", dtype=dtype)
    b = torch.randn((128, 64), device="cuda", dtype=dtype)
    res = torch.randn((127, 64), device="cuda", dtype=dtype)
    expected = a.float() @ b.float() + res.float()
    name = str(dtype).removeprefix("torch.")

    out = matmul(a, b, residual=res, backend="triton", variant="fused", split_k=split_k)
    assert compare(out, expected, "matmul", name)["passed"]

    from triton_ops_lab.ops import prepare_matmul

    fn = prepare_matmul(a, b, residual=res, split_k=split_k)
    assert compare(fn(), expected, "matmul", name)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_gpu_phase3_tiny_transformer_and_cnn_prepared_and_cuda_graph(dtype):
    policy = FrozenPolicy.load(project_root() / "configs/policy-v1.json")
    for op, shape in (("transformer", [1, 127, 64]), ("cnn", [1, 3, 31, 29])):
        case = dict(id=f"p3-{op}-{dtype}", op=op, shape=shape, dtype=dtype)
        args, model = make_inputs(case, "cuda", seed=2026)
        expected = oracle(case, args, model)
        plan = model.make_plan(shape, dtype, policy)

        eager_out = model(args[0], backend="triton", plan=plan)
        assert compare(eager_out, expected, op, dtype)["passed"]

        fn = (
            prepare_tiny_transformer(model, args[0], plan=plan)
            if op == "transformer"
            else prepare_tiny_cnn(model, args[0], plan=plan)
        )
        assert compare(fn(), expected, op, dtype)["passed"]

        # CUDA Graph capture & replay
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            graph_out = fn()
        g.replay()
        torch.cuda.synchronize()
        assert compare(graph_out, expected, op, dtype)["passed"]


@pytest.mark.gpu
def test_gpu_phase3_triton_op_fullgraph_compile_and_cuda_graph():
    import triton_ops_lab.triton_ops  # noqa: F401

    torch.manual_seed(13)
    x = torch.randn((1, 65, 64), device="cuda", dtype=torch.float16)
    wq = torch.randn((64, 192), device="cuda", dtype=torch.float16) / 8.0
    wp = torch.randn((64, 64), device="cuda", dtype=torch.float16) / 8.0

    def block(inp, w_qkv, w_proj):
        b, n, d = inp.shape
        x2 = inp.reshape(b * n, d)
        z = torch.ops.triton_ops_lab.layernorm(x2)
        qkv = torch.ops.triton_ops_lab.matmul(z, w_qkv).view(b, n, 3, 2, 32)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        a = torch.ops.triton_ops_lab.attention(q, k, v, True, True).reshape(b * n, d)
        return torch.ops.triton_ops_lab.matmul(a, w_proj, None, x2).view(b, n, d)

    compiled = torch.compile(block, fullgraph=True)
    y_eager = block(x, wq, wp)
    y_comp = compiled(x, wq, wp)
    assert compare(y_comp, y_eager.float(), "transformer", "float16")["passed"]

    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_graph = compiled(x, wq, wp)
    g.replay()
    torch.cuda.synchronize()
    assert compare(y_graph, y_eager.float(), "transformer", "float16")["passed"]
