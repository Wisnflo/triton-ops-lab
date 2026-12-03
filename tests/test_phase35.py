"""Phase 3.5 tests: attn-long tuning primitives, policy-v2 expanded pools, 5-kernel TinyTransformer & LLM shapes."""

import json
import math

import pytest
import torch

from triton_ops_lab.artifacts import project_root
from triton_ops_lab.benchmarks.cases import make_inputs, oracle
from triton_ops_lab.kernels.launch import bind_compiled_kernel
from triton_ops_lab.models import TinyTransformer, prepare_tiny_transformer
from triton_ops_lab.ops import _validate_config
from triton_ops_lab.policy import FrozenPolicy
from triton_ops_lab.policy_v2 import ARCH_PROFILES, estimate_smem_bytes, prune_candidates
from triton_ops_lab.references import attention_explicit
from triton_ops_lab.validation import compare


# ---------------------------------------------------------------------------
# CPU / Contract / Precision / Pool Unit Tests (run locally on Mac)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [32, 64, 128])
def test_phase35_prescale_q_precision_within_validation_gates(dtype, d):
    """Out-of-loop q = (q * qk_scale).to(q.dtype) must stay well within validation.py."""
    torch.manual_seed(35)
    q, k, v = [torch.randn((1, 2, 128, d), dtype=dtype) for _ in range(3)]
    log2e = 1.4426950408889634
    qk_scale = (1.0 / math.sqrt(d)) * log2e
    q_scaled = (q.float() * qk_scale).to(dtype)

    scores = q_scaled.float() @ k.float().transpose(-1, -2)
    m = scores.amax(-1, keepdim=True)
    p = torch.exp2(scores - m)
    actual = ((p / p.sum(-1, keepdim=True)) @ v.float()).to(dtype)
    expected = attention_explicit(q.double(), k.double(), v.double(), causal=False)
    name = str(dtype).removeprefix("torch.")
    assert compare(actual, expected, "attention", name)["passed"]


def test_phase35_validate_config_supports_maxnreg_and_eviction_policy():
    cfg = dict(bm=128, bn=64, warps=8, stages=2, maxnreg=128, eviction_policy="q_first_kv_last")
    _validate_config(cfg, "attention", "triton")
    with pytest.raises(ValueError, match="maxnreg"):
        _validate_config({**cfg, "maxnreg": 77}, "attention", "triton")
    with pytest.raises(ValueError, match="eviction_policy"):
        _validate_config({**cfg, "eviction_policy": "invalid"}, "attention", "triton")


def test_phase35_bind_compiled_kernel_forwards_maxnreg(monkeypatch):
    seen = {}

    class FakeCompiled:
        def __getitem__(self, grid):
            return lambda *args: None

    class FakeJIT:
        arg_names = ("A", "Out")

        def warmup(self, *args, **kwargs):
            seen.update(kwargs)
            return FakeCompiled()

    monkeypatch.setattr("triton_ops_lab.kernels.launch.capture", lambda compiled, label: None)
    bind_compiled_kernel(
        FakeJIT(),
        (4,),
        (torch.ones(2), torch.empty(2)),
        num_warps=4,
        num_stages=2,
        label="test-maxnreg",
        out_index=1,
        maxnreg=128,
    )
    assert seen["maxnreg"] == 128


def test_phase35_policy_v2_long_seq_and_gemm_pools_respect_smem_cap():
    for arch in ("sm_86", "sm_89"):
        cap = ARCH_PROFILES[arch]["max_smem_bytes"]
        # Long sequence [1, 2, 2048, 128] unlocks large BM=128 tiles within 99 KB SMEM cap
        long_pool = prune_candidates("attention", [1, 2, 2048, 128], arch=arch, protocol="cuda_graph")
        assert any(c["bm"] == 128 for c in long_pool)
        assert any(c.get("eviction_policy") == "q_first_kv_last" for c in long_pool)
        assert all(estimate_smem_bytes("attention", c, [1, 2, 2048, 128]) <= cap for c in long_pool)

        # Short sequence keeps warps=4 & compact tiles
        short_pool = prune_candidates("attention", [1, 2, 65, 32], arch=arch, protocol="cuda_graph")
        assert all(c["warps"] == 4 and c["stages"] <= 3 for c in short_pool)

        # GEMM Graph pool includes BK=64 & stages=3 for 256^3 square tuning
        mm_pool = prune_candidates("matmul", [256, 256, 256], arch=arch, protocol="cuda_graph")
        assert any(c["bk"] == 64 and c["stages"] == 3 for c in mm_pool)
        assert all(c["stages"] <= 3 and c["warps"] == 4 for c in mm_pool)

    # Policy-v1 seal remains intact
    assert FrozenPolicy.load(project_root() / "configs/policy-v1.json").sha256


def test_phase35_llm_shapes_config_and_model_instantiation():
    cfg = json.loads((project_root() / "configs/llm_shapes.json").read_text())
    assert len(cfg["cases"]) == 6
    for case in cfg["cases"]:
        b, n, d = case["shape"]
        h = case["heads"]
        assert d % h == 0 and d // h == 64
        model = TinyTransformer(width=d, heads=h)
        assert model.width == d and model.heads == h


def test_phase35_make_inputs_supports_llm_transformer_heads():
    case = dict(id="llm-test", op="transformer", shape=[1, 8, 512], heads=8, dtype="float32")
    args, model = make_inputs(case, "cpu", seed=0)
    assert model.width == 512 and model.heads == 8
    out = model(args[0], backend="torch")
    assert out.shape == (1, 8, 512) and torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# GPU Tests (A10 / L4 / A100 — also executed under compute-sanitizer)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "cfg,prescale_q,transpose_k_load,evict",
    [
        (dict(bm=128, bn=32, warps=4, stages=2), True, False, "none"),
        (dict(bm=128, bn=64, warps=8, stages=2), True, True, "q_first_kv_last"),
        (dict(bm=64, bn=64, warps=4, stages=2), True, True, "kv_first"),
    ],
)
def test_gpu_phase35_attn_long_large_tiles_and_optimizations(
    dtype, cfg, prescale_q, transpose_k_load, evict
):
    from triton_ops_lab.kernels.attention import prepare_attention as kernel_prepare_attention

    torch.manual_seed(35)
    q, k, v = [torch.randn((1, 2, 512, 128), device="cuda", dtype=dtype) for _ in range(3)]
    expected = attention_explicit(q.float(), k.float(), v.float(), causal=False)
    fn = kernel_prepare_attention(
        q,
        k,
        v,
        causal=False,
        config=cfg,
        split_kv=1,
        prescale_q=prescale_q,
        transpose_k_load=transpose_k_load,
        eviction_policy=evict,
    )
    name = str(dtype).removeprefix("torch.")
    assert compare(fn(), expected, "attention", name)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_gpu_phase35_tiny_transformer_5k_fused_and_cuda_graph(dtype):
    policy = FrozenPolicy.load(project_root() / "configs/policy-v1.json")
    case = dict(id=f"p35-tt5k-{dtype}", op="transformer", shape=[1, 127, 64], dtype=dtype)
    args, model = make_inputs(case, "cuda", seed=2026)
    expected = oracle(case, args, model)
    plan = model.make_plan(case["shape"], dtype, policy)

    fn_5k = prepare_tiny_transformer(model, args[0], plan=plan, fused_ln_mm=True)
    assert fn_5k.kernel_count == 5
    assert compare(fn_5k(), expected, "transformer", dtype)["passed"]

    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = fn_5k()
    g.replay()
    torch.cuda.synchronize()
    assert compare(graph_out, expected, "transformer", dtype)["passed"]


@pytest.mark.gpu
def test_gpu_phase35_llm_scale_512x512_prepared():
    case = dict(id="llm-512-gpu", op="transformer", shape=[1, 512, 512], heads=8, dtype="float16")
    args, model = make_inputs(case, "cuda", seed=2026)
    expected = oracle(case, args, model)
    fn = prepare_tiny_transformer(
        model, args[0], fused_ln_mm=False, prescale_q=True, transpose_k_load=True
    )
    assert compare(fn(), expected, "transformer", "float16")["passed"]
