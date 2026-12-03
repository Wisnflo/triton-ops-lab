import math

import pytest
import torch
import torch.nn.functional as F

from triton_ops_lab.benchmarks.cases import applicable, make_callable
from triton_ops_lab.contracts import BoundTensorGuard
from triton_ops_lab.kernels.launch import bind_compiled_kernel, normalize_grid, runtime_arg_indices
from triton_ops_lab.ops import (
    UnsupportedBackend,
    prepare_attention,
    prepare_conv2d,
    prepare_matmul,
    prepare_softmax,
)
from triton_ops_lab.references import attention_explicit
from triton_ops_lab.validation import compare


def test_guard_allows_values_but_rejects_storage_swap():
    x = torch.randn(3, 7)
    guard = BoundTensorGuard((x,))
    x.copy_(torch.ones_like(x))
    guard.check()
    # .data replacement bypasses version counters; pointer checks must catch it.
    x.data = torch.zeros_like(x)
    with pytest.raises(RuntimeError, match="prepare"):
        guard.check()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda x: x.transpose_(0, 1),
        lambda x: x.resize_(21),
        lambda x: x.requires_grad_(True),
    ],
)
def test_guard_rejects_contract_changes(mutation):
    x = torch.randn(3, 7)
    guard = BoundTensorGuard((x,))
    mutation(x)
    with pytest.raises(RuntimeError, match="metadata/storage"):
        guard.check()


def test_preparation_has_no_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(UnsupportedBackend, match="no CPU fallback"):
        prepare_matmul(torch.ones(2, 3), torch.ones(3, 4))
    with pytest.raises(UnsupportedBackend, match="no CPU fallback"):
        prepare_attention(
            torch.ones(1, 2, 4, 32), torch.ones(1, 2, 4, 32), torch.ones(1, 2, 4, 32)
        )
    with pytest.raises(UnsupportedBackend, match="no CPU fallback"):
        prepare_conv2d(torch.ones(1, 3, 5, 5), torch.ones(4, 3, 3, 3))
    with pytest.raises(UnsupportedBackend, match="no CPU fallback"):
        prepare_softmax(torch.ones(4, 16))


def test_bind_compiled_kernel_filters_specialized_args_and_captures_once(monkeypatch):
    class FakeSrc:
        signature = {
            "A": "*fp16",
            "B": "*fp16",
            "Out": "*fp16",
            "M": "i32",
            "AK": "i32",
            "BM": "constexpr",
        }
        # Simulate AK specialized as equal_to_1 (tuple key as in Triton 3.3+) and BM constexpr.
        constants = {(4,): 1, "BM": 32}

    class FakeCompiled:
        src = FakeSrc()

        def __init__(self):
            self.grid_seen = None
            self.calls = []

        def __getitem__(self, grid):
            self.grid_seen = grid

            def runner(*args):
                self.calls.append(args)

            return runner

    class FakeJIT:
        arg_names = ("A", "B", "Out", "M", "AK", "BM")
        constexprs = (5,)

        def __init__(self):
            self.warmup_calls = 0
            self.compiled = FakeCompiled()

        def warmup(self, *args, grid, num_warps, num_stages):
            self.warmup_calls += 1
            return self.compiled

    captured = []
    monkeypatch.setattr(
        "triton_ops_lab.kernels.launch.capture",
        lambda compiled, label: captured.append((compiled, label)),
    )
    jit = FakeJIT()
    a, b, dummy = torch.ones(2, 2), torch.ones(2, 2), torch.empty(2, 2)
    launcher = bind_compiled_kernel(
        jit,
        (4,),
        (a, b, dummy, 64, 1, 32),
        num_warps=4,
        num_stages=2,
        label="fake-prepared",
        out_index=2,
    )
    assert normalize_grid((4,)) == (4, 1, 1)
    assert normalize_grid((4, 2)) == (4, 2, 1)
    assert normalize_grid((4, 2, 3)) == (4, 2, 3)
    assert runtime_arg_indices(jit, jit.compiled, 6) == (0, 1, 2, 3)
    assert jit.warmup_calls == 1
    assert len(captured) == 1 and captured[0][1] == "fake-prepared"
    assert jit.compiled.grid_seen == (4, 1, 1)

    out1, out2 = torch.empty(2, 2), torch.empty(2, 2)
    assert launcher(out1) is out1
    assert launcher(out2) is out2
    assert len(captured) == 1  # capture never runs on hot path
    assert len(jit.compiled.calls) == 2
    assert jit.compiled.calls[0] == (a, b, out1, 64, 1, 32)
    assert jit.compiled.calls[1] == (a, b, out2, 64, 1, 32)


def test_bind_compiled_kernel_multi_output_preserves_full_positional_args(monkeypatch):
    """Triton 3.4.0 CompiledKernel C launcher expects full positional args (commit 15f7854)."""

    class FakeSrc:
        signature = {
            "X": "*fp16",
            "R": "*fp16",
            "Out": "*fp16",
            "H_out": "*fp16",
            "N": "i32",
            "BLOCK_D": "constexpr",
        }
        constants = {"BLOCK_D": 64}

    class FakeCompiled:
        src = FakeSrc()

        def __init__(self):
            self.calls = []

        def __getitem__(self, grid):
            def runner(*args):
                self.calls.append(args)

            return runner

    class FakeJIT:
        arg_names = ("X", "R", "Out", "H_out", "N", "BLOCK_D")
        constexprs = (5,)

        def __init__(self):
            self.compiled = FakeCompiled()

        def warmup(self, *args, grid, num_warps, num_stages):
            return self.compiled

    monkeypatch.setattr("triton_ops_lab.kernels.launch.capture", lambda compiled, label: None)
    jit = FakeJIT()
    x, r = torch.ones(4, 64), torch.ones(4, 64)
    d_out, d_h = torch.empty(4, 64), torch.empty(4, 64)
    launcher = bind_compiled_kernel(
        jit,
        (4,),
        (x, r, d_out, d_h, 4, 64),
        num_warps=2,
        num_stages=2,
        label="fake-multi-out",
        out_index=(2, 3),
    )
    o1, h1 = torch.empty(4, 64), torch.empty(4, 64)
    assert launcher(o1, h1) == (o1, h1)
    assert jit.compiled.calls == [(x, r, o1, h1, 4, 64)]
    assert launcher.runtime_indices == (0, 1, 2, 3, 4)


def test_prepared_benchmark_routing_covers_all_phase1_ops(monkeypatch):
    from triton_ops_lab import ops

    seen = []
    for name in ("prepare_matmul", "prepare_attention", "prepare_conv2d", "prepare_softmax"):
        monkeypatch.setattr(
            ops,
            name,
            lambda *a, _n=name, **kw: (lambda: seen.append((_n, kw)) or _n),
        )
    cases = [
        {"op": "matmul", "shape": [16, 16, 16], "dtype": "float16", "activation": "gelu"},
        {"op": "attention", "shape": [1, 2, 32, 32], "dtype": "float16", "causal": True},
        {"op": "conv2d", "shape": [1, 3, 8, 8, 4, 3], "dtype": "float16", "stride": 2, "padding": 1},
        {"op": "softmax", "shape": [8, 37], "dtype": "float16"},
    ]
    for case in cases:
        assert applicable(case, "triton_prepared")
        fn = make_callable(case, (), None, "triton_prepared")
        assert fn() == f"prepare_{case['op']}"
    assert [name for name, _ in seen] == [
        "prepare_matmul",
        "prepare_attention",
        "prepare_conv2d",
        "prepare_softmax",
    ]
    assert not applicable({"op": "softmax", "shape": [8, 37]}, "triton_prepared_search")
    assert applicable({"op": "attention", "shape": [1, 2, 32, 32]}, "triton_prepared_rule")
    assert applicable({"op": "conv2d", "shape": [1, 3, 8, 8, 4, 3]}, "triton_prepared_rule")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_phase1_horner_tanh_approx_gelu_precision_within_gates(dtype):
    """Verify Horner FMA + worst-case PTX tanh.approx.f32 (2^-11) stays inside validation.py."""
    x = torch.cat(
        [
            torch.linspace(-10.0, 10.0, 4096, dtype=dtype),
            torch.randn(4096, dtype=dtype) * 3.0,
        ]
    ).float()
    c0 = 0.7978845608028654
    c1 = 0.035677408136300125
    u = x * (c0 + c1 * (x * x))
    tanh_exact = torch.tanh(u)
    # PTX ISA contract for tanh.approx.f32 guarantees max absolute error <= 2^-11.
    ptx_err = 2.0**-11
    expected_tanh = F.gelu(x, approximate="tanh").to(dtype)
    expected_erf = F.gelu(x, approximate="none").to(dtype)
    for sign in (-1.0, 0.0, 1.0):
        t_approx = (tanh_exact + sign * ptx_err).clamp(-1.0, 1.0)
        y = (0.5 * x * (1.0 + t_approx)).to(dtype)
        assert compare(y, expected_tanh, "matmul", str(dtype).removeprefix("torch."))["passed"]
        assert compare(y, expected_erf, "matmul", str(dtype).removeprefix("torch."))["passed"]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("n,bm,bn", [(1, 32, 32), (7, 32, 32), (35, 32, 64), (65, 64, 32)])
def test_phase1_attention_exp2_causal_split_and_all_neginf_guard(causal, n, bm, bn):
    """CPU reference check of Phase 1 LOG2E exp2, causal block split, and all-(-inf) NaN guard."""
    torch.manual_seed(0)
    d = 32
    q, k, v = [torch.randn(1, 2, n, d, dtype=torch.float32) for _ in range(3)]
    log2e = 1.4426950408889634
    qk_scale = (1.0 / math.sqrt(d)) * log2e
    out = torch.empty_like(q)

    for row_start in range(0, n, bm):
        row_end = min(n, row_start + bm)
        qi = q[..., row_start:row_end, :]
        rows = torch.arange(row_start, row_end)[:, None]
        m = torch.full(qi.shape[:-1] + (1,), -torch.inf, dtype=torch.float32)
        denom = torch.zeros(qi.shape[:-1] + (1,), dtype=torch.float32)
        acc = torch.zeros_like(qi)
        if causal:
            stop = min(n, row_start + bm)
            full_blocks = row_start // bn
            total_blocks = (stop + bn - 1) // bn
        else:
            full_blocks = n // bn
            total_blocks = (n + bn - 1) // bn

        def step(j, masked):
            nonlocal m, denom, acc
            k_start = j * bn
            k_end = min(n, k_start + bn)
            kj = k[..., k_start:k_end, :]
            vj = v[..., k_start:k_end, :]
            scores = (qi @ kj.transpose(-1, -2)) * qk_scale
            if masked and causal:
                cols = torch.arange(k_start, k_end)[None, :]
                scores = scores.masked_fill(cols > rows, -torch.inf)
            new_m = torch.maximum(m, scores.amax(-1, keepdim=True))
            ref_m = torch.where(torch.isneginf(new_m), torch.zeros_like(new_m), new_m)
            p = torch.exp2(scores - ref_m)
            alpha = torch.exp2(m - ref_m)
            acc = acc * alpha + p @ vj
            denom = denom * alpha + p.sum(-1, keepdim=True)
            m = new_m

        for j in range(0, full_blocks):
            step(j, masked=False)
        for j in range(full_blocks, total_blocks):
            step(j, masked=True)
        inv_denom = torch.where(denom > 0.0, 1.0 / denom, torch.zeros_like(denom))
        out[..., row_start:row_end, :] = acc * inv_denom

    expected = attention_explicit(q.double(), k.double(), v.double(), causal=causal)
    assert compare(out, expected, "attention", "float32")["passed"]

    # Explicit all-(-inf) masked row check: ref_m guard must yield finite 0.0, never NaN.
    scores_all_neginf = torch.full((4, 8), -torch.inf, dtype=torch.float32)
    m0 = torch.full((4, 1), -torch.inf, dtype=torch.float32)
    new_m = torch.maximum(m0, scores_all_neginf.amax(-1, keepdim=True))
    ref_m = torch.where(torch.isneginf(new_m), torch.zeros_like(new_m), new_m)
    p = torch.exp2(scores_all_neginf - ref_m)
    alpha = torch.exp2(m0 - ref_m)
    denom = p.sum(-1, keepdim=True)
    inv_denom = torch.where(denom > 0.0, 1.0 / denom, torch.zeros_like(denom))
    assert torch.isfinite(p).all() and torch.isfinite(alpha).all()
    assert torch.all(p == 0.0) and torch.all(alpha == 0.0) and torch.all(inv_denom == 0.0)
