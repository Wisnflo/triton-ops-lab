"""Phase 2 CPU reference + GPU correctness/CUDA-Graph tests for Split-KV, Split-K, Conv2D & TinyCNN."""

import math

import pytest
import torch
import torch.nn.functional as F

from triton_ops_lab.benchmarks.cases import applicable, make_callable, make_inputs, oracle
from triton_ops_lab.benchmarks.runner import measure
from triton_ops_lab.kernels.launch import bind_compiled_kernel
from triton_ops_lab.models import TinyCNN
from triton_ops_lab.ops import conv2d
from triton_ops_lab.references import attention_explicit
from triton_ops_lab.validation import compare


# ---------------------------------------------------------------------------
# Pure-Python / CPU unit tests (always run on Mac without CUDA/Triton)
# ---------------------------------------------------------------------------


def _choose_kv_splits_ref(b, h, n, bm, bn, num_sms, split_kv="auto"):
    total_kv_blocks = (n + bn - 1) // bn
    if split_kv is False or split_kv == 1 or total_kv_blocks < 2:
        return 1
    if isinstance(split_kv, int) and not isinstance(split_kv, bool):
        return max(1, min(split_kv, total_kv_blocks, 16))
    if total_kv_blocks < 8:
        return 1
    base_ctas = b * h * ((n + bm - 1) // bm)
    if base_ctas >= num_sms:
        return 1
    target = (num_sms + base_ctas - 1) // base_ctas
    return max(1, min(target, total_kv_blocks, 16))


def _choose_split_k_ref(m, n, k, bm, bn, bk, num_sms, split_k="auto"):
    k_tiles = (k + bk - 1) // bk
    if split_k is False or split_k == 1 or k_tiles < 2:
        return 1
    if isinstance(split_k, int) and not isinstance(split_k, bool):
        return max(1, min(split_k, k_tiles, 8))
    grid_mn = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    if grid_mn >= num_sms:
        return 1
    if not ((grid_mn <= num_sms // 4 and k_tiles >= 8) or k_tiles >= 16):
        return 1
    target = (num_sms + grid_mn - 1) // grid_mn
    max_useful = min(k_tiles, 8)
    if k_tiles >= 4 and grid_mn * 2 >= num_sms // 2:
        max_useful = min(max_useful, k_tiles // 2)
    chosen = max(1, min(target, max_useful))
    if chosen > 1 and k_tiles % chosen != 0 and chosen + 1 <= max_useful and k_tiles % (chosen + 1) == 0:
        chosen += 1
    return chosen


def test_bind_compiled_kernel_fixed_workspace_out_index_none(monkeypatch):
    class FakeSrc:
        signature = {"A": "*fp16", "Partial": "*fp32", "M": "i32", "BM": "constexpr"}
        constants = {"BM": 32}

    class FakeCompiled:
        src = FakeSrc()

        def __init__(self):
            self.calls = []

        def __getitem__(self, grid):
            self.grid = grid

            def runner(*args):
                self.calls.append(args)

            return runner

    class FakeJIT:
        arg_names = ("A", "Partial", "M", "BM")
        constexprs = (3,)

        def __init__(self):
            self.compiled = FakeCompiled()

        def warmup(self, *args, grid, num_warps, num_stages):
            return self.compiled

    monkeypatch.setattr("triton_ops_lab.kernels.launch.capture", lambda *a, **kw: None)
    jit = FakeJIT()
    a, partial = torch.ones(2, 2), torch.empty(4, 2, 2)
    launch = bind_compiled_kernel(
        jit,
        (4, 2),
        (a, partial, 64, 32),
        num_warps=4,
        num_stages=2,
        label="stage1-fixed",
        out_index=None,
    )
    assert launch() is None
    assert launch() is None
    assert jit.compiled.grid == (4, 2, 1)
    assert len(jit.compiled.calls) == 2
    assert jit.compiled.calls[0] == (a, partial, 64, 32)


def test_split_heuristics_match_a10_calibrated_thresholds():
    # A10 has 72 SMs; L4 has 58 SMs; A100 has 108 SMs.
    for num_sms in (58, 72, 108):
        # Attention short [1,2,65,32] (3 KV blocks < 8) -> single-stage under auto
        assert _choose_kv_splits_ref(1, 2, 65, 32, 32, num_sms) == 1
        # Explicit split_kv still overrides for ablation/testing
        assert _choose_kv_splits_ref(1, 2, 65, 32, 32, num_sms, split_kv=3) == 3
        # Attention medium [1,2,257,64] (18 base CTAs, 9 KV blocks >= 8) -> fills SMs
        splits_med = _choose_kv_splits_ref(1, 2, 257, 32, 32, num_sms)
        assert splits_med >= 4 and 18 * splits_med >= num_sms
        # Attention long [1,2,2048,128] (128 base CTAs) -> no split needed
        assert _choose_kv_splits_ref(1, 2, 2048, 32, 64, num_sms) == 1

    # Split-K GEMM on A10 (72 SMs, num_sms // 4 = 18)
    # Skinny [16,512,256] (grid_mn=8 <= 18, k_tiles=8 >= 8) -> triggers Split-K
    assert _choose_split_k_ref(16, 512, 256, 32, 64, 32, 72) == 8
    # Square [256,256,256] (grid_mn=32 > 18, k_tiles=8 < 16) -> protected single-stage
    assert _choose_split_k_ref(256, 256, 256, 32, 64, 32, 72) == 1
    # Fused [129,193,257] (grid_mn=20 > 18, k_tiles=9 < 16) -> protected single-stage
    assert _choose_split_k_ref(129, 193, 257, 32, 64, 32, 72) == 1
    # Tall [511,33,129] (grid_mn=16 <= 18, k_tiles=5 < 8) -> protected single-stage
    assert _choose_split_k_ref(511, 33, 129, 32, 64, 32, 72) == 1
    # Deep-K [256,256,1024] (grid_mn=32 < 72, k_tiles=32 >= 16) -> triggers Split-K
    assert _choose_split_k_ref(256, 256, 1024, 32, 64, 32, 72) >= 3
    # Explicit integer split_k overrides auto threshold
    assert _choose_split_k_ref(256, 256, 256, 32, 64, 32, 72, split_k=4) == 4
    # Large GEMM [1024,1024,1024] -> no split needed
    assert _choose_split_k_ref(1024, 1024, 1024, 32, 64, 32, 72) == 1
    # Tiny K [17,23,19] (1 K-tile) -> no split
    assert _choose_split_k_ref(17, 23, 19, 32, 64, 32, 72) == 1


@pytest.mark.parametrize("bk", [16, 32, 64])
@pytest.mark.parametrize("c", [3, 8, 16, 32, 64])
def test_conv3x3_div_free_packed_k_recurrence(bk, c):
    """Verify zero-division (ch, rem, ky, kx) recurrence matches exact integer division."""
    rr = torch.arange(0, bk, dtype=torch.int32)
    ch = rr // 9
    rem = rr % 9
    ky = torch.where(rem >= 6, 2, torch.where(rem >= 3, 1, 0))
    kx = rem - ky * 3
    dc = bk // 9
    drem = bk % 9
    k_total = c * 9
    for block in range((k_total + bk - 1) // bk):
        r = block * bk + rr
        valid = r < k_total
        assert torch.equal(ch[valid], r[valid] // 9)
        assert torch.equal(ky[valid], (r[valid] % 9) // 3)
        assert torch.equal(kx[valid], r[valid] % 3)
        rem_next = rem + drem
        carry_c = rem_next >= 9
        rem = torch.where(carry_c, rem_next - 9, rem_next)
        ch = ch + dc + torch.where(carry_c, 1, 0)
        ky = torch.where(rem >= 6, 2, torch.where(rem >= 3, 1, 0))
        kx = rem - ky * 3


@pytest.mark.parametrize("c_tiles", [1, 2, 3])
def test_conv_nhwc_div_free_single_loop_recurrence(c_tiles):
    """Verify zero-division (ky, kx, c_blk, k_sub) recurrence visits all 9*c_tiles states."""
    ky, kx, c_blk, k_sub = 0, 0, 0, 0
    seen = []
    for _ in range(9 * c_tiles):
        seen.append((ky, kx, c_blk, k_sub))
        if c_tiles == 1:
            k_sub += 1
            kx_next = kx + 1
            wrap_x = kx_next == 3
            kx = 0 if wrap_x else kx_next
            ky += 1 if wrap_x else 0
        else:
            c_next = c_blk + 1
            wrap_c = c_next == c_tiles
            c_blk = 0 if wrap_c else c_next
            k_sub += 1 if wrap_c else 0
            kx_inc = kx + (1 if wrap_c else 0)
            wrap_x = kx_inc == 3
            kx = 0 if wrap_x else kx_inc
            ky += 1 if wrap_x else 0
    expected = [
        (y, x, cb, y * 3 + x)
        for y in range(3)
        for x in range(3)
        for cb in range(c_tiles)
    ]
    assert seen == expected


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("n,bm,bn,num_splits", [(65, 32, 32, 3), (129, 32, 32, 4), (35, 32, 16, 3)])
def test_splitkv_flashdecoding_two_stage_cpu_reference(causal, n, bm, bn, num_splits):
    """Verify exact 2-stage log2 Split-KV Stage 1 + Stage 2 online merge matches oracle."""
    torch.manual_seed(7)
    b, h, d = 1, 2, 32
    q, k, v = [torch.randn(b, h, n, d, dtype=torch.float32) for _ in range(3)]
    log2e = 1.4426950408889634
    qk_scale = (1.0 / math.sqrt(d)) * log2e
    total_kv_blocks = (n + bn - 1) // bn
    blocks_per_split = (total_kv_blocks + num_splits - 1) // num_splits

    o_part = torch.empty((b, h, num_splits, n, d), dtype=torch.float32)
    lse_part = torch.empty((b, h, num_splits, n), dtype=torch.float32)

    for s in range(num_splits):
        s_start = s * blocks_per_split
        s_end = min(total_kv_blocks, s_start + blocks_per_split)
        for row_start in range(0, n, bm):
            row_end = min(n, row_start + bm)
            qi = q[:, :, row_start:row_end, :]
            rows = torch.arange(row_start, row_end)[:, None]
            causal_blocks = (row_end + bn - 1) // bn if causal else total_kv_blocks
            eff_end = min(s_end, causal_blocks)
            if s_start >= eff_end:
                lse_part[:, :, s, row_start:row_end] = -torch.inf
                o_part[:, :, s, row_start:row_end, :] = 0.0
                continue
            m = torch.full((b, h, row_end - row_start, 1), -torch.inf, dtype=torch.float32)
            denom = torch.zeros((b, h, row_end - row_start, 1), dtype=torch.float32)
            acc = torch.zeros_like(qi)
            for j in range(s_start, eff_end):
                k_start, k_end = j * bn, min(n, (j + 1) * bn)
                scores = (qi @ k[:, :, k_start:k_end, :].transpose(-1, -2)) * qk_scale
                if causal:
                    cols = torch.arange(k_start, k_end)[None, :]
                    scores = scores.masked_fill(cols > rows, -torch.inf)
                new_m = torch.maximum(m, scores.amax(-1, keepdim=True))
                ref_m = torch.where(torch.isneginf(new_m), torch.zeros_like(new_m), new_m)
                p = torch.exp2(scores - ref_m)
                alpha = torch.exp2(m - ref_m)
                acc = acc * alpha + p @ v[:, :, k_start:k_end, :]
                denom = denom * alpha + p.sum(-1, keepdim=True)
                m = new_m
            has_valid = denom > 0.0
            inv_d = torch.where(has_valid, 1.0 / denom, torch.zeros_like(denom))
            o_part[:, :, s, row_start:row_end, :] = acc * inv_d
            lse = torch.where(
                has_valid,
                m + torch.log2(torch.where(has_valid, denom, torch.ones_like(denom))),
                torch.full_like(m, -torch.inf),
            )
            lse_part[:, :, s, row_start:row_end] = lse.squeeze(-1)

    # Stage 2 online merge across splits
    m_g = torch.full((b, h, n, 1), -torch.inf, dtype=torch.float32)
    denom_g = torch.zeros((b, h, n, 1), dtype=torch.float32)
    acc_g = torch.zeros((b, h, n, d), dtype=torch.float32)
    for s in range(num_splits):
        lse_s = lse_part[:, :, s, :].unsqueeze(-1)
        o_s = o_part[:, :, s, :, :]
        new_m = torch.maximum(m_g, lse_s)
        ref_m = torch.where(torch.isneginf(new_m), torch.zeros_like(new_m), new_m)
        alpha = torch.exp2(m_g - ref_m)
        w = torch.exp2(lse_s - ref_m)
        acc_g = acc_g * alpha + o_s * w
        denom_g = denom_g * alpha + w
        m_g = new_m
    out = acc_g * torch.where(denom_g > 0.0, 1.0 / denom_g, torch.zeros_like(denom_g))
    expected = attention_explicit(q.double(), k.double(), v.double(), causal=causal)
    assert compare(out, expected, "attention", "float32")["passed"]


def test_fa4_conditional_rescaling_tau8_cpu_reference():
    """Verify FA4 conditional rescaling (tau=8.0) matches exact attention within FP32 gate."""
    torch.manual_seed(11)
    n, d, bm, bn, tau = 256, 64, 32, 32, 8.0
    q, k, v = [torch.randn(1, 2, n, d, dtype=torch.float32) for _ in range(3)]
    qk_scale = (1.0 / math.sqrt(d)) * 1.4426950408889634
    out = torch.empty_like(q)
    skipped_rescales = 0
    for row_start in range(0, n, bm):
        qi = q[:, :, row_start : row_start + bm, :]
        m = torch.full((1, 2, bm, 1), -torch.inf, dtype=torch.float32)
        denom = torch.zeros((1, 2, bm, 1), dtype=torch.float32)
        acc = torch.zeros_like(qi)
        for j in range(0, n, bn):
            scores = (qi @ k[:, :, j : j + bn, :].transpose(-1, -2)) * qk_scale
            new_m = torch.maximum(m, scores.amax(-1, keepdim=True))
            if float((new_m - m).max()) > tau:
                p = torch.exp2(scores - new_m)
                alpha = torch.exp2(m - new_m)
                acc = acc * alpha + p @ v[:, :, j : j + bn, :]
                denom = denom * alpha + p.sum(-1, keepdim=True)
                m = new_m
            else:
                skipped_rescales += 1
                p = torch.exp2(scores - m)
                acc = acc + p @ v[:, :, j : j + bn, :]
                denom = denom + p.sum(-1, keepdim=True)
        out[:, :, row_start : row_start + bm, :] = acc / denom
    assert skipped_rescales > 0
    expected = attention_explicit(q.double(), k.double(), v.double(), causal=False)
    assert compare(out, expected, "attention", "float32")["passed"]


@pytest.mark.parametrize("shape,split_k", [([256, 256, 256], 4), ([129, 193, 257], 4), ([511, 33, 129], 5)])
def test_splitk_gemm_two_stage_cpu_reference(shape, split_k):
    """Verify 2-stage FP32 Split-K reduction + Bias + GELU matches exact FP64 reference."""
    torch.manual_seed(3)
    m, n, k = shape
    a = torch.randn(m, k, dtype=torch.float16)
    b = torch.randn(k, n, dtype=torch.float16)
    bias = torch.randn(n, dtype=torch.float16)
    bk = 32
    k_tiles = (k + bk - 1) // bk
    tiles_per_split = (k_tiles + split_k - 1) // split_k
    partial = torch.zeros((split_k, m, n), dtype=torch.float32)
    for s in range(split_k):
        ks = s * tiles_per_split * bk
        ke = min(k, (s + 1) * tiles_per_split * bk)
        if ks < ke:
            partial[s] = a[:, ks:ke].float() @ b[ks:ke, :].float()
    reduced = partial.sum(dim=0) + bias.float()
    out = F.gelu(reduced, approximate="tanh").to(torch.float16)
    expected = F.gelu(a.double() @ b.double() + bias.double(), approximate="tanh")
    assert compare(out, expected, "matmul", "float16")["passed"]


@pytest.mark.parametrize("kernel,stride,padding", [(1, 1, 0), (1, 2, 1), (3, 1, 1), (3, 2, 1)])
def test_conv2d_relu_activation_and_tinycnn_cpu_parity(kernel, stride, padding):
    """Verify ops.conv2d(..., activation='relu') and refactored TinyCNN match PyTorch."""
    torch.manual_seed(5)
    x = torch.randn(1, 4, 9, 11, dtype=torch.float32)
    w = torch.randn(6, 4, kernel, kernel, dtype=torch.float32)
    expected = F.relu(F.conv2d(x.double(), w.double(), stride=stride, padding=padding))
    for backend in ("torch", "reference"):
        actual = conv2d(x, w, stride=stride, padding=padding, activation="relu", backend=backend)
        assert compare(actual, expected, "conv2d", "float32")["passed"]
    with pytest.raises(ValueError, match="Unsupported conv2d activation"):
        conv2d(x, w, activation="gelu", backend="torch")

    # TinyCNN regression across torch and reference backends
    model = TinyCNN(channels=3, hidden=8).eval()
    img = torch.randn(1, 3, 13, 11, dtype=torch.float32)
    out_torch = model(img, backend="torch")
    out_ref = model(img, backend="reference")
    assert compare(out_ref, out_torch, "cnn", "float32")["passed"]
    assert applicable({"op": "matmul", "shape": [256, 256, 256]}, "triton_splitk")


# ---------------------------------------------------------------------------
# Real CUDA GPU tests (run on A10/L4/A100 via pytest -m gpu)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize(
    "case,split_arg,expect_split",
    [
        ({"op": "attention", "shape": [1, 2, 65, 32], "causal": False}, "auto", False),
        ({"op": "attention", "shape": [1, 2, 65, 32], "causal": False}, 3, True),
        ({"op": "attention", "shape": [1, 2, 257, 64], "causal": True}, "auto", True),
    ],
)
def test_splitkv_attention_gpu_and_cuda_graph(dtype, case, split_arg, expect_split):
    from triton_ops_lab.kernels.attention import attention as triton_attn, prepare_attention

    case = {**case, "dtype": dtype}
    args, _ = make_inputs(case, "cuda")
    expected = oracle(case, args, None)

    out = triton_attn(*args, causal=case["causal"], split_kv=split_arg)
    assert compare(out, expected, "attention", dtype)["passed"]

    fn = prepare_attention(*args, causal=case["causal"], split_kv=split_arg)
    if expect_split:
        assert fn.num_splits >= 2
    else:
        assert fn.num_splits == 1
    first, second = fn(), fn()
    assert first.data_ptr() != second.data_ptr()
    assert compare(first, expected, "attention", dtype)["passed"]
    assert compare(second, expected, "attention", dtype)["passed"]
    measure(fn, dict(mode="cuda_graph", warmup=3, samples=3, repeats=3), expected, case)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_attention_fa4_conditional_rescaling_gpu(dtype):
    from triton_ops_lab.kernels.attention import prepare_attention

    case = {"op": "attention", "shape": [1, 2, 512, 64], "causal": False, "dtype": dtype}
    args, _ = make_inputs(case, "cuda")
    expected = oracle(case, args, None)
    fn = prepare_attention(*args, causal=False, split_kv=1, rescale_tau=8.0)
    assert compare(fn(), expected, "attention", dtype)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize(
    "case,split_arg,expect_split",
    [
        ({"op": "matmul", "shape": [16, 512, 256]}, "auto", True),
        ({"op": "matmul", "shape": [256, 256, 256]}, "auto", False),
        ({"op": "matmul", "shape": [256, 256, 256]}, 4, True),
        ({"op": "matmul", "shape": [129, 193, 257], "bias": True, "activation": "gelu"}, 4, True),
        ({"op": "matmul", "shape": [511, 33, 129], "transpose": True}, 4, True),
    ],
)
def test_splitk_gemm_gpu_and_cuda_graph(dtype, case, split_arg, expect_split):
    from triton_ops_lab.kernels.matmul import prepare_matmul

    case = {**case, "dtype": dtype}
    args, _ = make_inputs(case, "cuda")
    expected = oracle(case, args, None)
    fn = prepare_matmul(*args, activation=case.get("activation"), split_k=split_arg)
    if expect_split:
        assert fn.split_k >= 2
    else:
        assert fn.split_k == 1
    first, second = fn(), fn()
    assert first.data_ptr() != second.data_ptr()
    assert compare(first, expected, "matmul", dtype)["passed"]
    assert compare(second, expected, "matmul", dtype)["passed"]
    measure(fn, dict(mode="cuda_graph", warmup=3, samples=3, repeats=3), expected, case)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize(
    "case",
    [
        {"op": "conv2d", "shape": [1, 8, 31, 29, 16, 1], "stride": 2, "padding": 1},
        {
            "op": "conv2d",
            "shape": [1, 8, 31, 29, 16, 1],
            "stride": 2,
            "padding": 1,
            "activation": "relu",
        },
        {
            "op": "conv2d",
            "shape": [1, 16, 32, 32, 32, 3],
            "stride": 1,
            "padding": 1,
            "activation": "relu",
        },
        {
            "op": "conv2d",
            "shape": [2, 16, 17, 19, 32, 3],
            "stride": 2,
            "padding": 1,
            "activation": "relu",
        },
        {
            "op": "conv2d",
            "shape": [1, 64, 16, 16, 32, 3],
            "stride": 1,
            "padding": 1,
            "activation": "relu",
        },
    ],
)
def test_conv2d_fast_paths_nhwc_and_relu_gpu(dtype, case):
    from triton_ops_lab.kernels.conv2d import pack_weight_khwc, prepare_conv2d_nhwc

    case = {**case, "dtype": dtype}
    args, _ = make_inputs(case, "cuda")
    expected = oracle(case, args, None)

    fn_nchw = make_callable(case, args, None, "triton_prepared")
    assert compare(fn_nchw(), expected, "conv2d", dtype)["passed"]
    measure(fn_nchw, dict(mode="cuda_graph", warmup=3, samples=3, repeats=3), expected, case)

    x_nhwc = args[0].permute(0, 2, 3, 1).contiguous()
    w_khwc = pack_weight_khwc(args[1])
    fn_nhwc = prepare_conv2d_nhwc(
        x_nhwc,
        w_khwc,
        stride=case["stride"],
        padding=case["padding"],
        activation=case.get("activation"),
    )
    out_nhwc = fn_nhwc().permute(0, 3, 1, 2).contiguous()
    assert compare(out_nhwc, expected, "conv2d", dtype)["passed"]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_tinycnn_fused_relu_gpu_and_cuda_graph(dtype):
    case = {"op": "cnn", "shape": [1, 3, 31, 29], "dtype": dtype}
    args, model = make_inputs(case, "cuda")
    expected = oracle(case, args, model)
    fn = make_callable(case, args, model, "triton_fixed")
    assert compare(fn(), expected, "cnn", dtype)["passed"]
    measure(fn, dict(mode="cuda_graph", warmup=3, samples=3, repeats=3), expected, case)
