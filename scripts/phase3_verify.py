"""Phase 3 A10/L4/A100 verification & Triton 3.4.0 final seal suite.

Run on a Linux CUDA host (A10 sm_86, L4 sm_89, or A100 sm_80):
    uv run --frozen python scripts/phase3_verify.py
    uv run --frozen python scripts/phase3_verify.py --full-sanitizer
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import torch
import torch.nn.functional as F

from triton_ops_lab.artifacts import environment, new_run, output_root, write_json
from triton_ops_lab.benchmarks.cases import make_callable, make_inputs, oracle
from triton_ops_lab.benchmarks.runner import measure
from triton_ops_lab.checks import check
from triton_ops_lab.kernels.attention import prepare_attention as kernel_prepare_attention
from triton_ops_lab.kernels.layernorm import (
    prepare_layernorm as kernel_prepare_layernorm,
    prepare_residual_layernorm as kernel_prepare_residual_layernorm,
)
from triton_ops_lab.kernels.matmul import prepare_matmul as kernel_prepare_matmul
from triton_ops_lab.models import prepare_tiny_transformer
from triton_ops_lab.ops import require_cuda
from triton_ops_lab.policy import FrozenPolicy
from triton_ops_lab.policy_v2 import detect_arch, prune_candidates
from triton_ops_lab.resource_audit import sanitizer_result
from triton_ops_lab.validation import compare


def find_cuda_tool(name):
    found = shutil.which(name)
    if found:
        return found
    for pattern in (
        f"cuda*/bin/{name}",
        f"cuda*/compute-sanitizer/{name}",
    ):
        for candidate in sorted(Path("/usr/local").glob(pattern), reverse=True):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


def inspect_ir_and_sass(capture_dir, cuobjdump):
    """Audit captured PTX and SASS for Phase 3 targets (f64_ops=0, LDG.128, MUFU.RSQ, spills)."""
    summary = {}
    for res_file in sorted(capture_dir.glob("*/*/resources.json")):
        folder = res_file.parent
        label = folder.parent.name + "/" + folder.name
        res = json.loads(res_file.read_text())
        ptx_path = folder / "kernel.ptx"
        cubin_path = folder / "kernel.cubin"
        ptx_text = ptx_path.read_text() if ptx_path.is_file() else ""
        sass_text = ""
        if cuobjdump and cubin_path.is_file():
            proc = subprocess.run(
                [cuobjdump, "--dump-sass", str(cubin_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            sass_text = proc.stdout
            (folder / "kernel.sass").write_text(sass_text)
        summary[label] = {
            "registers": res.get("registers"),
            "spills": res.get("spills"),
            "shared_bytes": (res.get("compiler_metadata") or {}).get("shared"),
            "ptx": {
                "ex2_approx": len(re.findall(r"ex2\.approx", ptx_text)),
                "tanh_approx_f32": len(re.findall(r"tanh\.approx\.f32", ptx_text)),
                "rsqrt_approx": len(re.findall(r"rsqrt\.approx", ptx_text)),
                "ld_global_v4": len(re.findall(r"ld\.global[^\n]*\.v4\.", ptx_text)),
                "st_global_v4": len(re.findall(r"st\.global[^\n]*\.v4\.", ptx_text)),
                "cp_async": len(re.findall(r"cp\.async", ptx_text)),
                "f64_ops": len(re.findall(r"\b(?:add|mul|fma|div|cvt)\.[^\s;]*\.f64\b", ptx_text)),
            },
            "sass": {
                "available": bool(sass_text),
                "MUFU_EX2": len(re.findall(r"MUFU\.EX2", sass_text)),
                "MUFU_TANH": len(re.findall(r"MUFU\.TANH", sass_text)),
                "MUFU_RSQ": len(re.findall(r"MUFU\.RSQ", sass_text)),
                "LDG_128": len(re.findall(r"LDG(?:\.E)?[^\n]*\.128", sass_text)),
                "LDGSTS_128": len(re.findall(r"LDGSTS(?:\.E)?[^\n]*\.128", sass_text)),
                "STG_128": len(re.findall(r"STG(?:\.E)?[^\n]*\.128", sass_text)),
                "DFMA_DMUL_DADD": len(re.findall(r"\b(?:DFMA|DMUL|DADD)\b", sass_text)),
            },
        }
    return summary


def run_capture_audit(path, cuobjdump, policy):
    capture_root = path / "ir-capture"
    capture_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)

    # 1. LayerNorm & Residual+LayerNorm
    x_ln = torch.randn((127, 64), device="cuda", dtype=torch.float16)
    r_ln = torch.randn((127, 64), device="cuda", dtype=torch.float16)

    ln_dir = capture_root / "layernorm-fp16"
    ln_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(ln_dir)
    try:
        fn_ln = kernel_prepare_layernorm(x_ln)
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    acc = compare(fn_ln(), F.layer_norm(x_ln.float(), (64,)), "default", "float16")
    if not acc["passed"]:
        raise RuntimeError(f"LayerNorm capture correctness failed: {acc}")

    rln_dir = capture_root / "residual-layernorm-fp16"
    rln_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(rln_dir)
    try:
        fn_rln = kernel_prepare_residual_layernorm(x_ln, r_ln)
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    y_rln, h_rln = fn_rln()
    h_exp = (x_ln + r_ln)
    y_exp = F.layer_norm(h_exp.float(), (64,))
    if not compare(h_rln, h_exp.float(), "default", "float16")["passed"]:
        raise RuntimeError("Residual+LayerNorm residual stream accuracy failed")
    if not compare(y_rln, y_exp, "default", "float16")["passed"]:
        raise RuntimeError("Residual+LayerNorm normalized output accuracy failed")

    # 2. Matmul + Residual epilogue
    a = torch.randn((127, 64), device="cuda", dtype=torch.float16)
    b = torch.randn((64, 64), device="cuda", dtype=torch.float16)
    res = torch.randn((127, 64), device="cuda", dtype=torch.float16)
    mm_dir = capture_root / "gemm-residual-fp16"
    mm_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(mm_dir)
    try:
        fn_mm = kernel_prepare_matmul(a, b, residual=res)
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    if not compare(fn_mm(), a.float() @ b.float() + res.float(), "matmul", "float16")["passed"]:
        raise RuntimeError("Matmul+Residual capture correctness failed")

    # 3. Strided Attention (zero-copy qkv slice + BNHD output)
    qkv = torch.randn((1, 127, 3, 2, 32), device="cuda", dtype=torch.float16)
    q = qkv[:, :, 0].transpose(1, 2)
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)
    attn_dir = capture_root / "attn-strided-bnhd-fp16"
    attn_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(attn_dir)
    try:
        fn_attn = kernel_prepare_attention(q, k, v, causal=True, out_layout="bnhd")
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    expected_attn = F.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=True
    )
    if not compare(fn_attn(), expected_attn, "attention", "float16")["passed"]:
        raise RuntimeError("Strided Attention capture correctness failed")

    # 4. Full TinyTransformer prepared capture
    tt_case = dict(id="tt-capture", op="transformer", shape=[1, 127, 64], dtype="float16")
    args, model = make_inputs(tt_case, "cuda", seed=2026)
    plan = model.make_plan(tt_case["shape"], tt_case["dtype"], policy)
    tt_dir = capture_root / "tinytransformer-prepared-fp16"
    tt_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(tt_dir)
    try:
        fn_tt = prepare_tiny_transformer(model, args[0], plan=plan)
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    expected_tt = oracle(tt_case, args, model)
    acc_tt = compare(fn_tt(), expected_tt, "transformer", "float16")
    if not acc_tt["passed"]:
        raise RuntimeError(f"TinyTransformer prepared capture correctness failed: {acc_tt}")

    return inspect_ir_and_sass(capture_root, cuobjdump)


def run_tiny_models_benchmarks(policy):
    """Paired FP16/BF16 Event & Graph benchmarks for TinyTransformer & TinyCNN."""
    output = {}
    for mode in ("cuda_event", "cuda_graph"):
        timing = dict(mode=mode, warmup=10, samples=25, repeats=10)
        rows = []
        for dtype in ("float16", "bfloat16"):
            tt_case = dict(
                id=f"tinytransformer-{dtype}",
                op="transformer",
                shape=[1, 127, 64],
                dtype=dtype,
            )
            args, model = make_inputs(tt_case, "cuda", seed=2026)
            expected = oracle(tt_case, args, model)
            row = {"case_id": tt_case["id"], "mode": mode, "dtype": dtype}
            for backend in ("torch", "compile_mm_compat", "triton_rule", "triton_prepared_rule"):
                fn = make_callable(tt_case, args, model, backend, policy=policy)
                acc = compare(fn(), expected, "transformer", dtype)
                if not acc["passed"]:
                    raise RuntimeError(
                        f"TinyTransformer accuracy failed for {dtype} {backend}: {acc}"
                    )
                m = measure(fn, timing, expected, tt_case)
                row[backend] = {
                    "median_ms": m["median_ms"],
                    "p20_ms": m["p20_ms"],
                    "p80_ms": m["p80_ms"],
                    "max_abs": acc["max_abs"],
                }
                if backend == "triton_prepared_rule":
                    row["prepared_kernel_count"] = getattr(fn, "kernel_count", None)
            row["speedup_prepared_vs_compile_mm_compat"] = (
                row["compile_mm_compat"]["median_ms"] / row["triton_prepared_rule"]["median_ms"]
            )
            row["speedup_prepared_vs_torch"] = (
                row["torch"]["median_ms"] / row["triton_prepared_rule"]["median_ms"]
            )
            row["speedup_eager_vs_compile_mm_compat"] = (
                row["compile_mm_compat"]["median_ms"] / row["triton_rule"]["median_ms"]
            )
            rows.append(row)

            cnn_case = dict(
                id=f"tinycnn-{dtype}",
                op="cnn",
                shape=[1, 3, 31, 29],
                dtype=dtype,
            )
            c_args, c_model = make_inputs(cnn_case, "cuda", seed=2026)
            c_expected = oracle(cnn_case, c_args, c_model)
            c_row = {"case_id": cnn_case["id"], "mode": mode, "dtype": dtype}
            for backend in ("torch", "compile", "triton_rule", "triton_prepared_rule"):
                fn = make_callable(cnn_case, c_args, c_model, backend, policy=policy)
                acc = compare(fn(), c_expected, "cnn", dtype)
                if not acc["passed"]:
                    raise RuntimeError(f"TinyCNN accuracy failed for {dtype} {backend}: {acc}")
                m = measure(fn, timing, c_expected, cnn_case)
                c_row[backend] = {
                    "median_ms": m["median_ms"],
                    "p20_ms": m["p20_ms"],
                    "p80_ms": m["p80_ms"],
                    "max_abs": acc["max_abs"],
                }
            c_row["speedup_prepared_vs_compile"] = (
                c_row["compile"]["median_ms"] / c_row["triton_prepared_rule"]["median_ms"]
            )
            c_row["speedup_prepared_vs_torch"] = (
                c_row["torch"]["median_ms"] / c_row["triton_prepared_rule"]["median_ms"]
            )
            rows.append(c_row)
        output[mode] = rows
    return output


def run_triton_op_compile_audit():
    """Verify torch.library.triton_op + torch.compile(fullgraph=True) & CUDA Graph capture."""
    import triton_ops_lab.triton_ops  # noqa: F401 - registers torch.ops.triton_ops_lab.*

    torch.manual_seed(2026)
    results = {}

    # 1. Composite block using all registered triton_op ops under fullgraph=True
    x = torch.randn((1, 127, 64), device="cuda", dtype=torch.float16)
    w_qkv = torch.randn((64, 192), device="cuda", dtype=torch.float16) / 8.0
    w_proj = torch.randn((64, 64), device="cuda", dtype=torch.float16) / 8.0
    w_conv = torch.randn((8, 3, 3, 3), device="cuda", dtype=torch.float16) / 5.0
    img = torch.randn((1, 3, 16, 16), device="cuda", dtype=torch.float16)

    def composite_transformer_block(inp, wq, wp):
        b, n, d = inp.shape
        x2 = inp.reshape(b * n, d)
        z = torch.ops.triton_ops_lab.layernorm(x2)
        qkv = torch.ops.triton_ops_lab.matmul(z, wq).view(b, n, 3, 2, 32)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        a = torch.ops.triton_ops_lab.attention(q, k, v, True, True).reshape(b * n, d)
        out = torch.ops.triton_ops_lab.matmul(a, wp, None, x2)
        return out.view(b, n, d)

    compiled_block = torch.compile(composite_transformer_block, fullgraph=True)
    y_compiled = compiled_block(x, w_qkv, w_proj)
    y_eager = composite_transformer_block(x, w_qkv, w_proj)
    acc_block = compare(y_compiled, y_eager.float(), "transformer", "float16")
    if not acc_block["passed"]:
        raise RuntimeError(f"triton_op fullgraph transformer block failed: {acc_block}")

    # CUDA Graph replay of compiled triton_op block
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_graph = compiled_block(x, w_qkv, w_proj)
    g.replay()
    torch.cuda.synchronize()
    acc_graph = compare(y_graph, y_eager.float(), "transformer", "float16")
    if not acc_graph["passed"]:
        raise RuntimeError(f"triton_op CUDA Graph replay failed: {acc_graph}")

    compiled_conv = torch.compile(
        lambda inp, w: torch.ops.triton_ops_lab.conv2d(inp, w, 1, 1, "relu"),
        fullgraph=True,
    )
    y_conv = compiled_conv(img, w_conv)
    acc_conv = compare(y_conv, F.relu(F.conv2d(img.float(), w_conv.float(), padding=1)), "conv2d", "float16")
    if not acc_conv["passed"]:
        raise RuntimeError(f"triton_op fullgraph conv2d failed: {acc_conv}")

    results["composite_fullgraph"] = {"passed": True, "max_abs": acc_block["max_abs"]}
    results["composite_cuda_graph"] = {"passed": True, "max_abs": acc_graph["max_abs"]}
    results["conv2d_fullgraph"] = {"passed": True, "max_abs": acc_conv["max_abs"]}
    return results


def run_policy_v2_arch_audit():
    """Verify architecture- & protocol-pruned pools execute cleanly on live GPU."""
    arch = detect_arch()
    audit = {"detected_arch": arch, "protocols": {}}
    test_cases = [
        dict(op="matmul", shape=[127, 192, 64], dtype="float16"),
        dict(op="attention", shape=[1, 2, 127, 32], causal=True, dtype="float16"),
        dict(op="conv2d", shape=[1, 8, 31, 29, 16, 3], stride=1, padding=1, dtype="float16"),
    ]
    for protocol in ("cuda_event", "cuda_graph"):
        proto_rows = []
        for case in test_cases:
            pool = prune_candidates(case["op"], case["shape"], arch=arch, protocol=protocol)
            args, _ = make_inputs(case, "cuda", seed=2026)
            expected = oracle(case, args, None)
            for cfg in pool:
                fn = make_callable(case, args, None, "triton_prepared", config=cfg)
                acc = compare(fn(), expected, case["op"], case["dtype"])
                if not acc["passed"]:
                    raise RuntimeError(
                        f"policy-v2 pruned candidate failed ({arch}/{protocol}/{case['op']}): {cfg} -> {acc}"
                    )
            proto_rows.append({"op": case["op"], "pool_size": len(pool), "pool": pool})
        audit["protocols"][protocol] = proto_rows
    return audit


def run_sanitizers(path, full=False):
    tool = find_cuda_tool("compute-sanitizer")
    if not tool:
        return {"status": "unavailable", "reason": "compute-sanitizer not found"}
    tools_to_run = ["memcheck", "racecheck", "initcheck", "synccheck"] if full else ["memcheck"]
    results = {}
    env = dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS="1")
    env.pop("TRITON_LAB_CAPTURE_DIR", None)
    for subtool in tools_to_run:
        log_file = path / f"sanitizer-{subtool}.log"
        cmd = [
            tool,
            "--tool",
            subtool,
            "--error-exitcode",
            "1",
            "--target-processes",
            "all",
            "--launch-timeout",
            "180",
            sys.executable,
            "-m",
            "pytest",
            "-m",
            "gpu",
            "-q",
        ]
        with log_file.open("w") as log:
            proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        results[subtool] = sanitizer_result(proc.returncode, log_file.read_text())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root")
    parser.add_argument("--skip-sanitizer", action="store_true")
    parser.add_argument("--full-sanitizer", action="store_true")
    args = parser.parse_args()

    require_cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    root = output_root(args.output_root)
    path = new_run(root, "phase3-verify")
    policy = FrozenPolicy.load(Path(__file__).resolve().parents[1] / "configs/policy-v1.json")
    cuobjdump = find_cuda_tool("cuobjdump")

    print("[1/6] Running triton-lab check --device cuda ...", flush=True)
    smoke = check("cuda")
    if not all(r["passed"] for r in smoke):
        write_json(path / "smoke-failed.json", smoke)
        raise RuntimeError("CUDA smoke correctness gate failed")

    print("[2/6] Running Phase 3 PTX/SASS (f64_ops=0 / LDG.128 / MUFU.RSQ) audit ...", flush=True)
    ir_audit = run_capture_audit(path, cuobjdump, policy)

    print("[3/6] Running TinyTransformer & TinyCNN FP16/BF16 Event & Graph benchmarks ...", flush=True)
    models_bench = run_tiny_models_benchmarks(policy)

    print("[4/6] Running torch.library.triton_op fullgraph=True + CUDA Graph audit ...", flush=True)
    triton_op_audit = run_triton_op_compile_audit()

    print("[5/6] Running architecture-aware policy-v2 candidate pool audit ...", flush=True)
    policy_v2_audit = run_policy_v2_arch_audit()

    if args.skip_sanitizer:
        san = {"status": "skipped"}
    else:
        mode_str = "memcheck+racecheck+initcheck+synccheck" if args.full_sanitizer else "memcheck"
        print(f"[6/6] Running compute-sanitizer ({mode_str}) ...", flush=True)
        san = run_sanitizers(path, full=args.full_sanitizer)

    summary = {
        "phase": "Phase 3",
        "environment": environment(),
        "smoke_passed": len(smoke),
        "ir_and_sass_audit": ir_audit,
        "tiny_models_benchmarks": models_bench,
        "triton_op_audit": triton_op_audit,
        "policy_v2_audit": policy_v2_audit,
        "sanitizer": san,
    }
    out_file = path / "phase3-verification-summary.json"
    write_json(out_file, summary)
    print(f"PHASE3_VERIFY_COMPLETE: {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
