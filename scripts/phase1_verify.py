"""Phase 1 Colab L4/A100 verification suite: correctness, PTX/SASS audit, A/B exp2, paired bench & Sanitizer.

Run on a Linux CUDA host (L4 sm_89 or A100 sm_80):
    uv run --frozen python scripts/phase1_verify.py
    uv run --frozen python scripts/phase1_verify.py --full-sanitizer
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

from triton_ops_lab.artifacts import environment, new_run, output_root, write_json
from triton_ops_lab.benchmarks.cases import make_callable, make_inputs, oracle
from triton_ops_lab.benchmarks.runner import measure
from triton_ops_lab.checks import check
from triton_ops_lab.kernels.attention import prepare_attention as kernel_prepare_attention
from triton_ops_lab.ops import require_cuda
from triton_ops_lab.policy import FrozenPolicy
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
    """Audit captured PTX and SASS for target Phase 1 instructions and FP64 absence."""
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
                "ld_global_v4": len(re.findall(r"ld\.global[^\n]*\.v4\.", ptx_text)),
                "cp_async": len(re.findall(r"cp\.async", ptx_text)),
                "f64_ops": len(re.findall(r"\b(?:add|mul|fma|div|cvt)\.[^\s;]*\.f64\b", ptx_text)),
            },
            "sass": {
                "available": bool(sass_text),
                "MUFU_EX2": len(re.findall(r"MUFU\.EX2", sass_text)),
                "MUFU_TANH": len(re.findall(r"MUFU\.TANH", sass_text)),
                "LDG_128": len(re.findall(r"LDG(?:\.E)?[^\n]*\.128", sass_text)),
                "LDGSTS_128": len(re.findall(r"LDGSTS(?:\.E)?[^\n]*\.128", sass_text)),
                "DFMA_DMUL_DADD": len(re.findall(r"\b(?:DFMA|DMUL|DADD)\b", sass_text)),
            },
        }
    return summary


def run_capture_audit(path, cuobjdump):
    capture_root = path / "ir-capture"
    capture_root.mkdir(parents=True, exist_ok=True)
    targets = [
        (
            "attention-exp2-fp16",
            dict(op="attention", shape=[1, 2, 257, 64], causal=True, dtype="float16"),
            "triton_prepared",
        ),
        (
            "gemm-gelu-evenk-fp16",
            dict(op="matmul", shape=[128, 256, 256], bias=True, activation="gelu", dtype="float16"),
            "triton_prepared",
        ),
        (
            "gemm-gelu-tail-fp16",
            dict(op="matmul", shape=[129, 193, 257], bias=True, activation="gelu", dtype="float16"),
            "triton_prepared",
        ),
        (
            "softmax-small-multirow-fp16",
            dict(op="softmax", shape=[64, 37], dtype="float16"),
            "triton_prepared",
        ),
        (
            "conv3-fp16",
            dict(op="conv2d", shape=[1, 16, 32, 32, 32, 3], stride=1, padding=1, dtype="float16"),
            "triton_prepared",
        ),
    ]
    for name, case, backend in targets:
        target = capture_root / name
        target.mkdir(parents=True, exist_ok=True)
        args, model = make_inputs(case, "cuda", seed=2026)
        expected = oracle(case, args, model)
        os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            fn = make_callable(case, args, model, backend)
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        acc = compare(fn(), expected, case["op"], case["dtype"])
        if not acc["passed"]:
            raise RuntimeError(f"Capture correctness failed for {name}: {acc}")

    # Also capture inline PTX ex2.approx.ftz.f32 variant for side-by-side PTX/SASS comparison.
    ptx_target = capture_root / "attention-ptx-exp2-fp16"
    ptx_target.mkdir(parents=True, exist_ok=True)
    case = dict(op="attention", shape=[1, 2, 257, 64], causal=True, dtype="float16")
    args, _ = make_inputs(case, "cuda", seed=2026)
    expected = oracle(case, args, None)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(ptx_target)
    try:
        fn_ptx = kernel_prepare_attention(*args, causal=True, use_ptx_exp2=True)
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    acc_ptx = compare(fn_ptx(), expected, "attention", "float16")
    if not acc_ptx["passed"]:
        raise RuntimeError(f"PTX exp2 capture correctness failed: {acc_ptx}")

    return inspect_ir_and_sass(capture_root, cuobjdump)


def run_attention_exp2_ab(timing_mode):
    timing = dict(mode=timing_mode, warmup=10, samples=25, repeats=10)
    results = []
    for case in (
        dict(id="attn-short-fp16", op="attention", shape=[1, 2, 65, 32], causal=False, dtype="float16"),
        dict(id="attn-med-fp16", op="attention", shape=[1, 2, 257, 64], causal=True, dtype="float16"),
        dict(id="attn-long-fp16", op="attention", shape=[1, 2, 2048, 128], causal=False, dtype="float16"),
    ):
        args, _ = make_inputs(case, "cuda", seed=2026)
        expected = oracle(case, args, None)
        fn_math = kernel_prepare_attention(*args, causal=case["causal"], use_ptx_exp2=False)
        fn_ptx = kernel_prepare_attention(*args, causal=case["causal"], use_ptx_exp2=True)
        acc_math = compare(fn_math(), expected, "attention", case["dtype"])
        acc_ptx = compare(fn_ptx(), expected, "attention", case["dtype"])
        if not (acc_math["passed"] and acc_ptx["passed"]):
            raise RuntimeError(f"Attention exp2 A/B accuracy failed: {acc_math} / {acc_ptx}")
        m_math = measure(fn_math, timing, expected, case)
        m_ptx = measure(fn_ptx, timing, expected, case)
        results.append(
            {
                "case_id": case["id"],
                "timing_mode": timing_mode,
                "tl_math_exp2_ms": m_math["median_ms"],
                "ptx_ex2_approx_ms": m_ptx["median_ms"],
                "ratio_math_over_ptx": m_math["median_ms"] / m_ptx["median_ms"],
                "max_abs_math": acc_math["max_abs"],
                "max_abs_ptx": acc_ptx["max_abs"],
            }
        )
    return results


def run_paired_benchmarks(policy):
    cases = [
        (
            dict(id="attn-short-fp16", op="attention", shape=[1, 2, 65, 32], causal=False, dtype="float16"),
            ["sdpa_flash", "triton_rule", "triton_prepared_rule"],
        ),
        (
            dict(id="attn-med-fp16", op="attention", shape=[1, 2, 257, 64], causal=True, dtype="float16"),
            ["sdpa_flash", "triton_rule", "triton_prepared_rule"],
        ),
        (
            dict(id="gemm-fused-fp16", op="matmul", shape=[129, 193, 257], bias=True, activation="gelu", dtype="float16"),
            ["torch", "triton_fused", "triton_prepared", "triton_prepared_rule"],
        ),
        (
            dict(id="gemm-square-fp16", op="matmul", shape=[256, 256, 256], dtype="float16"),
            ["torch", "triton_prepared", "triton_prepared_rule"],
        ),
        (
            dict(id="softmax-small-fp16", op="softmax", shape=[64, 37], dtype="float16"),
            ["torch", "triton_fixed", "triton_prepared"],
        ),
        (
            dict(id="conv3-fp16", op="conv2d", shape=[1, 16, 32, 32, 32, 3], stride=1, padding=1, dtype="float16"),
            ["torch", "triton_rule", "triton_prepared_rule"],
        ),
    ]
    output = {}
    for mode in ("cuda_event", "cuda_graph"):
        timing = dict(mode=mode, warmup=10, samples=25, repeats=10)
        rows = []
        for case, backends in cases:
            args, model = make_inputs(case, "cuda", seed=2026)
            expected = oracle(case, args, model)
            row = {"case_id": case["id"], "op": case["op"], "shape": case["shape"], "mode": mode}
            for backend in backends:
                fn = make_callable(case, args, model, backend, policy=policy)
                acc = compare(fn(), expected, case["op"], case["dtype"])
                if not acc["passed"]:
                    raise RuntimeError(f"Benchmark accuracy failed for {case['id']} {backend}: {acc}")
                measured = measure(fn, timing, expected, case)
                row[backend] = {
                    "median_ms": measured["median_ms"],
                    "p20_ms": measured["p20_ms"],
                    "p80_ms": measured["p80_ms"],
                    "max_abs": acc["max_abs"],
                }
            baseline = backends[0]
            base_ms = row[baseline]["median_ms"]
            row["speedups_vs_" + baseline] = {
                b: base_ms / row[b]["median_ms"] for b in backends[1:]
            }
            rows.append(row)
        output[mode] = rows
    return output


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
            "120",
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
    path = new_run(root, "phase1-verify")
    policy = FrozenPolicy.load(Path(__file__).resolve().parents[1] / "configs/policy-v1.json")
    cuobjdump = find_cuda_tool("cuobjdump")

    print("[1/5] Running triton-lab check --device cuda ...", flush=True)
    smoke = check("cuda")
    if not all(r["passed"] for r in smoke):
        write_json(path / "smoke-failed.json", smoke)
        raise RuntimeError("CUDA smoke correctness gate failed")

    print("[2/5] Running PTX/SASS instruction & register audit ...", flush=True)
    ir_audit = run_capture_audit(path, cuobjdump)

    print("[3/5] Running Attention tl.math.exp2 vs PTX ex2.approx.ftz.f32 A/B ...", flush=True)
    exp2_ab = {
        "cuda_event": run_attention_exp2_ab("cuda_event"),
        "cuda_graph": run_attention_exp2_ab("cuda_graph"),
    }

    print("[4/5] Running paired Phase 1 benchmarks (cuda_event & cuda_graph) ...", flush=True)
    bench = run_paired_benchmarks(policy)

    if args.skip_sanitizer:
        san = {"status": "skipped"}
    else:
        print("[5/5] Running compute-sanitizer ...", flush=True)
        san = run_sanitizers(path, full=args.full_sanitizer)

    summary = {
        "phase": "Phase 1",
        "environment": environment(),
        "smoke_passed": len(smoke),
        "ir_and_sass_audit": ir_audit,
        "attention_exp2_ab": exp2_ab,
        "paired_benchmarks": bench,
        "sanitizer": san,
    }
    out_file = path / "phase1-verification-summary.json"
    write_json(out_file, summary)
    print(f"PHASE1_VERIFY_COMPLETE: {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
