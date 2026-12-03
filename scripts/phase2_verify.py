"""Phase 2 A10/L4/A100 verification suite: Split-KV, Split-K, Conv2D/TinyCNN, SASS/LDG.128 & memcheck.

Run on a Linux CUDA host (A10 sm_86, L4 sm_89, or A100 sm_80):
    uv run --frozen python scripts/phase2_verify.py
    uv run --frozen python scripts/phase2_verify.py --full-sanitizer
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
from triton_ops_lab.kernels.conv2d import (
    pack_weight_khwc,
    prepare_conv2d as kernel_prepare_conv2d,
    prepare_conv2d_nhwc,
)
from triton_ops_lab.kernels.matmul import prepare_matmul as kernel_prepare_matmul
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
    """Audit captured PTX and SASS for Phase 2 targets (LDG.128, STG.128, div/rem, FP64, spills)."""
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
                "st_global_v4": len(re.findall(r"st\.global[^\n]*\.v4\.", ptx_text)),
                "cp_async": len(re.findall(r"cp\.async", ptx_text)),
                "div_rem_int": len(re.findall(r"\b(?:div|rem)\.(?:s32|u32|s64|u64)\b", ptx_text)),
                "f64_ops": len(re.findall(r"\b(?:add|mul|fma|div|cvt)\.[^\s;]*\.f64\b", ptx_text)),
            },
            "sass": {
                "available": bool(sass_text),
                "MUFU_EX2": len(re.findall(r"MUFU\.EX2", sass_text)),
                "MUFU_TANH": len(re.findall(r"MUFU\.TANH", sass_text)),
                "LDG_128": len(re.findall(r"LDG(?:\.E)?[^\n]*\.128", sass_text)),
                "LDGSTS_128": len(re.findall(r"LDGSTS(?:\.E)?[^\n]*\.128", sass_text)),
                "STG_128": len(re.findall(r"STG(?:\.E)?[^\n]*\.128", sass_text)),
                "DFMA_DMUL_DADD": len(re.findall(r"\b(?:DFMA|DMUL|DADD)\b", sass_text)),
            },
        }
    return summary


def run_capture_audit(path, cuobjdump):
    capture_root = path / "ir-capture"
    capture_root.mkdir(parents=True, exist_ok=True)

    # 1. Split-KV FlashDecoding (short stays single-stage under auto; medium auto-splits)
    for name, case, split_arg in (
        (
            "attn-splitkv-short-fp16",
            dict(op="attention", shape=[1, 2, 65, 32], causal=False, dtype="float16"),
            "auto",
        ),
        (
            "attn-splitkv-med-fp16",
            dict(op="attention", shape=[1, 2, 257, 64], causal=True, dtype="float16"),
            "auto",
        ),
    ):
        target = capture_root / name
        target.mkdir(parents=True, exist_ok=True)
        args, _ = make_inputs(case, "cuda", seed=2026)
        expected = oracle(case, args, None)
        os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            fn = kernel_prepare_attention(*args, causal=case["causal"], split_kv=split_arg)
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        acc = compare(fn(), expected, "attention", "float16")
        if not acc["passed"]:
            raise RuntimeError(f"Capture correctness failed for {name}: {acc}")

    # 2. Split-K GEMM (skinny auto-splits; fused tail stays single-stage under auto)
    for name, case in (
        (
            "gemm-splitk-skinny-fp16",
            dict(op="matmul", shape=[16, 512, 256], dtype="float16"),
        ),
        (
            "gemm-splitk-fused-fp16",
            dict(op="matmul", shape=[129, 193, 257], bias=True, activation="gelu", dtype="float16"),
        ),
    ):
        target = capture_root / name
        target.mkdir(parents=True, exist_ok=True)
        args, _ = make_inputs(case, "cuda", seed=2026)
        expected = oracle(case, args, None)
        os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            fn = kernel_prepare_matmul(
                *args, activation=case.get("activation"), split_k="auto"
            )
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        acc = compare(fn(), expected, "matmul", "float16")
        if not acc["passed"]:
            raise RuntimeError(f"Capture correctness failed for {name}: {acc}")

    # 3. Conv2D 1x1 NCHW, 3x3 NCHW (+ReLU), and 3x3 NHWC 16B-aligned (+ReLU)
    for name, case in (
        (
            "conv1x1-s2p1-fp16",
            dict(op="conv2d", shape=[1, 8, 31, 29, 16, 1], stride=2, padding=1, dtype="float16"),
        ),
        (
            "conv3x3-nchw-relu-fp16",
            dict(
                op="conv2d",
                shape=[1, 16, 32, 32, 32, 3],
                stride=1,
                padding=1,
                activation="relu",
                dtype="float16",
            ),
        ),
    ):
        target = capture_root / name
        target.mkdir(parents=True, exist_ok=True)
        args, _ = make_inputs(case, "cuda", seed=2026)
        expected = oracle(case, args, None)
        os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            fn = kernel_prepare_conv2d(
                *args,
                stride=case["stride"],
                padding=case["padding"],
                activation=case.get("activation"),
            )
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        acc = compare(fn(), expected, "conv2d", "float16")
        if not acc["passed"]:
            raise RuntimeError(f"Capture correctness failed for {name}: {acc}")

    # NHWC 16B-aligned 3x3 + ReLU capture
    nhwc_target = capture_root / "conv3x3-nhwc-relu-fp16"
    nhwc_target.mkdir(parents=True, exist_ok=True)
    c_case = dict(
        op="conv2d",
        shape=[1, 16, 32, 32, 32, 3],
        stride=1,
        padding=1,
        activation="relu",
        dtype="float16",
    )
    (x, w), _ = make_inputs(c_case, "cuda", seed=2026)
    expected_nchw = F.relu(F.conv2d(x.float(), w.float(), stride=1, padding=1))
    x_nhwc = x.permute(0, 2, 3, 1).contiguous()
    w_khwc = pack_weight_khwc(w)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(nhwc_target)
    try:
        fn_nhwc = prepare_conv2d_nhwc(x_nhwc, w_khwc, stride=1, padding=1, activation="relu")
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    out_nchw = fn_nhwc().permute(0, 3, 1, 2).contiguous()
    acc_nhwc = compare(out_nchw, expected_nchw, "conv2d", "float16")
    if not acc_nhwc["passed"]:
        raise RuntimeError(f"NHWC capture correctness failed: {acc_nhwc}")

    return inspect_ir_and_sass(capture_root, cuobjdump)


def run_splitkv_and_fa4_ab(policy):
    """Paired A/B for Split-KV FlashDecoding and FA4 conditional rescaling (tau=8.0)."""
    output = {}
    for mode in ("cuda_event", "cuda_graph"):
        timing = dict(mode=mode, warmup=10, samples=25, repeats=10)
        rows = []
        # Split-KV A/B on short/medium shapes
        for case in (
            dict(
                id="attn-short-fp16",
                op="attention",
                shape=[1, 2, 65, 32],
                causal=False,
                dtype="float16",
            ),
            dict(
                id="attn-med-fp16",
                op="attention",
                shape=[1, 2, 257, 64],
                causal=True,
                dtype="float16",
            ),
        ):
            args, _ = make_inputs(case, "cuda", seed=2026)
            expected = oracle(case, args, None)
            cfg = policy.choose(case)
            fn_sdpa = make_callable(case, args, None, "sdpa_flash")
            fn_single = kernel_prepare_attention(
                *args, causal=case["causal"], config=cfg, split_kv=1
            )
            fn_split = kernel_prepare_attention(
                *args, causal=case["causal"], config=cfg, split_kv="auto"
            )
            row = {
                "case_id": case["id"],
                "mode": mode,
                "num_splits": fn_split.num_splits,
            }
            for label, fn in (
                ("sdpa_flash", fn_sdpa),
                ("single_stage", fn_single),
                ("split_kv", fn_split),
            ):
                acc = compare(fn(), expected, "attention", case["dtype"])
                if not acc["passed"]:
                    raise RuntimeError(f"Attention accuracy failed for {case['id']} {label}: {acc}")
                m = measure(fn, timing, expected, case)
                row[label] = {
                    "median_ms": m["median_ms"],
                    "p20_ms": m["p20_ms"],
                    "p80_ms": m["p80_ms"],
                    "max_abs": acc["max_abs"],
                }
            row["speedup_splitkv_vs_sdpa"] = (
                row["sdpa_flash"]["median_ms"] / row["split_kv"]["median_ms"]
            )
            row["speedup_splitkv_vs_single"] = (
                row["single_stage"]["median_ms"] / row["split_kv"]["median_ms"]
            )
            rows.append(row)

        # FA4 conditional rescaling ablation on long sequence [1, 2, 2048, 128]
        long_case = dict(
            id="attn-long-fa4-ablation-fp16",
            op="attention",
            shape=[1, 2, 2048, 128],
            causal=False,
            dtype="float16",
        )
        args, _ = make_inputs(long_case, "cuda", seed=2026)
        expected = oracle(long_case, args, None)
        cfg = policy.choose(long_case)
        fn_sdpa = make_callable(long_case, args, None, "sdpa_flash")
        fn_base = kernel_prepare_attention(*args, causal=False, config=cfg, split_kv=1, rescale_tau=0.0)
        fn_fa4 = kernel_prepare_attention(*args, causal=False, config=cfg, split_kv=1, rescale_tau=8.0)
        fa4_row = {"case_id": long_case["id"], "mode": mode, "tau": 8.0}
        for label, fn in (("sdpa_flash", fn_sdpa), ("base_exp2", fn_base), ("fa4_tau8", fn_fa4)):
            acc = compare(fn(), expected, "attention", "float16")
            if not acc["passed"]:
                raise RuntimeError(f"FA4 ablation accuracy failed for {label}: {acc}")
            m = measure(fn, timing, expected, long_case)
            fa4_row[label] = {
                "median_ms": m["median_ms"],
                "p20_ms": m["p20_ms"],
                "p80_ms": m["p80_ms"],
                "max_abs": acc["max_abs"],
            }
        fa4_row["speedup_fa4_vs_base"] = (
            fa4_row["base_exp2"]["median_ms"] / fa4_row["fa4_tau8"]["median_ms"]
        )
        fa4_row["speedup_fa4_vs_sdpa"] = (
            fa4_row["sdpa_flash"]["median_ms"] / fa4_row["fa4_tau8"]["median_ms"]
        )
        rows.append(fa4_row)
        output[mode] = rows
    return output


def run_splitk_gemm_ab(policy):
    """Paired A/B for Split-K GEMM on small/narrow target shapes."""
    cases = [
        dict(id="gemm-square-fp16", op="matmul", shape=[256, 256, 256], dtype="float16"),
        dict(id="gemm-skinny-fp16", op="matmul", shape=[16, 512, 256], dtype="float16"),
        dict(
            id="gemm-fused-fp16",
            op="matmul",
            shape=[129, 193, 257],
            bias=True,
            activation="gelu",
            dtype="float16",
        ),
        dict(
            id="gemm-tall-fp16",
            op="matmul",
            shape=[511, 33, 129],
            transpose=True,
            dtype="float16",
        ),
    ]
    output = {}
    for mode in ("cuda_event", "cuda_graph"):
        timing = dict(mode=mode, warmup=10, samples=25, repeats=10)
        rows = []
        for case in cases:
            args, _ = make_inputs(case, "cuda", seed=2026)
            expected = oracle(case, args, None)
            cfg = policy.choose(case)
            fn_torch = make_callable(case, args, None, "torch")
            fn_single = kernel_prepare_matmul(
                *args, activation=case.get("activation"), config=cfg, split_k=1
            )
            fn_splitk = kernel_prepare_matmul(
                *args, activation=case.get("activation"), config=cfg, split_k="auto"
            )
            row = {"case_id": case["id"], "mode": mode, "split_k": fn_splitk.split_k}
            for label, fn in (
                ("torch", fn_torch),
                ("single_stage", fn_single),
                ("split_k", fn_splitk),
            ):
                acc = compare(fn(), expected, "matmul", case["dtype"])
                if not acc["passed"]:
                    raise RuntimeError(f"GEMM accuracy failed for {case['id']} {label}: {acc}")
                m = measure(fn, timing, expected, case)
                row[label] = {
                    "median_ms": m["median_ms"],
                    "p20_ms": m["p20_ms"],
                    "p80_ms": m["p80_ms"],
                    "max_abs": acc["max_abs"],
                }
            row["speedup_splitk_vs_torch"] = (
                row["torch"]["median_ms"] / row["split_k"]["median_ms"]
            )
            row["speedup_splitk_vs_single"] = (
                row["single_stage"]["median_ms"] / row["split_k"]["median_ms"]
            )
            rows.append(row)
        output[mode] = rows
    return output


def run_conv_and_cnn_benchmarks(policy):
    """Paired benchmarks for Conv2D 1x1/3x3 (NCHW + NHWC + ReLU fusion) and TinyCNN."""
    output = {}
    for mode in ("cuda_event", "cuda_graph"):
        timing = dict(mode=mode, warmup=10, samples=25, repeats=10)
        rows = []
        for case in (
            dict(
                id="conv1-fp16",
                op="conv2d",
                shape=[1, 8, 31, 29, 16, 1],
                stride=2,
                padding=1,
                dtype="float16",
            ),
            dict(
                id="conv3-fp16",
                op="conv2d",
                shape=[1, 16, 32, 32, 32, 3],
                stride=1,
                padding=1,
                dtype="float16",
            ),
            dict(
                id="conv3-relu-fp16",
                op="conv2d",
                shape=[1, 16, 32, 32, 32, 3],
                stride=1,
                padding=1,
                activation="relu",
                dtype="float16",
            ),
        ):
            args, _ = make_inputs(case, "cuda", seed=2026)
            expected = oracle(case, args, None)
            cfg = policy.choose(case)
            fn_torch = make_callable(case, args, None, "torch")
            fn_nchw = make_callable(case, args, None, "triton_prepared_rule", policy=policy)
            x_nhwc = args[0].permute(0, 2, 3, 1).contiguous()
            w_khwc = pack_weight_khwc(args[1])
            fn_nhwc = prepare_conv2d_nhwc(
                x_nhwc,
                w_khwc,
                stride=case["stride"],
                padding=case["padding"],
                config=cfg,
                activation=case.get("activation"),
            )
            row = {"case_id": case["id"], "mode": mode}
            for label, fn in (("torch", fn_torch), ("triton_nchw_prepared", fn_nchw)):
                acc = compare(fn(), expected, "conv2d", case["dtype"])
                if not acc["passed"]:
                    raise RuntimeError(f"Conv accuracy failed for {case['id']} {label}: {acc}")
                m = measure(fn, timing, expected, case)
                row[label] = {
                    "median_ms": m["median_ms"],
                    "p20_ms": m["p20_ms"],
                    "p80_ms": m["p80_ms"],
                    "max_abs": acc["max_abs"],
                }
            # NHWC accuracy check (permute back to NCHW once outside timing)
            acc_nhwc = compare(
                fn_nhwc().permute(0, 3, 1, 2).contiguous(), expected, "conv2d", case["dtype"]
            )
            if not acc_nhwc["passed"]:
                raise RuntimeError(f"Conv NHWC accuracy failed for {case['id']}: {acc_nhwc}")
            expected_nhwc = expected.permute(0, 2, 3, 1).contiguous()
            m_nhwc = measure(fn_nhwc, timing, expected_nhwc, case)
            row["triton_nhwc_prepared"] = {
                "median_ms": m_nhwc["median_ms"],
                "p20_ms": m_nhwc["p20_ms"],
                "p80_ms": m_nhwc["p80_ms"],
                "max_abs": acc_nhwc["max_abs"],
            }
            row["speedup_nchw_vs_torch"] = (
                row["torch"]["median_ms"] / row["triton_nchw_prepared"]["median_ms"]
            )
            row["speedup_nhwc_vs_torch"] = (
                row["torch"]["median_ms"] / row["triton_nhwc_prepared"]["median_ms"]
            )
            rows.append(row)

        # TinyCNN end-to-end (with fused ReLU)
        for dtype in ("float16", "bfloat16"):
            cnn_case = dict(
                id=f"tinycnn-{dtype}",
                op="cnn",
                shape=[1, 3, 31, 29],
                dtype=dtype,
            )
            args, model = make_inputs(cnn_case, "cuda", seed=2026)
            expected = oracle(cnn_case, args, model)
            row = {"case_id": cnn_case["id"], "mode": mode}
            for backend in ("torch", "compile", "triton_rule"):
                fn = make_callable(cnn_case, args, model, backend, policy=policy)
                acc = compare(fn(), expected, "cnn", dtype)
                if not acc["passed"]:
                    raise RuntimeError(f"TinyCNN accuracy failed for {dtype} {backend}: {acc}")
                m = measure(fn, timing, expected, cnn_case)
                row[backend] = {
                    "median_ms": m["median_ms"],
                    "p20_ms": m["p20_ms"],
                    "p80_ms": m["p80_ms"],
                    "max_abs": acc["max_abs"],
                }
            row["speedup_triton_vs_torch"] = (
                row["torch"]["median_ms"] / row["triton_rule"]["median_ms"]
            )
            row["speedup_triton_vs_compile"] = (
                row["compile"]["median_ms"] / row["triton_rule"]["median_ms"]
            )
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
    path = new_run(root, "phase2-verify")
    policy = FrozenPolicy.load(Path(__file__).resolve().parents[1] / "configs/policy-v1.json")
    cuobjdump = find_cuda_tool("cuobjdump")

    print("[1/6] Running triton-lab check --device cuda ...", flush=True)
    smoke = check("cuda")
    if not all(r["passed"] for r in smoke):
        write_json(path / "smoke-failed.json", smoke)
        raise RuntimeError("CUDA smoke correctness gate failed")

    print("[2/6] Running Phase 2 PTX/SASS (LDG.128 / div-free / FP64) audit ...", flush=True)
    ir_audit = run_capture_audit(path, cuobjdump)

    print("[3/6] Running Split-KV FlashDecoding & FA4 tau=8.0 A/B (Event & Graph) ...", flush=True)
    attn_ab = run_splitkv_and_fa4_ab(policy)

    print("[4/6] Running Split-K GEMM A/B (Event & Graph) ...", flush=True)
    gemm_ab = run_splitk_gemm_ab(policy)

    print("[5/6] Running Conv2D (1x1/3x3/NHWC/ReLU) & TinyCNN benchmarks (Event & Graph) ...", flush=True)
    conv_bench = run_conv_and_cnn_benchmarks(policy)

    if args.skip_sanitizer:
        san = {"status": "skipped"}
    else:
        print("[6/6] Running compute-sanitizer ...", flush=True)
        san = run_sanitizers(path, full=args.full_sanitizer)

    summary = {
        "phase": "Phase 2",
        "environment": environment(),
        "smoke_passed": len(smoke),
        "ir_and_sass_audit": ir_audit,
        "attention_splitkv_and_fa4_ab": attn_ab,
        "gemm_splitk_ab": gemm_ab,
        "conv2d_and_tinycnn_benchmarks": conv_bench,
        "sanitizer": san,
    }
    out_file = path / "phase2-verification-summary.json"
    write_json(out_file, summary)
    print(f"PHASE2_VERIFY_COMPLETE: {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
