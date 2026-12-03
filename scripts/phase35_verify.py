"""Phase 3.5 A10/L4/A100 deep performance sprint verification suite (Triton 3.4.0).

Run on a Linux CUDA host (A10 sm_86, L4 sm_89, or A100 sm_80):
    uv run --frozen python scripts/phase35_verify.py
    uv run --frozen python scripts/phase35_verify.py --skip-freeze-v2
    uv run --frozen python scripts/phase35_verify.py --full-sanitizer
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import torch

from triton_ops_lab.artifacts import environment, new_run, output_root, project_root, write_json
from triton_ops_lab.benchmarks.cases import make_callable, make_inputs, oracle
from triton_ops_lab.benchmarks.runner import measure
from triton_ops_lab.checks import check
from triton_ops_lab.kernels.attention import prepare_attention as kernel_prepare_attention
from triton_ops_lab.models import TinyTransformer, prepare_tiny_transformer
from triton_ops_lab.ops import require_cuda
from triton_ops_lab.policy import FrozenPolicy
from triton_ops_lab.policy_v2 import FrozenPolicyV2, detect_arch
from triton_ops_lab.resource_audit import sanitizer_result
from triton_ops_lab.validation import compare


def find_cuda_tool(name):
    found = shutil.which(name)
    if found:
        return found
    for pattern in (f"cuda*/bin/{name}", f"cuda*/compute-sanitizer/{name}"):
        for candidate in sorted(Path("/usr/local").glob(pattern), reverse=True):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


def inspect_ir_and_sass(capture_dir, cuobjdump):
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


def run_attn_long_ablation(capture_root):
    """Sweep large tiles + prescale_q + transpose_k_load + eviction_policy on [1,2,2048,128]."""
    candidates = [
        ("baseline-32x64-w4s2", dict(bm=32, bn=64, warps=4, stages=2), False, False, "none"),
        ("tile-64x64-w4s2", dict(bm=64, bn=64, warps=4, stages=2), False, False, "none"),
        ("tile-128x32-w4s2", dict(bm=128, bn=32, warps=4, stages=2), False, False, "none"),
        ("tile-128x64-w4s2", dict(bm=128, bn=64, warps=4, stages=2), False, False, "none"),
        ("tile-128x64-w8s2", dict(bm=128, bn=64, warps=8, stages=2), False, False, "none"),
        ("tile-64x32-w4s3", dict(bm=64, bn=32, warps=4, stages=3), False, False, "none"),
        (
            "tile-128x64-w8s2-reg128",
            dict(bm=128, bn=64, warps=8, stages=2, maxnreg=128),
            False,
            False,
            "none",
        ),
        ("tile-128x32-w4s2-prescale", dict(bm=128, bn=32, warps=4, stages=2), True, False, "none"),
        ("tile-128x64-w4s2-prescale", dict(bm=128, bn=64, warps=4, stages=2), True, False, "none"),
        ("tile-128x64-w8s2-prescale", dict(bm=128, bn=64, warps=8, stages=2), True, False, "none"),
        ("tile-128x32-w4s2-transK", dict(bm=128, bn=32, warps=4, stages=2), True, True, "none"),
        ("tile-128x64-w4s2-transK", dict(bm=128, bn=64, warps=4, stages=2), True, True, "none"),
        ("tile-128x64-w8s2-transK", dict(bm=128, bn=64, warps=8, stages=2), True, True, "none"),
        (
            "tile-128x64-w8s2-transK-evict",
            dict(bm=128, bn=64, warps=8, stages=2),
            True,
            True,
            "q_first_kv_last",
        ),
        (
            "tile-128x32-w4s2-transK-evict",
            dict(bm=128, bn=32, warps=4, stages=2),
            True,
            True,
            "q_first_kv_last",
        ),
    ]
    out = {}
    best_overall = None

    for dtype in ("float16", "bfloat16"):
        case = dict(
            id=f"attn-long-{dtype}",
            op="attention",
            shape=[1, 2, 2048, 128],
            causal=False,
            dtype=dtype,
        )
        args, _ = make_inputs(case, "cuda", seed=2026)
        expected = oracle(case, args, None)
        fn_sdpa = make_callable(case, args, None, "sdpa_flash")
        dtype_res = {}
        for mode in ("cuda_event", "cuda_graph"):
            timing = dict(mode=mode, warmup=10, samples=25, repeats=10)
            sdpa_m = measure(fn_sdpa, timing, expected, case)
            sdpa_ms = sdpa_m["median_ms"]
            rows = []
            for label, cfg, prescale, trans_k, evict in candidates:
                try:
                    fn = kernel_prepare_attention(
                        *args,
                        causal=False,
                        config=cfg,
                        split_kv=1,
                        prescale_q=prescale,
                        transpose_k_load=trans_k,
                        eviction_policy=evict,
                    )
                    acc = compare(fn(), expected, "attention", dtype)
                    if not acc["passed"]:
                        rows.append({"label": label, "status": "accuracy_failed", "acc": acc})
                        continue
                    m = measure(fn, timing, expected, case)
                    speedup = sdpa_ms / m["median_ms"]
                    row = {
                        "label": label,
                        "config": cfg,
                        "prescale_q": prescale,
                        "transpose_k_load": trans_k,
                        "eviction_policy": evict,
                        "median_ms": m["median_ms"],
                        "speedup_vs_sdpa_flash": speedup,
                        "max_abs": acc["max_abs"],
                    }
                    rows.append(row)
                    if dtype == "float16" and mode == "cuda_graph":
                        if best_overall is None or m["median_ms"] < best_overall["median_ms"]:
                            best_overall = {**row, "args": args}
                except Exception as exc:
                    rows.append({"label": label, "status": "error", "error": str(exc)})
            passed_rows = [r for r in rows if "median_ms" in r]
            best = min(passed_rows, key=lambda r: r["median_ms"])
            dtype_res[mode] = {
                "sdpa_flash_ms": sdpa_ms,
                "best": best,
                "candidates": rows,
            }
        out[dtype] = dtype_res

    # Capture PTX/SASS for best FP16 attn-long config
    if best_overall is not None:
        target = capture_root / "attn-long-best-fp16"
        target.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            kernel_prepare_attention(
                *best_overall["args"],
                causal=False,
                config=best_overall["config"],
                split_kv=1,
                prescale_q=best_overall["prescale_q"],
                transpose_k_load=best_overall["transpose_k_load"],
                eviction_policy=best_overall["eviction_policy"],
            )
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        best_overall.pop("args", None)
    return out, best_overall


def run_policy_v2_freeze_and_check(skip_freeze):
    """Freeze configs/policy-v2-<arch>.json on live GPU dev shapes and evaluate gemm-square."""
    arch = detect_arch()
    policy_v2_path = project_root() / f"configs/policy-v2-{arch}.json"
    if not skip_freeze:
        spec = importlib.util.spec_from_file_location(
            "freeze_policy", project_root() / "scripts/freeze_policy.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.tune_and_freeze_v2(
            policy_v2_path,
            arch=arch,
            protocols=("cuda_graph", "cuda_event"),
            warmup=8,
            samples=15,
            repeats=8,
            overwrite=True,
        )
    if not policy_v2_path.is_file():
        return {"status": "missing", "path": str(policy_v2_path)}

    p1 = FrozenPolicy.load(project_root() / "configs/policy-v1.json")
    p2 = FrozenPolicyV2.load(policy_v2_path)
    cases = [
        dict(id="gemm-square-fp16", op="matmul", shape=[256, 256, 256], dtype="float16"),
        dict(id="gemm-square-bf16", op="matmul", shape=[256, 256, 256], dtype="bfloat16"),
        dict(id="gemm-skinny-fp16", op="matmul", shape=[16, 512, 256], dtype="float16"),
        dict(
            id="gemm-fused-fp16",
            op="matmul",
            shape=[129, 193, 257],
            bias=True,
            activation="gelu",
            dtype="float16",
        ),
    ]
    results = {"arch": arch, "policy_v2_path": str(policy_v2_path), "sha256": p2.sha256, "modes": {}}
    for mode in ("cuda_event", "cuda_graph"):
        timing = dict(mode=mode, warmup=10, samples=25, repeats=10)
        rows = []
        for case in cases:
            args, _ = make_inputs(case, "cuda", seed=2026)
            expected = oracle(case, args, None)
            cfg1 = p1.choose(case)
            cfg2 = p2.choose(case, arch=arch, protocol=mode)
            fn_torch = make_callable(case, args, None, "torch")
            fn_v1 = make_callable(case, args, None, "triton_prepared", config=cfg1)
            fn_v2 = make_callable(case, args, None, "triton_prepared", config=cfg2)
            for lbl, fn in (("v1", fn_v1), ("v2", fn_v2)):
                acc = compare(fn(), expected, "matmul", case["dtype"])
                if not acc["passed"]:
                    raise RuntimeError(f"Policy {lbl} failed accuracy on {case['id']}: {acc}")
            m_t = measure(fn_torch, timing, expected, case)
            m_1 = measure(fn_v1, timing, expected, case)
            m_2 = measure(fn_v2, timing, expected, case)
            rows.append(
                {
                    "case_id": case["id"],
                    "v1_config": cfg1,
                    "v2_config": cfg2,
                    "torch_ms": m_t["median_ms"],
                    "v1_ms": m_1["median_ms"],
                    "v2_ms": m_2["median_ms"],
                    "speedup_v2_vs_torch": m_t["median_ms"] / m_2["median_ms"],
                    "speedup_v2_vs_v1": m_1["median_ms"] / m_2["median_ms"],
                }
            )
        results["modes"][mode] = rows
    return results


def run_tiny_transformer_5k_ablation(capture_root, policy):
    """Compare 7-kernel vs 5-kernel (fused LN+QKV & LN+Up+GELU) TinyTransformer."""
    out = {}
    for mode in ("cuda_event", "cuda_graph"):
        timing = dict(mode=mode, warmup=10, samples=25, repeats=10)
        rows = []
        for dtype in ("float16", "bfloat16"):
            case = dict(
                id=f"tinytransformer-{dtype}",
                op="transformer",
                shape=[1, 127, 64],
                dtype=dtype,
            )
            args, model = make_inputs(case, "cuda", seed=2026)
            expected = oracle(case, args, model)
            plan = model.make_plan(case["shape"], dtype, policy)
            fn_torch = make_callable(case, args, model, "torch")
            fn_comp = make_callable(case, args, model, "compile_mm_compat")
            fn_7k = prepare_tiny_transformer(model, args[0], plan=plan, fused_ln_mm=False)
            if dtype == "float16" and mode == "cuda_graph":
                target = capture_root / "tinytransformer-5k-fp16"
                target.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
                try:
                    fn_5k = prepare_tiny_transformer(model, args[0], plan=plan, fused_ln_mm=True)
                finally:
                    os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
            else:
                fn_5k = prepare_tiny_transformer(model, args[0], plan=plan, fused_ln_mm=True)

            row = {"case_id": case["id"], "mode": mode, "dtype": dtype}
            for label, fn in (
                ("torch", fn_torch),
                ("compile_mm_compat", fn_comp),
                ("prepared_7k", fn_7k),
                ("prepared_5k", fn_5k),
            ):
                acc = compare(fn(), expected, "transformer", dtype)
                if not acc["passed"]:
                    raise RuntimeError(f"TinyTransformer {label} ({dtype}) failed: {acc}")
                m = measure(fn, timing, expected, case)
                row[label] = {
                    "median_ms": m["median_ms"],
                    "max_abs": acc["max_abs"],
                    "kernel_count": getattr(fn, "kernel_count", None),
                }
            row["speedup_5k_vs_compile"] = (
                row["compile_mm_compat"]["median_ms"] / row["prepared_5k"]["median_ms"]
            )
            row["speedup_5k_vs_7k"] = (
                row["prepared_7k"]["median_ms"] / row["prepared_5k"]["median_ms"]
            )
            rows.append(row)
        out[mode] = rows
    return out


def run_llm_scale_benchmarks(best_attn_cfg):
    """Benchmark real LLM-scale Transformer blocks (configs/llm_shapes.json) + memory savings."""
    cfg_data = json.loads((project_root() / "configs/llm_shapes.json").read_text())
    best_cfg = (
        best_attn_cfg["config"]
        if best_attn_cfg is not None
        else dict(bm=128, bn=32, warps=4, stages=2)
    )
    prescale_q = bool(best_attn_cfg["prescale_q"]) if best_attn_cfg else True
    trans_k = bool(best_attn_cfg["transpose_k_load"]) if best_attn_cfg else True
    evict = best_attn_cfg["eviction_policy"] if best_attn_cfg else "none"

    out = {}
    for mode in ("cuda_event", "cuda_graph"):
        timing = dict(mode=mode, warmup=6, samples=15, repeats=5)
        rows = []
        for case in cfg_data["cases"]:
            b, n, d = case["shape"]
            heads = case["heads"]
            dtype_name = case["dtype"]
            dtype = getattr(torch, dtype_name)
            torch.manual_seed(cfg_data["seed"])
            model = TinyTransformer(width=d, heads=heads).to(device="cuda", dtype=dtype).eval()
            x = torch.randn((b, n, d), device="cuda", dtype=dtype)
            expected = model(x, backend="torch")

            plan = {
                "input_shape": [b, n, d],
                "dtype": dtype_name,
                "layers": {
                    "qkv": {"config": dict(bm=64, bn=64, bk=32, warps=4, stages=3, group=8)},
                    "attention": {"config": dict(best_cfg)},
                    "proj": {"config": dict(bm=64, bn=64, bk=32, warps=4, stages=3, group=8)},
                    "up": {"config": dict(bm=64, bn=64, bk=32, warps=4, stages=3, group=8)},
                    "down": {"config": dict(bm=64, bn=64, bk=32, warps=4, stages=3, group=8)},
                },
            }
            fn_torch = make_callable(case, (x,), model, "torch")
            fn_comp = make_callable(case, (x,), model, "compile_mm_compat")
            fn_prep = prepare_tiny_transformer(
                model,
                x,
                plan=plan,
                fused_ln_mm=False,
                prescale_q=prescale_q,
                transpose_k_load=trans_k,
                eviction_policy=evict,
            )

            # Measure peak dynamic memory allocated during a single eager call
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _ = fn_torch()
            torch.cuda.synchronize()
            torch_peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

            torch.cuda.reset_peak_memory_stats()
            _ = fn_prep()
            torch.cuda.synchronize()
            prep_peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

            row = {
                "case_id": case["id"],
                "shape": case["shape"],
                "heads": heads,
                "dtype": dtype_name,
                "mode": mode,
                "eliminated_copy_mb": (4 * b * n * d * 2) / (1024 * 1024),
                "torch_peak_alloc_mb": torch_peak_mb,
                "prepared_peak_alloc_mb": prep_peak_mb,
            }
            for label, fn in (
                ("torch", fn_torch),
                ("compile_mm_compat", fn_comp),
                ("triton_prepared", fn_prep),
            ):
                acc = compare(fn(), expected, "transformer", dtype_name)
                if not acc["passed"]:
                    raise RuntimeError(f"LLM scale {case['id']} {label} failed: {acc}")
                m = measure(fn, timing, expected, case)
                row[label] = {"median_ms": m["median_ms"], "max_abs": acc["max_abs"]}
            row["speedup_vs_torch"] = (
                row["torch"]["median_ms"] / row["triton_prepared"]["median_ms"]
            )
            row["speedup_vs_compile"] = (
                row["compile_mm_compat"]["median_ms"] / row["triton_prepared"]["median_ms"]
            )
            rows.append(row)
        out[mode] = rows
    return out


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
    parser.add_argument("--skip-freeze-v2", action="store_true")
    parser.add_argument("--skip-sanitizer", action="store_true")
    parser.add_argument("--full-sanitizer", action="store_true")
    args = parser.parse_args()

    require_cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    root = output_root(args.output_root)
    path = new_run(root, "phase35-verify")
    capture_root = path / "ir-capture"
    capture_root.mkdir(parents=True, exist_ok=True)
    policy = FrozenPolicy.load(project_root() / "configs/policy-v1.json")
    cuobjdump = find_cuda_tool("cuobjdump")

    print("[1/6] Running triton-lab check --device cuda ...", flush=True)
    smoke = check("cuda")
    if not all(r["passed"] for r in smoke):
        write_json(path / "smoke-failed.json", smoke)
        raise RuntimeError("CUDA smoke correctness gate failed")

    print("[2/6] Running attn-long [1,2,2048,128] optimization sweep & A/B ...", flush=True)
    attn_long_ab, best_attn = run_attn_long_ablation(capture_root)

    print("[3/6] Running policy-v2-sm_86 freeze & gemm-square check ...", flush=True)
    policy_v2_res = run_policy_v2_freeze_and_check(skip_freeze=args.skip_freeze_v2)

    print("[4/6] Running TinyTransformer 7-kernel vs 5-kernel ablation ...", flush=True)
    tt_5k = run_tiny_transformer_5k_ablation(capture_root, policy)

    print("[5/6] Running real LLM-scale Transformer block benchmarks ...", flush=True)
    llm_bench = run_llm_scale_benchmarks(best_attn)

    ir_audit = inspect_ir_and_sass(capture_root, cuobjdump)

    if args.skip_sanitizer:
        san = {"status": "skipped"}
    else:
        mode_str = "memcheck+racecheck+initcheck+synccheck" if args.full_sanitizer else "memcheck"
        print(f"[6/6] Running compute-sanitizer ({mode_str}) ...", flush=True)
        san = run_sanitizers(path, full=args.full_sanitizer)

    summary = {
        "phase": "Phase 3.5",
        "environment": environment(),
        "smoke_passed": len(smoke),
        "attn_long_ablation": attn_long_ab,
        "policy_v2_freeze_check": policy_v2_res,
        "tiny_transformer_5k_ablation": tt_5k,
        "llm_scale_benchmarks": llm_bench,
        "ir_and_sass_audit": ir_audit,
        "sanitizer": san,
    }
    out_file = path / "phase35-verification-summary.json"
    write_json(out_file, summary)
    print(f"PHASE35_VERIFY_COMPLETE: {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
