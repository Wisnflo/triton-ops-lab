"""Phase 4 L4/A10/A100 verification suite (Triton 3.4.0 vs 3.7-3.9+, C++ CUBIN Launcher, Backward, GQA, MLA).

Run on a Linux NVIDIA CUDA host (L4 sm_89, A10 sm_86, or A100 sm_80):
    # Under sealed Triton 3.4.0 baseline:
    uv run --frozen python scripts/phase4_verify.py --tag triton340

    # Under isolated Triton 3.7-3.9+ frontier env:
    .venv-triton39/bin/python scripts/phase4_verify.py --tag triton39 --compare-baseline <path/to/triton340-summary.json>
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

from triton_ops_lab import (
    ops,
    references,
    triton_ops,  # noqa: F401 - registers torch.ops.triton_ops_lab.*
)
from triton_ops_lab.artifacts import environment, new_run, output_root, project_root, write_json
from triton_ops_lab.benchmarks.runner import measure
from triton_ops_lab.checks import check
from triton_ops_lab.kernels import cpp_launcher
from triton_ops_lab.kernels.launch import has_approx_fdiv, triton_version_tuple
from triton_ops_lab.models import TinyTransformer, prepare_tiny_transformer
from triton_ops_lab.policy import FrozenPolicy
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
                "rcp_approx": len(re.findall(r"rcp\.approx", ptx_text)),
                "ld_global_v4": len(re.findall(r"ld\.global[^\n]*\.v4\.", ptx_text)),
                "cp_async": len(re.findall(r"cp\.async", ptx_text)),
                "f64_ops": len(re.findall(r"\b(?:add|mul|fma|div|cvt)\.[^\s;]*\.f64\b", ptx_text)),
            },
            "sass": {
                "available": bool(sass_text),
                "MUFU_EX2": len(re.findall(r"MUFU\.EX2", sass_text)),
                "MUFU_TANH": len(re.findall(r"MUFU\.TANH", sass_text)),
                "MUFU_RCP": len(re.findall(r"MUFU\.RCP", sass_text)),
                "LDG_128": len(re.findall(r"LDG(?:\.E)?[^\n]*\.128", sass_text)),
                "LDGSTS_128": len(re.findall(r"LDGSTS(?:\.E)?[^\n]*\.128", sass_text)),
                "STG_128": len(re.findall(r"STG(?:\.E)?[^\n]*\.128", sass_text)),
                "DFMA_DMUL_DADD": len(re.findall(r"\b(?:DFMA|DMUL|DADD)\b", sass_text)),
            },
        }
    return summary


def run_cpp_launcher_ab(policy):
    """Compare C++ CUBIN Launcher vs Python CompiledKernel under CUDA Event protocol."""
    if not cpp_launcher.is_available():
        return {"status": "unavailable"}

    timing = dict(mode="cuda_event", warmup=15, samples=40, repeats=15)
    results = {}
    for dtype_name in ("float16", "bfloat16"):
        dtype = getattr(torch, dtype_name)
        torch.manual_seed(2026)
        rows = []

        # 1. softmax-small [64, 37]
        x_s = torch.randn((64, 37), device="cuda", dtype=dtype)
        ref_s = references.softmax(x_s.float()).to(dtype)
        fn_py_s = ops.prepare_softmax(x_s)
        fn_cpp_s = cpp_launcher.prepare_softmax_cpp(x_s)
        acc_s = compare(fn_cpp_s(), ref_s, "softmax", dtype_name)
        if not acc_s["passed"]:
            raise RuntimeError(f"C++ softmax failed accuracy: {acc_s}")
        m_py_s = measure(fn_py_s, timing, ref_s, {"op": "softmax", "dtype": dtype_name})
        m_cpp_s = measure(fn_cpp_s, timing, ref_s, {"op": "softmax", "dtype": dtype_name})
        rows.append(
            {
                "case_id": f"softmax-small-{dtype_name}",
                "kernels": 1,
                "python_us": m_py_s["median_ms"] * 1000.0,
                "cpp_us": m_cpp_s["median_ms"] * 1000.0,
                "cpp_us_per_kernel": m_cpp_s["median_ms"] * 1000.0,
                "speedup_cpp_vs_python": m_py_s["median_ms"] / m_cpp_s["median_ms"],
                "max_abs": acc_s["max_abs"],
            }
        )

        # 2. attn-short [1, 2, 65, 32]
        q = torch.randn((1, 2, 65, 32), device="cuda", dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        ref_a = references.attention(q.float(), k.float(), v.float(), causal=True).to(dtype)
        fn_py_a = ops.prepare_attention(q, k, v, causal=True, split_kv=1)
        fn_cpp_a = cpp_launcher.prepare_attention_cpp(q, k, v, causal=True)
        acc_a = compare(fn_cpp_a(), ref_a, "attention", dtype_name)
        if not acc_a["passed"]:
            raise RuntimeError(f"C++ attention failed accuracy: {acc_a}")
        m_py_a = measure(fn_py_a, timing, ref_a, {"op": "attention", "dtype": dtype_name})
        m_cpp_a = measure(fn_cpp_a, timing, ref_a, {"op": "attention", "dtype": dtype_name})
        rows.append(
            {
                "case_id": f"attn-short-{dtype_name}",
                "kernels": 1,
                "python_us": m_py_a["median_ms"] * 1000.0,
                "cpp_us": m_cpp_a["median_ms"] * 1000.0,
                "cpp_us_per_kernel": m_cpp_a["median_ms"] * 1000.0,
                "speedup_cpp_vs_python": m_py_a["median_ms"] / m_cpp_a["median_ms"],
                "max_abs": acc_a["max_abs"],
            }
        )

        # 3. TinyTransformer 5-kernel [1, 127, 64]
        model = TinyTransformer(width=64, heads=2).to(device="cuda", dtype=dtype).eval()
        inp = torch.randn((1, 127, 64), device="cuda", dtype=dtype)
        ref_t = model(inp, backend="torch")
        plan = model.make_plan([1, 127, 64], dtype_name, policy)
        fn_py_t = prepare_tiny_transformer(model, inp, plan=plan, fused_ln_mm=True)
        fn_cpp_t = cpp_launcher.prepare_tiny_transformer_cpp(model, inp, plan=plan, fused_ln_mm=True)
        acc_t = compare(fn_cpp_t(), ref_t, "transformer", dtype_name)
        if not acc_t["passed"]:
            raise RuntimeError(f"C++ TinyTransformer failed accuracy: {acc_t}")
        m_py_t = measure(fn_py_t, timing, ref_t, {"op": "transformer", "dtype": dtype_name})
        m_cpp_t = measure(fn_cpp_t, timing, ref_t, {"op": "transformer", "dtype": dtype_name})
        rows.append(
            {
                "case_id": f"tinytransformer-5k-{dtype_name}",
                "kernels": 5,
                "python_us": m_py_t["median_ms"] * 1000.0,
                "cpp_us": m_cpp_t["median_ms"] * 1000.0,
                "cpp_us_per_kernel": (m_cpp_t["median_ms"] * 1000.0) / 5.0,
                "speedup_cpp_vs_python": m_py_t["median_ms"] / m_cpp_t["median_ms"],
                "max_abs": acc_t["max_abs"],
            }
        )

        results[dtype_name] = rows
    return results


def _time_cuda_event(fn, warmup=10, samples=25, repeats=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / repeats)
    times.sort()
    return times[len(times) // 2]


def run_backward_benchmarks(capture_root):
    """Validate and benchmark GEMM (+Bias+GELU) Backward & FlashAttention-2 Backward."""
    out = {}
    for dtype_name in ("float16", "bfloat16"):
        dtype = getattr(torch, dtype_name)
        torch.manual_seed(2027)
        rows = []

        # 1. GEMM + Bias + GELU Backward [256, 256, 256]
        a = torch.randn((256, 256), device="cuda", dtype=dtype, requires_grad=True)
        b = torch.randn((256, 256), device="cuda", dtype=dtype, requires_grad=True)
        bias = torch.randn((256,), device="cuda", dtype=dtype, requires_grad=True)
        grad_out = torch.randn((256, 256), device="cuda", dtype=dtype)
        ref_da, ref_db, ref_dbias = references.matmul_backward(
            grad_out.float(), a.detach().float(), b.detach().float(), bias.detach().float(), "gelu"
        )

        if dtype_name == "float16":
            target = capture_root / "matmul-bwd-gelu-fp16"
            target.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            y = torch.ops.triton_ops_lab.matmul(a, b, bias, None, "gelu")
            da, db, dbias = torch.autograd.grad(y, (a, b, bias), grad_out)
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

        acc = {
            "dA": compare(da, ref_da.to(dtype), "matmul_bwd", dtype_name),
            "dB": compare(db, ref_db.to(dtype), "matmul_bwd", dtype_name),
            "dBias": compare(dbias, ref_dbias.to(dtype), "matmul_bwd", dtype_name),
        }
        if not all(v["passed"] for v in acc.values()):
            raise RuntimeError(f"GEMM+GELU backward failed ({dtype_name}): {acc}")

        def triton_mm_bwd():
            ops.matmul_backward(
                grad_out, a.detach(), b.detach(), bias.detach(), activation="gelu", backend="triton"
            )

        def torch_mm_bwd():
            y_t = torch.nn.functional.gelu(a @ b + bias, approximate="tanh")
            torch.autograd.grad(y_t, (a, b, bias), grad_out)

        t_tri = _time_cuda_event(triton_mm_bwd)
        t_ref = _time_cuda_event(torch_mm_bwd)
        rows.append(
            {
                "case_id": f"gemm-gelu-bwd-256-{dtype_name}",
                "triton_ms": t_tri,
                "torch_ms": t_ref,
                "speedup_vs_torch": t_ref / t_tri,
                "max_abs": {k: v["max_abs"] for k, v in acc.items()},
            }
        )

        # 2. FlashAttention-2 Backward [1, 4, 256, 64] causal=True
        q = torch.randn((1, 4, 256, 64), device="cuda", dtype=dtype, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        do = torch.randn_like(q)
        ref_dq, ref_dk, ref_dv = references.attention_backward(
            do.float(), q.detach().float(), k.detach().float(), v.detach().float(), causal=True
        )

        if dtype_name == "float16":
            target = capture_root / "attention-bwd-fp16"
            target.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            o, lse = torch.ops.triton_ops_lab.attention_lse(q, k, v, True)
            dq, dk, dv = torch.autograd.grad(o, (q, k, v), do)
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

        acc_a = {
            "dQ": compare(dq, ref_dq.to(dtype), "attention_bwd", dtype_name),
            "dK": compare(dk, ref_dk.to(dtype), "attention_bwd", dtype_name),
            "dV": compare(dv, ref_dv.to(dtype), "attention_bwd", dtype_name),
        }
        if not all(v["passed"] for v in acc_a.values()):
            raise RuntimeError(f"FlashAttention backward failed ({dtype_name}): {acc_a}")

        o_det, lse_det = o.detach(), lse.detach()

        def triton_attn_bwd():
            ops.attention_backward(
                do,
                q.detach(),
                k.detach(),
                v.detach(),
                out=o_det,
                lse=lse_det,
                causal=True,
                backend="triton",
            )

        def torch_attn_bwd():
            o_t = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.autograd.grad(o_t, (q, k, v), do)

        t_tri_a = _time_cuda_event(triton_attn_bwd)
        t_ref_a = _time_cuda_event(torch_attn_bwd)
        rows.append(
            {
                "case_id": f"attn-bwd-causal-256-{dtype_name}",
                "triton_ms": t_tri_a,
                "torch_ms": t_ref_a,
                "speedup_vs_torch": t_ref_a / t_tri_a,
                "max_abs": {k: v["max_abs"] for k, v in acc_a.items()},
            }
        )
        out[dtype_name] = rows
    return out


def run_gqa_mla_benchmarks(capture_root):
    """Validate and benchmark GQA and MLA (prefill & decode, Event & Graph)."""
    out = {}
    for dtype_name in ("float16", "bfloat16"):
        dtype = getattr(torch, dtype_name)
        torch.manual_seed(2028)
        rows = []

        # GQA Prefill [1, 8/2, 512, 64] & Decode [1, 8/2, 1/512, 64]
        for label, n_q, n_kv in (("gqa-prefill-512", 512, 512), ("gqa-decode-512", 1, 512)):
            q = torch.randn((1, n_q, 8, 64), device="cuda", dtype=dtype).transpose(1, 2)
            k = torch.randn((1, n_kv, 2, 64), device="cuda", dtype=dtype).transpose(1, 2)
            v = torch.randn((1, n_kv, 2, 64), device="cuda", dtype=dtype).transpose(1, 2)
            ref = references.gqa_attention(q.float(), k.float(), v.float(), causal=True).to(dtype)

            if dtype_name == "float16" and label == "gqa-prefill-512":
                target = capture_root / "gqa-prefill-fp16"
                target.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
            try:
                fn_tri = ops.prepare_gqa_attention(q, k, v, causal=True)
            finally:
                os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

            acc = compare(fn_tri(), ref, "gqa", dtype_name)
            if not acc["passed"]:
                raise RuntimeError(f"{label} ({dtype_name}) failed: {acc}")

            def fn_torch():
                return ops.gqa_attention(q, k, v, causal=True, backend="torch")

            mode_res = {}
            for mode in ("cuda_event", "cuda_graph"):
                timing = dict(mode=mode, warmup=10, samples=25, repeats=10)
                m_t = measure(fn_torch, timing, ref, {"op": "gqa", "dtype": dtype_name})
                m_tri = measure(fn_tri, timing, ref, {"op": "gqa", "dtype": dtype_name})
                mode_res[mode] = {
                    "torch_ms": m_t["median_ms"],
                    "triton_ms": m_tri["median_ms"],
                    "speedup_vs_torch": m_t["median_ms"] / m_tri["median_ms"],
                }
            rows.append({"case_id": f"{label}-{dtype_name}", "max_abs": acc["max_abs"], **mode_res})

        # MLA Prefill [1, 8, 512, Dc=128, Dr=32] & Decode [1, 8, 1/512, Dc=128, Dr=32]
        for label, n_q, n_kv in (("mla-prefill-512", 512, 512), ("mla-decode-512", 1, 512)):
            qn = torch.randn((1, n_q, 8, 128), device="cuda", dtype=dtype).transpose(1, 2)
            qr = torch.randn((1, n_q, 8, 32), device="cuda", dtype=dtype).transpose(1, 2)
            kv = torch.randn((1, n_kv, 128), device="cuda", dtype=dtype)
            kr = torch.randn((1, n_kv, 32), device="cuda", dtype=dtype)
            ref = references.mla_attention(
                qn.float(), qr.float(), kv.float(), kr.float(), causal=True
            ).to(dtype)

            if dtype_name == "float16" and label == "mla-prefill-512":
                target = capture_root / "mla-prefill-fp16"
                target.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
            try:
                fn_tri = ops.prepare_mla_attention(qn, qr, kv, kr, causal=True)
            finally:
                os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

            acc = compare(fn_tri(), ref, "mla", dtype_name)
            if not acc["passed"]:
                raise RuntimeError(f"{label} ({dtype_name}) failed: {acc}")

            def fn_torch_mla():
                return ops.mla_attention(qn, qr, kv, kr, causal=True, backend="torch")

            mode_res = {}
            for mode in ("cuda_event", "cuda_graph"):
                timing = dict(mode=mode, warmup=10, samples=25, repeats=10)
                m_t = measure(fn_torch_mla, timing, ref, {"op": "mla", "dtype": dtype_name})
                m_tri = measure(fn_tri, timing, ref, {"op": "mla", "dtype": dtype_name})
                mode_res[mode] = {
                    "torch_ms": m_t["median_ms"],
                    "triton_ms": m_tri["median_ms"],
                    "speedup_vs_torch": m_t["median_ms"] / m_tri["median_ms"],
                }
            rows.append({"case_id": f"{label}-{dtype_name}", "max_abs": acc["max_abs"], **mode_res})

        out[dtype_name] = rows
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


def compare_with_baseline(current_summary, baseline_path):
    base = json.loads(Path(baseline_path).read_text())
    delta = {
        "baseline_triton": (base.get("environment") or {}).get("triton_version"),
        "current_triton": (current_summary.get("environment") or {}).get("triton_version"),
        "cpp_launcher_fp16": [],
    }
    base_cpp = (base.get("cpp_launcher_ab") or {}).get("float16", [])
    curr_cpp = (current_summary.get("cpp_launcher_ab") or {}).get("float16", [])
    base_map = {r["case_id"]: r for r in base_cpp}
    for r in curr_cpp:
        b_row = base_map.get(r["case_id"])
        if b_row:
            delta["cpp_launcher_fp16"].append(
                {
                    "case_id": r["case_id"],
                    "baseline_python_us": b_row["python_us"],
                    "current_python_us": r["python_us"],
                    "baseline_cpp_us": b_row["cpp_us"],
                    "current_cpp_us": r["cpp_us"],
                }
            )
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root")
    parser.add_argument("--tag", default="default")
    parser.add_argument("--compare-baseline")
    parser.add_argument("--skip-sanitizer", action="store_true")
    parser.add_argument("--full-sanitizer", action="store_true")
    args = parser.parse_args()

    ops.require_cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    root = output_root(args.output_root)
    path = new_run(root, f"phase4-verify-{args.tag}")
    capture_root = path / "ir-capture"
    capture_root.mkdir(parents=True, exist_ok=True)
    policy = FrozenPolicy.load(project_root() / "configs/policy-v1.json")
    cuobjdump = find_cuda_tool("cuobjdump")

    print("[1/5] Running triton-lab check --device cuda ...", flush=True)
    smoke = check("cuda")
    if not all(r["passed"] for r in smoke):
        write_json(path / "smoke-failed.json", smoke)
        raise RuntimeError("CUDA smoke correctness gate failed")

    print("[2/5] Running C++ CUBIN Launcher vs Python Event A/B ...", flush=True)
    cpp_ab = run_cpp_launcher_ab(policy)

    print("[3/5] Running GEMM & FlashAttention-2 Backward benchmarks ...", flush=True)
    bwd_res = run_backward_benchmarks(capture_root)

    print("[4/5] Running GQA & MLA forward benchmarks (Prefill & Decode) ...", flush=True)
    gqa_mla_res = run_gqa_mla_benchmarks(capture_root)

    ir_audit = inspect_ir_and_sass(capture_root, cuobjdump)

    if args.skip_sanitizer:
        san = {"status": "skipped"}
    else:
        mode_str = "memcheck+racecheck+initcheck+synccheck" if args.full_sanitizer else "memcheck"
        print(f"[5/5] Running compute-sanitizer ({mode_str}) ...", flush=True)
        san = run_sanitizers(path, full=args.full_sanitizer)

    summary = {
        "phase": "Phase 4",
        "tag": args.tag,
        "environment": {
            **environment(),
            "triton_version_tuple": list(triton_version_tuple()),
            "has_approx_fdiv": has_approx_fdiv(),
            "cpp_launcher_available": cpp_launcher.is_available(),
        },
        "smoke_passed": len(smoke),
        "cpp_launcher_ab": cpp_ab,
        "backward_benchmarks": bwd_res,
        "gqa_mla_benchmarks": gqa_mla_res,
        "ir_and_sass_audit": ir_audit,
        "sanitizer": san,
    }
    if args.compare_baseline:
        summary["baseline_comparison"] = compare_with_baseline(summary, args.compare_baseline)

    out_file = path / f"phase4-verification-summary-{args.tag}.json"
    write_json(out_file, summary)
    print(f"PHASE4_VERIFY_COMPLETE: {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
