"""Phase 8 Frontier SOTA Head-to-Head Verification Suite (NVIDIA L4 sm_89 / A100 / H100).

Eliminates benchmark bias by comparing directly against:
  1. Real measured silicon Roofline (% of measured HBM SOL & cuBLAS/cuBLASLt SOL)
  2. BOTH Cold-L2 (64 MB L2 cache flush before EVERY timed iteration) AND Hot-L2 (CUDA Graph)
  3. External SOTA libraries on the EXACT same GPU:
     - NVIDIA cuBLASLt FP8 (torch._scaled_mm) vs Triton FP8 & DeepSeek-V3 Blockwise FP8
     - FlashInfer (if installed) & PyTorch SDPA Flash vs Head-Grouped TC Paged/FP8 Decode
     - Liger-Kernel (if installed) & torch.compile(mode='max-autotune') vs Vocab-Tiled Flash
       Linear+CE (V=32000 & Llama-3 V=128256), RMSNorm, SwiGLU
     - torch.compile(mode='reduce-overhead') vs Full-Model E2E (Qwen2.5-0.5B Standard/Modern,
       DeepSeek-MLA-Lite, and 8B-scale HBM-bound Llama-3-8B-4L)
  4. Full IR/SASS audit (0 spills, 0 f64, 0 atomic, 0 DFMA) & compute-sanitizer memcheck.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import torch
import torch.nn.functional as F

from triton_ops_lab import (
    ops,
    triton_ops,  # noqa: F401
)
from triton_ops_lab.artifacts import environment, new_run, output_root, write_json
from triton_ops_lab.checks import check
from triton_ops_lab.integrations import (
    DEEPSEEK_MLA_PRESETS,
    GQA_PRESETS,
    DeepSeekMLALM,
    GQALM,
    prepare_gqa_lm_decode_cpp,
    prepare_mla_lm_decode_cpp,
)
from triton_ops_lab.kernels import cpp_launcher
from triton_ops_lab.kernels.fused_linear_ce import fused_linear_cross_entropy_autograd
from triton_ops_lab.kernels.matmul import quantize_fp8, quantize_fp8_blockwise
from triton_ops_lab.kernels.serving_attention import quantize_kv_fp8, quantize_mla_kv_fp8
from triton_ops_lab.resource_audit import sanitizer_result


def find_cuda_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for pattern in (f"cuda*/bin/{name}", f"cuda*/compute-sanitizer/{name}"):
        for candidate in sorted(Path("/usr/local").glob(pattern), reverse=True):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


# 64 MB L2 flush buffer (> L4's 48 MB L2 cache -> forces genuine cold-HBM measurement).
_L2_FLUSH_BUF: torch.Tensor | None = None


def _get_l2_flush_buf() -> torch.Tensor:
    global _L2_FLUSH_BUF
    if _L2_FLUSH_BUF is None:
        _L2_FLUSH_BUF = torch.empty((16 * 1024 * 1024,), device="cuda", dtype=torch.int32)
    return _L2_FLUSH_BUF


def _time_cold_l2(fn, warmup: int = 8, samples: int = 31) -> float:
    """Measure TRUE Cold-L2 latency: flushes 64 MB L2 before EVERY single timed invocation."""
    flush = _get_l2_flush_buf()
    for _ in range(warmup):
        flush.zero_()
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(samples):
        flush.zero_()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return float(times[len(times) // 2])


def _time_cuda_event(fn, warmup: int = 8, samples: int = 21, repeats: int = 3) -> float:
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
    return float(times[len(times) // 2])


def _time_cuda_graph(fn, warmup: int = 10, samples: int = 25, repeats: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(repeats):
            fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        g.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / repeats)
    times.sort()
    return float(times[len(times) // 2])


def _gbps(num_bytes: int | float, ms: float) -> float:
    return round((float(num_bytes) / (ms * 1e-3)) / 1e9, 2) if ms > 0 else 0.0


def _tflops(flops: float, ms: float) -> float:
    return round((flops / (ms * 1e-3)) / 1e12, 2) if ms > 0 else 0.0


def _pct(val: float, denom: float) -> float:
    return round(100.0 * val / denom, 1) if denom > 0 else 0.0


def _probe_external_libs() -> dict[str, str | None]:
    libs: dict[str, str | None] = {"flashinfer": None, "liger_kernel": None, "flash_attn": None}
    for name in list(libs.keys()):
        try:
            mod = __import__(name)
            libs[name] = getattr(mod, "__version__", "installed")
        except Exception:
            libs[name] = None
    return libs


def inspect_ir_and_sass(capture_dir: Path, cuobjdump: str | None) -> dict:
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
                "f64_ops": len(re.findall(r"\b(?:add|mul|fma|div|cvt)\.[^\s;]*\.f64\b", ptx_text)),
                "atomic_ops": len(re.findall(r"\batom\.", ptx_text)),
            },
            "sass": {
                "available": bool(sass_text),
                "MUFU_EX2": len(re.findall(r"MUFU\.EX2", sass_text)),
                "MUFU_TANH": len(re.findall(r"MUFU\.TANH", sass_text)),
                "MUFU_RSQ": len(re.findall(r"MUFU\.RSQ", sass_text)),
                "LDG_128": len(re.findall(r"LDG(?:\.E)?[^\n]*\.128", sass_text)),
                "HMMA": len(re.findall(r"\bHMMA\.", sass_text)),
                "QMMA": len(re.findall(r"\b(?:QMMA|QGMMA)\.", sass_text)),
                "DFMA_DMUL_DADD": len(re.findall(r"\b(?:DFMA|DMUL|DADD)\b", sass_text)),
            },
        }
    return summary


def run_arena0_silicon_calibration() -> dict:
    """Measure real sustained HBM Copy SOL (GB/s) and cuBLAS FP16 / cuBLASLt FP8 SOL (TFLOPS)."""
    src = torch.empty((128 * 1024 * 1024,), device="cuda", dtype=torch.float16)  # 256 MB
    dst = torch.empty_like(src)
    src.fill_(1.0)
    copy_ms = _time_cold_l2(lambda: dst.copy_(src), warmup=5, samples=21)
    sol_hbm_gbps = _gbps(2 * src.numel() * src.element_size(), copy_ms)

    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * (1.0 / 64.0)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * (1.0 / 64.0)
    fp16_ms_cold = _time_cold_l2(lambda: torch.mm(a, b), warmup=5, samples=15)
    fp16_ms_graph = _time_cuda_graph(lambda: torch.mm(a, b), warmup=5, samples=15, repeats=5)
    flops_4k = 2.0 * 4096 * 4096 * 4096

    fp8_sol = None
    if torch.cuda.get_device_capability() >= (8, 9) and hasattr(torch, "_scaled_mm"):
        qa, sa = quantize_fp8(a)
        qb_row, sb = quantize_fp8(b)
        qb_col = qb_row.t().contiguous().t()
        try:
            ms_c = _time_cold_l2(
                lambda: torch._scaled_mm(qa, qb_col, scale_a=sa, scale_b=sb, out_dtype=torch.float16),
                warmup=5,
                samples=15,
            )
            ms_g = _time_cuda_graph(
                lambda: torch._scaled_mm(qa, qb_col, scale_a=sa, scale_b=sb, out_dtype=torch.float16),
                warmup=5,
                samples=15,
                repeats=5,
            )
            fp8_sol = {
                "cublaslt_fp8_4096_cold_tflops": _tflops(flops_4k, ms_c),
                "cublaslt_fp8_4096_graph_tflops": _tflops(flops_4k, ms_g),
            }
        except Exception as exc:
            fp8_sol = {"error": str(exc)}
    torch.cuda.empty_cache()
    return {
        "measured_hbm_copy_gbps": sol_hbm_gbps,
        "cublas_fp16_4096_cold_tflops": _tflops(flops_4k, fp16_ms_cold),
        "cublas_fp16_4096_graph_tflops": _tflops(flops_4k, fp16_ms_graph),
        "cublaslt_fp8_sol": fp8_sol,
    }


def run_arena1_fp8_gemm(capture_root: Path) -> dict:
    """Arena 1: Ada/Hopper Native FP8 GEMM vs cuBLASLt FP8, OR Ampere sm_80 FP16/BF16 GEMM vs cuBLAS."""
    if torch.cuda.get_device_capability() < (8, 9) or not hasattr(torch, "float8_e4m3fn"):
        # On Ampere sm_80 (e.g. A100-SXM4-80GB), native FP8 QMMA does not exist; benchmark
        # A100 FP16 & BF16 Tensor Core GEMM (persistent & fused) head-to-head against NVIDIA cuBLAS.
        shapes = [
            ("1024x1024x1024-fp16", 1024, 1024, 1024, torch.float16),
            ("2048x2048x2048-fp16", 2048, 2048, 2048, torch.float16),
            ("4096x4096x4096-fp16", 4096, 4096, 4096, torch.float16),
            ("llama8b-ffn-4096x4096x14336-fp16", 4096, 4096, 14336, torch.float16),
            ("llama8b-ffn-4096x4096x14336-bf16", 4096, 4096, 14336, torch.bfloat16),
            ("llama8b-prefill-512x4096x14336-fp16", 512, 4096, 14336, torch.float16),
        ]
        rows = []
        for name, m, k, n, dtype in shapes:
            torch.manual_seed(101 + m + n)
            a = torch.randn(m, k, device="cuda", dtype=dtype) * (1.0 / (k**0.5))
            b = torch.randn(k, n, device="cuda", dtype=dtype) * (1.0 / (k**0.5))
            flops = 2.0 * m * n * k
            use_pers = m >= 4096 and n >= 8192
            variant = "persistent" if use_pers else "fused"

            if name == "4096x4096x4096-fp16":
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena1-gemm-a100-4096")
                out_tri = ops.matmul(a, b, variant=variant, backend="triton")
                os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
            else:
                out_tri = ops.matmul(a, b, variant=variant, backend="triton")
            out_ref = torch.mm(a, b)
            max_abs = float((out_tri.float() - out_ref.float()).abs().max().item())

            reps = 5 if m * n * k >= 4096**3 else 10
            tri_cold = _time_cold_l2(lambda v=variant: ops.matmul(a, b, variant=v, backend="triton"), warmup=6, samples=21)
            tri_graph = _time_cuda_graph(
                lambda v=variant: ops.matmul(a, b, variant=v, backend="triton"), warmup=6, samples=21, repeats=reps
            )
            cub_cold = _time_cold_l2(lambda: torch.mm(a, b), warmup=6, samples=21)
            cub_graph = _time_cuda_graph(lambda: torch.mm(a, b), warmup=6, samples=21, repeats=reps)
            rows.append(
                {
                    "shape": name,
                    "variant": variant,
                    "max_abs_vs_cublas": round(max_abs, 6),
                    "triton_cold_ms": round(tri_cold, 4),
                    "triton_cold_tflops": _tflops(flops, tri_cold),
                    "cublas_cold_tflops": _tflops(flops, cub_cold),
                    "triton_pct_of_cublas_cold": _pct(cub_cold, tri_cold),
                    "triton_graph_ms": round(tri_graph, 4),
                    "triton_graph_tflops": _tflops(flops, tri_graph),
                    "cublas_graph_tflops": _tflops(flops, cub_graph),
                    "triton_pct_of_cublas_graph": _pct(cub_graph, tri_graph),
                }
            )
        torch.cuda.empty_cache()
        return {
            "mode": "sm80_fp16_bf16_gemm_vs_cublas",
            "note": "Native FP8 QMMA requires sm_89+; running A100 FP16/BF16 Tensor Core GEMM vs cuBLAS.",
            "a100_gemm_vs_cublas": rows,
        }

    has_scaled_mm = hasattr(torch, "_scaled_mm")
    shapes = [
        ("1024x1024x1024", 1024, 1024, 1024),
        ("2048x2048x2048", 2048, 2048, 2048),
        ("4096x4096x4096", 4096, 4096, 4096),
        ("llama8b-ffn-4096x4096x14336", 4096, 4096, 14336),
        ("llama8b-prefill-512x4096x14336", 512, 4096, 14336),
    ]
    rows = []
    for name, m, k, n in shapes:
        torch.manual_seed(101 + m)
        a = torch.randn(m, k, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
        b = torch.randn(k, n, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
        qa, sa = quantize_fp8(a)
        qb_row, sb = quantize_fp8(b)
        qb_col = qb_row.t().contiguous().t()
        flops = 2.0 * m * n * k

        if name == "4096x4096x4096":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena1-gemm-fp8-4096")
            out_tri = ops.matmul_fp8(qa, qb_col, sa, sb, out_dtype=torch.float16, backend="triton")
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        else:
            out_tri = ops.matmul_fp8(qa, qb_col, sa, sb, out_dtype=torch.float16, backend="triton")

        tri_cold = _time_cold_l2(
            lambda: ops.matmul_fp8(qa, qb_col, sa, sb, out_dtype=torch.float16, backend="triton"),
            warmup=6,
            samples=21,
        )
        tri_graph = _time_cuda_graph(
            lambda: ops.matmul_fp8(qa, qb_col, sa, sb, out_dtype=torch.float16, backend="triton"),
            warmup=6,
            samples=21,
            repeats=5 if m * n * k >= 4096**3 else 10,
        )
        fp16_cold = _time_cold_l2(lambda: torch.mm(a, b), warmup=6, samples=21)
        fp16_graph = _time_cuda_graph(
            lambda: torch.mm(a, b), warmup=6, samples=21, repeats=5 if m * n * k >= 4096**3 else 10
        )

        row: dict = {
            "shape": name,
            "triton_fp8_cold_ms": round(tri_cold, 4),
            "triton_fp8_cold_tflops": _tflops(flops, tri_cold),
            "triton_fp8_graph_ms": round(tri_graph, 4),
            "triton_fp8_graph_tflops": _tflops(flops, tri_graph),
            "cublas_fp16_cold_tflops": _tflops(flops, fp16_cold),
            "cublas_fp16_graph_tflops": _tflops(flops, fp16_graph),
            "speedup_vs_fp16_cold": round(fp16_cold / tri_cold, 3),
            "speedup_vs_fp16_graph": round(fp16_graph / tri_graph, 3),
        }

        if has_scaled_mm:
            out_lt = torch._scaled_mm(qa, qb_col, scale_a=sa, scale_b=sb, out_dtype=torch.float16)
            lt_cold = _time_cold_l2(
                lambda: torch._scaled_mm(qa, qb_col, scale_a=sa, scale_b=sb, out_dtype=torch.float16),
                warmup=6,
                samples=21,
            )
            lt_graph = _time_cuda_graph(
                lambda: torch._scaled_mm(qa, qb_col, scale_a=sa, scale_b=sb, out_dtype=torch.float16),
                warmup=6,
                samples=21,
                repeats=5 if m * n * k >= 4096**3 else 10,
            )
            row["cublaslt_fp8"] = {
                "cold_ms": round(lt_cold, 4),
                "cold_tflops": _tflops(flops, lt_cold),
                "graph_ms": round(lt_graph, 4),
                "graph_tflops": _tflops(flops, lt_graph),
                "triton_pct_of_cublaslt_cold": _pct(lt_cold, tri_cold),
                "triton_pct_of_cublaslt_graph": _pct(lt_graph, tri_graph),
                "max_abs_vs_cublaslt": round(float((out_tri.float() - out_lt.float()).abs().max().item()), 6),
            }
        rows.append(row)

    # DeepSeek-V3 Blockwise Scaled FP8 GEMM (1x128 A-scale x 128x128 B-scale)
    blk_rows = []
    for name, m, k, n in [("2048x2048x2048", 2048, 2048, 2048), ("4096x4096x4096", 4096, 4096, 4096)]:
        torch.manual_seed(202 + m)
        a = torch.randn(m, k, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
        # Inject massive-activation sink outlier (rows 0..3 = 16000.0 vs ~0.02 normal -> >7e5 ratio)
        # where per-tensor e4m3fn underflows normal tokens to zero while DeepSeek-V3 1x128 isolates it.
        a[:4, :16] = 16000.0
        b = torch.randn(k, n, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
        exact = torch.mm(a.float(), b.float()).to(torch.float16)

        qa_pt, sa_pt = quantize_fp8(a)
        qb_pt_r, sb_pt = quantize_fp8(b)
        out_pt = ops.matmul_fp8(
            qa_pt, qb_pt_r.t().contiguous().t(), sa_pt, sb_pt, out_dtype=torch.float16, backend="triton"
        )

        qa_bk, sa_bk, qb_bk, sb_bk = quantize_fp8_blockwise(a, b)
        if name == "4096x4096x4096":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena1-gemm-fp8-blockwise")
            out_bk = ops.matmul_fp8_blockwise(qa_bk, qb_bk, sa_bk, sb_bk, out_dtype=torch.float16, backend="triton")
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        else:
            out_bk = ops.matmul_fp8_blockwise(qa_bk, qb_bk, sa_bk, sb_bk, out_dtype=torch.float16, backend="triton")

        flops = 2.0 * m * n * k
        bk_cold = _time_cold_l2(
            lambda: ops.matmul_fp8_blockwise(qa_bk, qb_bk, sa_bk, sb_bk, out_dtype=torch.float16, backend="triton"),
            warmup=6,
            samples=21,
        )
        bk_graph = _time_cuda_graph(
            lambda: ops.matmul_fp8_blockwise(qa_bk, qb_bk, sa_bk, sb_bk, out_dtype=torch.float16, backend="triton"),
            warmup=6,
            samples=21,
            repeats=5 if m >= 4096 else 10,
        )
        err_pt = float((out_pt[4:].float() - exact[4:].float()).abs().max().item())
        err_bk = float((out_bk[4:].float() - exact[4:].float()).abs().max().item())
        rmse_pt = float((out_pt[4:].float() - exact[4:].float()).square().mean().sqrt().item())
        rmse_bk = float((out_bk[4:].float() - exact[4:].float()).square().mean().sqrt().item())
        blk_rows.append(
            {
                "shape": name,
                "cold_ms": round(bk_cold, 4),
                "cold_tflops": _tflops(flops, bk_cold),
                "graph_ms": round(bk_graph, 4),
                "graph_tflops": _tflops(flops, bk_graph),
                "normal_tok_pertensor_max_abs": round(err_pt, 5),
                "normal_tok_blockwise_max_abs": round(err_bk, 5),
                "normal_tok_pertensor_rmse": round(rmse_pt, 6),
                "normal_tok_blockwise_rmse": round(rmse_bk, 6),
                "accuracy_improvement_x": round(err_pt / max(err_bk, 1e-8), 2),
                "rmse_improvement_x": round(rmse_pt / max(rmse_bk, 1e-8), 2),
            }
        )

    # Diagnostic sweep at 4096^3 to measure register/maxnreg/tile impact (esp. Triton 3.9!)
    sweep = []
    a4 = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * (1.0 / 64.0)
    b4 = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * (1.0 / 64.0)
    qa4, sa4 = quantize_fp8(a4)
    qb4_r, sb4 = quantize_fp8(b4)
    qb4_c = qb4_r.t().contiguous().t()
    flops_4k = 2.0 * 4096 * 4096 * 4096
    for cfg in [
        {"bm": 128, "bn": 128, "bk": 128, "group": 8, "warps": 8, "stages": 3, "persistent": True},
        {"bm": 128, "bn": 128, "bk": 128, "group": 8, "warps": 8, "stages": 2, "persistent": True},
        {"bm": 128, "bn": 128, "bk": 128, "group": 8, "warps": 8, "stages": 3, "persistent": False},
        {"bm": 128, "bn": 128, "bk": 128, "group": 8, "warps": 8, "stages": 3, "persistent": True, "maxnreg": 168},
        {"bm": 128, "bn": 128, "bk": 128, "group": 8, "warps": 8, "stages": 3, "persistent": True, "maxnreg": 128},
        {"bm": 128, "bn": 256, "bk": 64, "group": 8, "warps": 8, "stages": 3, "persistent": True},
        {"bm": 64, "bn": 128, "bk": 128, "group": 8, "warps": 4, "stages": 3, "persistent": True},
    ]:
        try:
            ms_g = _time_cuda_graph(
                lambda c=cfg: ops.matmul_fp8(
                    qa4, qb4_c, sa4, sb4, out_dtype=torch.float16, config=c, persistent=c["persistent"], backend="triton"
                ),
                warmup=4,
                samples=15,
                repeats=5,
            )
            sweep.append({"config": cfg, "graph_ms": round(ms_g, 4), "tflops_graph": _tflops(flops_4k, ms_g)})
        except Exception as exc:
            sweep.append({"config": cfg, "error": str(exc)})
    torch.cuda.empty_cache()
    return {"fp8_vs_cublaslt": rows, "deepseek_blockwise_fp8": blk_rows, "fp8_4096_sweep": sweep}


def run_arena2_serving_attention(sol_hbm_gbps: float) -> dict:
    """Arena 2: Serving Attention (Cold-L2 + Graph) vs FlashInfer (if installed) & PyTorch SDPA."""
    flashinfer = None
    try:
        import flashinfer as _fi  # type: ignore

        flashinfer = _fi
    except Exception:
        flashinfer = None

    gqa_rows = []
    for b, h_q, h_kv, n_kv, d, bs in [
        (1, 14, 2, 2048, 64, 32),
        (1, 14, 2, 8192, 64, 32),
        (1, 32, 8, 8192, 128, 32),   # Llama-3-8B single-req long context (33.5 MB KV!)
        (8, 32, 8, 2048, 128, 32),   # Llama-3-8B batch-8 (67 MB KV > L2!)
        (32, 14, 2, 2048, 64, 32),   # High-batch continuous batching (33.5 MB KV!)
    ]:
        torch.manual_seed(300 + b + n_kv + d)
        nb_seq = (n_kv + bs - 1) // bs
        total_blks = b * nb_seq
        q = torch.randn(b, h_q, 1, d, device="cuda", dtype=torch.float16) * 0.25
        k_cache = torch.randn(total_blks, bs, h_kv, d, device="cuda", dtype=torch.float16) * 0.25
        v_cache = torch.randn(total_blks, bs, h_kv, d, device="cuda", dtype=torch.float16) * 0.25
        perm = torch.randperm(total_blks, device="cuda", dtype=torch.int32)
        bt = perm.view(b, nb_seq).contiguous()
        sl = torch.full((b,), n_kv, device="cuda", dtype=torch.int32)
        k_fp8, v_fp8, ks, vs = quantize_kv_fp8(k_cache, v_cache, per_head=True)

        # Contiguous SDPA baseline (zero page-table overhead for PyTorch!)
        k_contig = torch.stack(
            [k_cache[bt[bi].long()].reshape(-1, h_kv, d)[:n_kv].transpose(0, 1) for bi in range(b)]
        ).contiguous()
        v_contig = torch.stack(
            [v_cache[bt[bi].long()].reshape(-1, h_kv, d)[:n_kv].transpose(0, 1) for bi in range(b)]
        ).contiguous()
        kv_bytes = 2 * b * h_kv * n_kv * d * 2

        out_tri = ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv="auto", backend="triton")
        out_sdpa = F.scaled_dot_product_attention(q, k_contig, v_contig, enable_gqa=True)
        max_abs = float((out_tri.float() - out_sdpa.float()).abs().max().item())

        tri_cold = _time_cold_l2(
            lambda: ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv="auto", backend="triton")
        )
        tri_graph = _time_cuda_graph(
            lambda: ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv="auto", backend="triton")
        )
        fp8_cold = _time_cold_l2(
            lambda: ops.gqa_paged_decode(
                q, k_fp8, v_fp8, bt, sl, k_scale=ks, v_scale=vs, split_kv="auto", backend="triton"
            )
        )
        fp8_graph = _time_cuda_graph(
            lambda: ops.gqa_paged_decode(
                q, k_fp8, v_fp8, bt, sl, k_scale=ks, v_scale=vs, split_kv="auto", backend="triton"
            )
        )
        sdpa_cold = _time_cold_l2(
            lambda: F.scaled_dot_product_attention(q, k_contig, v_contig, enable_gqa=True)
        )
        sdpa_graph = _time_cuda_graph(
            lambda: F.scaled_dot_product_attention(q, k_contig, v_contig, enable_gqa=True)
        )

        tri_cold_bw = _gbps(kv_bytes, tri_cold)
        row: dict = {
            "shape": f"B={b},Hq={h_q},Hkv={h_kv},N={n_kv},D={d},BS={bs}",
            "kv_mb_fp16": round(kv_bytes / (1024 * 1024), 2),
            "max_abs_vs_sdpa": round(max_abs, 6),
            "cold_l2": {
                "triton_fp16_ms": round(tri_cold, 5),
                "triton_fp8_ms": round(fp8_cold, 5),
                "sdpa_contig_ms": round(sdpa_cold, 5),
                "speedup_fp16_vs_sdpa": round(sdpa_cold / tri_cold, 3),
                "speedup_fp8_vs_sdpa": round(sdpa_cold / fp8_cold, 3),
                "triton_bw_gbps": tri_cold_bw,
                "pct_hbm_sol": _pct(tri_cold_bw, sol_hbm_gbps),
            },
            "cuda_graph": {
                "triton_fp16_ms": round(tri_graph, 5),
                "triton_fp8_ms": round(fp8_graph, 5),
                "sdpa_contig_ms": round(sdpa_graph, 5),
                "speedup_fp16_vs_sdpa": round(sdpa_graph / tri_graph, 3),
                "speedup_fp8_vs_sdpa": round(sdpa_graph / fp8_graph, 3),
                "triton_bw_gbps": _gbps(kv_bytes, tri_graph),
            },
        }

        # Head-to-head vs FlashInfer Paged Decode (Tensor Core mode when supported!)
        if flashinfer is not None:
            try:
                ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
                try:
                    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                        ws, kv_layout="NHD", use_tensor_cores=True
                    )
                    fi_mode = "tensor_cores"
                except TypeError:
                    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
                    fi_mode = "default"
                indptr = torch.arange(0, b + 1, device="cuda", dtype=torch.int32) * nb_seq
                indices = bt.reshape(-1).contiguous()
                last_len = torch.full((b,), ((n_kv - 1) % bs) + 1, device="cuda", dtype=torch.int32)
                plan_sig = inspect.signature(wrapper.plan).parameters
                plan_kw: dict = {
                    "num_qo_heads": h_q,
                    "num_kv_heads": h_kv,
                    "head_dim": d,
                    "page_size": bs,
                    "pos_encoding_mode": "NONE",
                    "q_data_type": torch.float16,
                }
                if "kv_data_type" in plan_sig:
                    plan_kw["kv_data_type"] = torch.float16
                elif "data_type" in plan_sig:
                    plan_kw["data_type"] = torch.float16
                try:
                    wrapper.plan(indptr, indices, last_len, **plan_kw)
                except Exception:
                    wrapper.plan(indptr.cpu(), indices.cpu(), last_len.cpu(), **plan_kw)
                q_fi = q.squeeze(2).contiguous()
                kv_fi = (k_cache, v_cache)
                out_fi = wrapper.run(q_fi, kv_fi)
                fi_err = float((out_tri.squeeze(2).float() - out_fi.float()).abs().max().item())
                fi_cold = _time_cold_l2(lambda: wrapper.run(q_fi, kv_fi))
                fi_graph = _time_cuda_graph(lambda: wrapper.run(q_fi, kv_fi))
                row["flashinfer"] = {
                    "mode": fi_mode,
                    "cold_ms": round(fi_cold, 5),
                    "graph_ms": round(fi_graph, 5),
                    "triton_vs_flashinfer_cold": round(fi_cold / tri_cold, 3),
                    "triton_vs_flashinfer_graph": round(fi_graph / tri_graph, 3),
                    "triton_fp8_vs_flashinfer_graph": round(fi_graph / fp8_graph, 3),
                    "max_abs_vs_flashinfer": round(fi_err, 6),
                }
            except Exception as exc:
                row["flashinfer"] = {"error": str(exc)}

        gqa_rows.append(row)

    # DeepSeek-MLA Paged Decode (Cold-L2 + Graph up to N=16384!)
    mla_rows = []
    for n_kv in (2048, 8192, 16384):
        b, h, dc, dr, bs = 1, 16, 128, 64, 32
        nb = (n_kv + bs - 1) // bs
        qn = torch.randn(b, h, 1, dc, device="cuda", dtype=torch.float16) * 0.25
        qr = torch.randn(b, h, 1, dr, device="cuda", dtype=torch.float16) * 0.25
        kv_c = torch.randn(nb, bs, dc, device="cuda", dtype=torch.float16) * 0.25
        kr_c = torch.randn(nb, bs, dr, device="cuda", dtype=torch.float16) * 0.25
        bt = torch.randperm(nb, device="cuda", dtype=torch.int32).view(1, nb)
        sl = torch.tensor([n_kv], device="cuda", dtype=torch.int32)
        kv_fp8, kr_fp8, kvs, krs = quantize_mla_kv_fp8(kv_c, kr_c)
        kv_bytes = n_kv * (dc + dr) * 2
        c_ms = _time_cold_l2(
            lambda: ops.mla_paged_decode(qn, qr, kv_c, kr_c, bt, sl, split_kv="auto", backend="triton")
        )
        g_ms = _time_cuda_graph(
            lambda: ops.mla_paged_decode(qn, qr, kv_c, kr_c, bt, sl, split_kv="auto", backend="triton")
        )
        g_fp8 = _time_cuda_graph(
            lambda: ops.mla_paged_decode(
                qn, qr, kv_fp8, kr_fp8, bt, sl, kv_scale=kvs, k_rope_scale=krs, split_kv="auto", backend="triton"
            )
        )
        mla_rows.append(
            {
                "shape": f"B=1,H=16,Dc=128,Dr=64,N={n_kv},BS=32",
                "kv_mb_fp16": round(kv_bytes / (1024 * 1024), 2),
                "cold_ms": round(c_ms, 5),
                "graph_ms": round(g_ms, 5),
                "fp8_graph_ms": round(g_fp8, 5),
                "graph_bw_gbps": _gbps(kv_bytes, g_ms),
                "cold_pct_hbm_sol": _pct(_gbps(kv_bytes, c_ms), sol_hbm_gbps),
            }
        )

    torch.cuda.empty_cache()
    return {"gqa_paged_decode": gqa_rows, "mla_paged_decode": mla_rows}


def run_arena3_llm_ops_and_linear_ce(sol_hbm_gbps: float, capture_root: Path) -> dict:
    """Arena 3: Vocab-Tiled Flash Linear+CE, RMSNorm, SwiGLU vs Liger-Kernel & torch.compile."""
    liger_rms_cls = None
    liger_flce_cls = None
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import (  # type: ignore
            LigerFusedLinearCrossEntropyLoss,
        )
        from liger_kernel.transformers.rms_norm import LigerRMSNorm  # type: ignore

        liger_rms_cls = LigerRMSNorm
        liger_flce_cls = LigerFusedLinearCrossEntropyLoss
    except Exception:
        pass

    results: dict = {}

    # 3A. RMSNorm (2048 x 4096, 16 MB in + 16 MB out = 32 MB)
    x = torch.randn(2048, 4096, device="cuda", dtype=torch.float16)
    w = torch.ones(4096, device="cuda", dtype=torch.float16)
    rms_bytes = 2 * x.numel() * x.element_size()

    def _torch_rms(inp, wt):
        xf = inp.float()
        return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * wt.float()).to(inp.dtype)

    compiled_rms = torch.compile(_torch_rms, mode="max-autotune-no-cudagraphs")
    _ = compiled_rms(x, w)

    tri_c = _time_cold_l2(lambda: ops.rmsnorm(x, w, eps=1e-6, backend="triton"))
    tri_g = _time_cuda_graph(lambda: ops.rmsnorm(x, w, eps=1e-6, backend="triton"))
    ref_c = _time_cold_l2(lambda: _torch_rms(x, w))
    ref_g = _time_cuda_graph(lambda: _torch_rms(x, w))
    cmp_c = _time_cold_l2(lambda: compiled_rms(x, w))
    cmp_g = _time_cuda_graph(lambda: compiled_rms(x, w))
    rms_entry: dict = {
        "shape": "2048x4096",
        "triton_cold_ms": round(tri_c, 5),
        "triton_cold_bw_gbps": _gbps(rms_bytes, tri_c),
        "triton_cold_pct_sol": _pct(_gbps(rms_bytes, tri_c), sol_hbm_gbps),
        "triton_graph_ms": round(tri_g, 5),
        "torch_eager_cold_ms": round(ref_c, 5),
        "torch_eager_graph_ms": round(ref_g, 5),
        "torch_compile_cold_ms": round(cmp_c, 5),
        "torch_compile_graph_ms": round(cmp_g, 5),
        "speedup_vs_compile_cold": round(cmp_c / tri_c, 3),
        "speedup_vs_compile_graph": round(cmp_g / tri_g, 3),
    }
    if liger_rms_cls is not None:
        liger_rms = liger_rms_cls(4096, eps=1e-6).to(device="cuda", dtype=torch.float16)
        liger_rms.weight.data.copy_(w)
        lig_c = _time_cold_l2(lambda: liger_rms(x))
        lig_g = _time_cuda_graph(lambda: liger_rms(x))
        rms_entry["liger_kernel"] = {
            "cold_ms": round(lig_c, 5),
            "graph_ms": round(lig_g, 5),
            "triton_vs_liger_cold": round(lig_c / tri_c, 3),
            "triton_vs_liger_graph": round(lig_g / tri_g, 3),
        }
    results["rmsnorm_2048x4096"] = rms_entry

    # 3B. SwiGLU Packed (2048 x 14336, Llama-3-8B FFN: 117 MB in + 58.7 MB out = 176 MB > L2!)
    gu = torch.randn(2048, 28672, device="cuda", dtype=torch.float16)
    sw_bytes = (gu.numel() + gu.numel() // 2) * gu.element_size()

    def _torch_sw_packed(t):
        g, u = t.chunk(2, dim=-1)
        return (F.silu(g.float()) * u.float()).to(t.dtype)

    compiled_sw = torch.compile(_torch_sw_packed, mode="max-autotune-no-cudagraphs")
    _ = compiled_sw(gu)
    sw_tri_c = _time_cold_l2(lambda: ops.swiglu_packed(gu, backend="triton"))
    sw_tri_g = _time_cuda_graph(lambda: ops.swiglu_packed(gu, backend="triton"))
    sw_ref_c = _time_cold_l2(lambda: _torch_sw_packed(gu))
    sw_cmp_c = _time_cold_l2(lambda: compiled_sw(gu))
    sw_cmp_g = _time_cuda_graph(lambda: compiled_sw(gu))
    results["swiglu_packed_2048x14336"] = {
        "shape": "2048x14336 (Llama3-8B FFN, 176 MB HBM)",
        "triton_cold_ms": round(sw_tri_c, 5),
        "triton_cold_bw_gbps": _gbps(sw_bytes, sw_tri_c),
        "triton_cold_pct_sol": _pct(_gbps(sw_bytes, sw_tri_c), sol_hbm_gbps),
        "triton_graph_ms": round(sw_tri_g, 5),
        "torch_eager_cold_ms": round(sw_ref_c, 5),
        "torch_compile_cold_ms": round(sw_cmp_c, 5),
        "torch_compile_graph_ms": round(sw_cmp_g, 5),
        "speedup_vs_eager_cold": round(sw_ref_c / sw_tri_c, 3),
        "speedup_vs_compile_cold": round(sw_cmp_c / sw_tri_c, 3),
        "speedup_vs_compile_graph": round(sw_cmp_g / sw_tri_g, 3),
    }
    torch.cuda.empty_cache()

    # 3C. Vocab-Tiled Flash Linear + CrossEntropy (V=32000 AND Llama-3 V=128256!)
    ce_rows = []
    for label, m_ce, h_ce, v_ce in [
        ("v32000_llama2", 2048, 1024, 32000),
        ("v128256_llama3", 2048, 1024, 128256),
    ]:
        torch.manual_seed(404 + v_ce)
        x_ce = torch.randn(m_ce, h_ce, device="cuda", dtype=torch.float16) * 0.25
        w_ce = torch.randn(v_ce, h_ce, device="cuda", dtype=torch.float16) * (1.0 / (h_ce**0.5))
        tgt_ce = torch.randint(0, v_ce, (m_ce,), device="cuda", dtype=torch.int64)

        if label == "v32000_llama2":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena3-flash-linear-ce")
            xt = x_ce.clone().requires_grad_(True)
            wt = w_ce.clone().requires_grad_(True)
            lt = fused_linear_cross_entropy_autograd(xt, wt, tgt_ce, chunk_size=256)
            lt.backward()
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

        def _run_triton_ce():
            xt = x_ce.clone().requires_grad_(True)
            wt = w_ce.clone().requires_grad_(True)
            loss = fused_linear_cross_entropy_autograd(xt, wt, tgt_ce, chunk_size=256)
            loss.backward()
            return loss, xt.grad, wt.grad

        def _run_torch_ce():
            xr = x_ce.clone().requires_grad_(True)
            wr = w_ce.clone().requires_grad_(True)
            loss = F.cross_entropy(F.linear(xr, wr).float(), tgt_ce)
            loss.backward()
            return loss, xr.grad, wr.grad

        # Parity check
        l_t, gx_t, gw_t = _run_triton_ce()
        l_r, gx_r, gw_r = _run_torch_ce()
        loss_err = float((l_t - l_r).abs().item())
        gx_err = float((gx_t.float() - gx_r.float()).abs().max().item())
        gw_err = float((gw_t.float() - gw_r.float()).abs().max().item())

        # Peak VRAM & Timing (Triton)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        _run_triton_ce()
        torch.cuda.synchronize()
        tri_peak_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)
        tri_ms = _time_cuda_event(_run_triton_ce, warmup=3, samples=9, repeats=1)

        # Peak VRAM & Timing (PyTorch Materialized)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        _run_torch_ce()
        torch.cuda.synchronize()
        ref_peak_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)
        ref_ms = _time_cuda_event(_run_torch_ce, warmup=3, samples=9, repeats=1)

        entry: dict = {
            "case": label,
            "shape": f"M={m_ce},H={h_ce},V={v_ce}",
            "parity": {
                "loss_max_abs": round(loss_err, 6),
                "grad_x_max_abs": round(gx_err, 6),
                "grad_w_max_abs": round(gw_err, 6),
            },
            "triton_fwd_bwd_ms": round(tri_ms, 4),
            "torch_fwd_bwd_ms": round(ref_ms, 4),
            "speedup_vs_torch": round(ref_ms / tri_ms, 3),
            "triton_peak_delta_mb": round(tri_peak_mb, 2),
            "torch_peak_delta_mb": round(ref_peak_mb, 2),
            "vram_saved_mb": round(ref_peak_mb - tri_peak_mb, 2),
            "vram_reduction_x": round(ref_peak_mb / max(tri_peak_mb, 1e-6), 2),
        }

        if liger_flce_cls is not None:
            try:
                liger_ce = liger_flce_cls()

                def _run_liger_ce():
                    xl = x_ce.clone().requires_grad_(True)
                    wl = w_ce.clone().requires_grad_(True)
                    loss = liger_ce(wl, xl, tgt_ce)
                    loss.backward()
                    return loss

                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                base_mem = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                _run_liger_ce()
                torch.cuda.synchronize()
                lig_peak_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)
                lig_ms = _time_cuda_event(_run_liger_ce, warmup=3, samples=9, repeats=1)
                entry["liger_kernel"] = {
                    "fwd_bwd_ms": round(lig_ms, 4),
                    "peak_delta_mb": round(lig_peak_mb, 2),
                    "triton_vs_liger_speedup": round(lig_ms / tri_ms, 3),
                    "triton_vs_liger_vram_ratio": round(lig_peak_mb / max(tri_peak_mb, 1e-6), 2),
                }
            except Exception as exc:
                entry["liger_kernel"] = {"error": str(exc)}

        ce_rows.append(entry)
        torch.cuda.empty_cache()

    results["fused_linear_ce"] = ce_rows
    return results


def run_arena4_decode_gemv(sol_hbm_gbps: float, capture_root: Path) -> dict:
    """Arena 4: Decode GEMV & W8A16 (TRUE Cold-L2 64 MB Flush + Hot-L2 Graph) vs cuBLAS."""
    shapes = [
        ("qwen05b-qkv-m1", 1, 896, 1152),
        ("qwen05b-up-m1", 1, 896, 4864),
        ("qwen05b-down-m1", 1, 4864, 896),
        ("llama1b-up-m1", 1, 2048, 8192),
        ("llama8b-proj-m1", 1, 4096, 4096),
        ("llama8b-up-m1", 1, 4096, 14336),
        ("llama8b-down-m1", 1, 14336, 4096),
    ]
    rows = []
    for cid, m, k, n in shapes:
        torch.manual_seed(500 + n)
        a = torch.randn(m, k, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
        b = torch.randn(k, n, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
        bf = b.float()
        sb = (bf.abs().amax(dim=0).clamp_min(1e-6) / 448.0).to(torch.float32).contiguous()
        b_fp8 = (bf / sb[None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

        if cid in {"qwen05b-qkv-m1", "llama8b-up-m1"}:
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / f"arena4-{cid}")
            out_tri = ops.gemv(a, b, backend="triton")
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        else:
            out_tri = ops.gemv(a, b, backend="triton")
        out_ref = torch.mm(a, b)
        max_abs = float((out_tri.float() - out_ref.float()).abs().max().item())

        w_bytes_fp16 = k * n * 2
        w_bytes_fp8 = k * n

        tri_cold = _time_cold_l2(lambda: ops.gemv(a, b, backend="triton"))
        cub_cold = _time_cold_l2(lambda: torch.mm(a, b))
        fp8_cold = _time_cold_l2(lambda: ops.gemv(a, b_fp8, scale_b=sb, backend="triton"))

        tri_graph = _time_cuda_graph(lambda: ops.gemv(a, b, backend="triton"))
        cub_graph = _time_cuda_graph(lambda: torch.mm(a, b))
        fp8_graph = _time_cuda_graph(lambda: ops.gemv(a, b_fp8, scale_b=sb, backend="triton"))

        tri_cold_bw = _gbps(w_bytes_fp16, tri_cold)
        rows.append(
            {
                "case_id": cid,
                "shape": f"{m}x{k}x{n}",
                "weight_mb_fp16": round(w_bytes_fp16 / (1024 * 1024), 2),
                "max_abs": round(max_abs, 6),
                "cold_l2": {
                    "triton_fp16_ms": round(tri_cold, 5),
                    "cublas_fp16_ms": round(cub_cold, 5),
                    "triton_w8a16_ms": round(fp8_cold, 5),
                    "speedup_fp16_vs_cublas": round(cub_cold / tri_cold, 3),
                    "speedup_w8a16_vs_fp16_cublas": round(cub_cold / fp8_cold, 3),
                    "triton_fp16_bw_gbps": tri_cold_bw,
                    "pct_hbm_sol": _pct(tri_cold_bw, sol_hbm_gbps),
                    "w8a16_eff_bw_gbps": _gbps(w_bytes_fp8, fp8_cold),
                },
                "cuda_graph": {
                    "triton_fp16_ms": round(tri_graph, 5),
                    "cublas_fp16_ms": round(cub_graph, 5),
                    "triton_w8a16_ms": round(fp8_graph, 5),
                    "speedup_fp16_vs_cublas": round(cub_graph / tri_graph, 3),
                    "speedup_w8a16_vs_fp16_cublas": round(cub_graph / fp8_graph, 3),
                },
            }
        )

    torch.cuda.empty_cache()
    return {"decode_gemv": rows}


def run_arena5_e2e_vs_compile() -> dict:
    """Arena 5: Full-Model E2E vs PyTorch Eager AND torch.compile(mode='reduce-overhead')."""
    out: dict = {}

    def _bench_gqa_preset(preset_name: str, modern: bool, prompt_len: int) -> dict:
        torch.manual_seed(600)
        cfg = GQA_PRESETS[preset_name]
        model = GQALM(cfg, use_modern_llm_ops=modern).to(device="cuda", dtype=torch.float16).eval()
        prompt = torch.randn(1, prompt_len, cfg.hidden_size, device="cuda", dtype=torch.float16) * 0.25
        tok = torch.randn(1, 1, cfg.hidden_size, device="cuda", dtype=torch.float16) * 0.25

        c_ref = model.make_cache(1, device="cuda", dtype=torch.float16)
        c_tri = model.make_cache(1, device="cuda", dtype=torch.float16)
        c_cmp = model.make_cache(1, device="cuda", dtype=torch.float16)

        y_p_ref = model(prompt, kv_cache=c_ref, pos=0, backend="torch")
        y_p_tri = model(prompt, kv_cache=c_tri, pos=0, backend="triton")
        prefill_err = float((y_p_tri.float() - y_p_ref.float()).abs().max().item())

        # Prefill TTFT: PyTorch Eager vs Triton Dynamic Eager vs Triton CubinSequence
        p_ref_ms = _time_cuda_event(lambda: model(prompt, kv_cache=c_ref, pos=0, backend="torch"), warmup=4, samples=11, repeats=1)
        p_cpp_ms = _time_cuda_event(lambda: model(prompt, kv_cache=c_tri, pos=0, backend="triton"), warmup=4, samples=11, repeats=1)

        os.environ["TRITON_LAB_DISABLE_CPP_PREFILL"] = "1"
        p_dyn_ms = _time_cuda_event(lambda: model(prompt, kv_cache=c_tri, pos=0, backend="triton"), warmup=4, samples=11, repeats=1)
        os.environ.pop("TRITON_LAB_DISABLE_CPP_PREFILL", None)

        # torch.compile(mode="reduce-overhead") Prefill & Decode baseline
        compile_info: dict = {}
        try:
            def _prefill_step(inp):
                return model(inp, kv_cache=c_cmp, pos=0, backend="torch")

            def _decode_step(inp):
                return model(inp, kv_cache=c_cmp, pos=prompt_len, backend="torch")

            cmp_prefill = torch.compile(_prefill_step, mode="reduce-overhead")

            def _run_cmp_prefill():
                if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                return cmp_prefill(prompt)

            _ = _run_cmp_prefill()
            p_cmp_ms = _time_cuda_event(_run_cmp_prefill, warmup=4, samples=11, repeats=1)

            cmp_decode = torch.compile(_decode_step, mode="reduce-overhead")

            def _run_cmp_decode():
                if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                    torch.compiler.cudagraph_mark_step_begin()
                return cmp_decode(tok)

            _ = _run_cmp_decode()
            d_cmp_ms = _time_cuda_event(_run_cmp_decode, warmup=6, samples=15, repeats=2)
            compile_info = {
                "prefill_ttft_ms": round(p_cmp_ms, 4),
                "decode_tpot_ms": round(d_cmp_ms, 4),
            }
        except Exception as exc:
            compile_info = {"error": str(exc)}

        # Re-seed KV cache cleanly before decode timing
        model(prompt, kv_cache=c_ref, pos=0, backend="torch")
        model(prompt, kv_cache=c_tri, pos=0, backend="triton")

        y_d_ref = model(tok, kv_cache=c_ref, pos=prompt_len, backend="torch")
        y_d_tri = model(tok, kv_cache=c_tri, pos=prompt_len, backend="triton")
        decode_err = float((y_d_tri.float() - y_d_ref.float()).abs().max().item())

        d_ref_ev = _time_cuda_event(lambda: model(tok, kv_cache=c_ref, pos=prompt_len, backend="torch"), warmup=4, samples=15, repeats=2)
        d_tri_ev = _time_cuda_event(lambda: model(tok, kv_cache=c_tri, pos=prompt_len, backend="triton"), warmup=4, samples=15, repeats=2)
        d_ref_gr = _time_cuda_graph(lambda: model(tok, kv_cache=c_ref, pos=prompt_len, backend="torch"), warmup=4, samples=15, repeats=3)
        d_tri_gr = _time_cuda_graph(lambda: model(tok, kv_cache=c_tri, pos=prompt_len, backend="triton"), warmup=4, samples=15, repeats=3)

        # W8A16 FP8 full-model C++ CubinSequence decode
        model.enable_fp8_w8a16()
        dec_w8 = prepare_gqa_lm_decode_cpp(model, c_tri)
        d_w8_ev = _time_cuda_event(lambda: dec_w8(tok, prompt_len), warmup=4, samples=15, repeats=2)
        d_w8_gr = _time_cuda_graph(lambda: dec_w8(tok, prompt_len), warmup=4, samples=15, repeats=3)
        model.disable_fp8_w8a16()

        entry: dict = {
            "preset": preset_name,
            "layers": cfg.num_hidden_layers,
            "use_modern_llm_ops": modern,
            "prompt_len": prompt_len,
            "parity": {
                "prefill_max_abs": round(prefill_err, 6),
                "decode_max_abs": round(decode_err, 6),
            },
            "prefill_ttft_event": {
                "torch_eager_ms": round(p_ref_ms, 4),
                "triton_dynamic_eager_ms": round(p_dyn_ms, 4),
                "triton_cpp_sequence_ms": round(p_cpp_ms, 4),
                "speedup_dynamic_vs_torch": round(p_ref_ms / p_dyn_ms, 3),
                "speedup_cpp_vs_torch": round(p_ref_ms / p_cpp_ms, 3),
            },
            "decode_tpot": {
                "torch_eager_event_ms": round(d_ref_ev, 4),
                "triton_fp16_event_ms": round(d_tri_ev, 4),
                "triton_w8a16_event_ms": round(d_w8_ev, 4),
                "speedup_fp16_event_vs_torch": round(d_ref_ev / d_tri_ev, 3),
                "speedup_w8a16_event_vs_torch": round(d_ref_ev / d_w8_ev, 3),
                "torch_eager_graph_ms": round(d_ref_gr, 4),
                "triton_fp16_graph_ms": round(d_tri_gr, 4),
                "triton_w8a16_graph_ms": round(d_w8_gr, 4),
                "speedup_fp16_graph_vs_torch": round(d_ref_gr / d_tri_gr, 3),
                "speedup_w8a16_graph_vs_torch": round(d_ref_gr / d_w8_gr, 3),
            },
            "torch_compile_reduce_overhead": compile_info,
        }
        if "prefill_ttft_ms" in compile_info:
            entry["prefill_ttft_event"]["speedup_cpp_vs_compile"] = round(
                compile_info["prefill_ttft_ms"] / p_cpp_ms, 3
            )
            entry["decode_tpot"]["speedup_fp16_graph_vs_compile"] = round(
                compile_info["decode_tpot_ms"] / d_tri_gr, 3
            )
            entry["decode_tpot"]["speedup_w8a16_graph_vs_compile"] = round(
                compile_info["decode_tpot_ms"] / d_w8_gr, 3
            )

        gc.collect()
        torch.cuda.empty_cache()
        return entry

    out["qwen25_05b_standard"] = _bench_gqa_preset("qwen2.5-0.5b", modern=False, prompt_len=512)
    out["qwen25_05b_modern"] = _bench_gqa_preset("qwen2.5-0.5b", modern=True, prompt_len=512)
    out["llama3_8b_4l_modern"] = _bench_gqa_preset("llama3-8b-4l", modern=True, prompt_len=256)

    # DeepSeek-MLA-Lite (12L)
    torch.manual_seed(650)
    mcfg = DEEPSEEK_MLA_PRESETS["deepseek-mla-lite"]
    mla = DeepSeekMLALM(mcfg, use_modern_llm_ops=False).to(device="cuda", dtype=torch.float16).eval()
    prompt_m = torch.randn(1, 512, mcfg.hidden_size, device="cuda", dtype=torch.float16) * 0.25
    tok_m = torch.randn(1, 1, mcfg.hidden_size, device="cuda", dtype=torch.float16) * 0.25
    cm_ref = mla.make_cache(1, device="cuda", dtype=torch.float16)
    cm_tri = mla.make_cache(1, device="cuda", dtype=torch.float16)
    mla(prompt_m, kv_cache=cm_ref, pos=0, backend="torch")
    mla(prompt_m, kv_cache=cm_tri, pos=0, backend="triton")
    dm_ref_gr = _time_cuda_graph(lambda: mla(tok_m, kv_cache=cm_ref, pos=512, backend="torch"), warmup=4, samples=15, repeats=3)
    dm_tri_gr = _time_cuda_graph(lambda: mla(tok_m, kv_cache=cm_tri, pos=512, backend="triton"), warmup=4, samples=15, repeats=3)
    mla.enable_fp8_w8a16()
    dec_mla_w8 = prepare_mla_lm_decode_cpp(mla, cm_tri)
    dm_w8_gr = _time_cuda_graph(lambda: dec_mla_w8(tok_m, 512), warmup=4, samples=15, repeats=3)
    out["deepseek_mla_lite"] = {
        "layers": mcfg.num_hidden_layers,
        "torch_graph_ms": round(dm_ref_gr, 4),
        "triton_fp16_graph_ms": round(dm_tri_gr, 4),
        "triton_w8a16_graph_ms": round(dm_w8_gr, 4),
        "speedup_fp16_graph_vs_torch": round(dm_ref_gr / dm_tri_gr, 3),
        "speedup_w8a16_graph_vs_torch": round(dm_ref_gr / dm_w8_gr, 3),
    }
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_memcheck(sanitizer: str | None) -> dict:
    if not sanitizer:
        return {"status": "skipped", "reason": "compute-sanitizer not found"}
    cmd = [
        sanitizer,
        "--tool",
        "memcheck",
        "--error-exitcode",
        "1",
        sys.executable,
        "-m",
        "pytest",
        "tests/test_phase8.py",
        "-m",
        "gpu",
        "-q",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    return sanitizer_result(proc.returncode, proc.stdout)


def main() -> int:
    # Ensure tools installed inside the active venv (e.g., ninja for FlashInfer JIT) are on PATH.
    # NOTE: Do NOT call .resolve() on sys.executable, which follows the venv symlink to /usr/bin!
    extra_bins = [str(Path(sys.executable).parent)]
    try:
        import ninja as _ninja  # type: ignore

        if hasattr(_ninja, "BIN_DIR"):
            extra_bins.insert(0, str(_ninja.BIN_DIR))
    except Exception:
        pass
    cur_parts = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    for bdir in reversed(extra_bins):
        if bdir and bdir not in cur_parts:
            cur_parts.insert(0, bdir)
    os.environ["PATH"] = os.pathsep.join(cur_parts)

    parser = argparse.ArgumentParser(description="Phase 8 Frontier SOTA Head-to-Head Verification")
    parser.add_argument("--tag", default="phase8-frontier")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--skip-sanitizer", action="store_true")
    args = parser.parse_args()

    out_dir = new_run(
        output_root(Path(args.output_root) if args.output_root else None),
        args.tag,
    )
    capture_root = out_dir / "ir_capture"
    capture_root.mkdir(parents=True, exist_ok=True)
    cuobjdump = find_cuda_tool("cuobjdump")
    sanitizer = find_cuda_tool("compute-sanitizer")
    ext_libs = _probe_external_libs()

    print(f"[Phase 8 Frontier] Output dir: {out_dir}")
    print(f"[Phase 8 Frontier] External SOTA libs detected: {ext_libs}")

    print("[1/7] Running CUDA smoke gate (triton-lab check --device cuda)...")
    smoke = check(device="cuda")
    if not all(r["passed"] for r in smoke):
        raise SystemExit("Smoke gate failed!")
    print(f"  smoke passed: {len(smoke)}/{len(smoke)}")

    print("[2/7] Arena 0: Real Silicon Roofline Calibration (HBM SOL & cuBLAS/cuBLASLt SOL)...")
    arena0 = run_arena0_silicon_calibration()
    sol_hbm = arena0["measured_hbm_copy_gbps"]
    print(f"  Measured HBM SOL: {sol_hbm} GB/s | cuBLAS FP16 4096: {arena0['cublas_fp16_4096_graph_tflops']} TFLOPS | cuBLASLt FP8: {arena0['cublaslt_fp8_sol']}")

    print("[3/7] Arena 1: FP8 GEMM & DeepSeek-V3 Blockwise FP8 vs cuBLASLt FP8 (torch._scaled_mm)...")
    arena1 = run_arena1_fp8_gemm(capture_root)

    print("[4/7] Arena 2: Serving Attention (Cold-L2 + Graph) vs FlashInfer & SDPA...")
    arena2 = run_arena2_serving_attention(sol_hbm)

    print("[5/7] Arena 3: Vocab-Tiled Flash Linear+CE (V=32K/128K), RMSNorm, SwiGLU vs Liger & torch.compile...")
    arena3 = run_arena3_llm_ops_and_linear_ce(sol_hbm, capture_root)

    print("[6/7] Arena 4 & 5: Cold-L2 Decode GEMV (up to Llama3-8B) & E2E vs torch.compile(reduce-overhead)...")
    arena4 = run_arena4_decode_gemv(sol_hbm, capture_root)
    arena5 = run_arena5_e2e_vs_compile()

    print("[7/7] IR/SASS Audit (0 spills, 0 f64, 0 atomic, 0 DFMA) & compute-sanitizer...")
    ir_audit = inspect_ir_and_sass(capture_root, cuobjdump)
    san = {"status": "skipped"} if args.skip_sanitizer else run_memcheck(sanitizer)

    max_spills = max((int(v["spills"] or 0) for v in ir_audit.values()), default=0)
    total_f64 = sum(int(v["ptx"]["f64_ops"]) for v in ir_audit.values())
    total_atom = sum(int(v["ptx"]["atomic_ops"]) for v in ir_audit.values())
    total_dfma = sum(int(v["sass"]["DFMA_DMUL_DADD"]) for v in ir_audit.values())

    env_meta = environment()
    summary = {
        "phase": "Phase 8 Frontier SOTA Arena",
        "tag": args.tag,
        "environment": env_meta,
        "external_sota_libs": ext_libs,
        "smoke_passed": len(smoke),
        "ir_gate_totals": {
            "kernels_audited": len(ir_audit),
            "max_spills": max_spills,
            "total_f64_ops": total_f64,
            "total_atomic_ops": total_atom,
            "total_dfma_dmul_dadd": total_dfma,
        },
        "arena0_silicon_sol": arena0,
        "arena1_fp8_vs_cublaslt": arena1,
        "arena2_serving_attention": arena2,
        "arena3_llm_ops_and_ce": arena3,
        "arena4_decode_gemv": arena4,
        "arena5_e2e_vs_compile": arena5,
        "ir_and_sass_audit": ir_audit,
        "sanitizer": san,
        "fast_cubin_cache_stats": cpp_launcher.fast_cubin_cache_stats(),
    }
    write_json(out_dir / "phase8-frontier-summary.json", summary)
    print(f"[Phase 8 Frontier] Summary written to: {out_dir / 'phase8-frontier-summary.json'}")
    print(
        f"[Phase 8 Frontier] IR Gate ({len(ir_audit)} kernels): "
        f"max_spills={max_spills}, f64={total_f64}, atomic={total_atom}, dfma={total_dfma}"
    )
    print(f"[Phase 8 Frontier] Sanitizer: {json.dumps(san)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
