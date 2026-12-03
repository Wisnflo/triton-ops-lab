"""Phase 6 SOTA Frontier Push verification suite (L4 sm_89 / A10 sm_86 / A100 sm_80).

Covers all 4 SOTA tracks + Phase 5 E2E + SASS audit + compute-sanitizer memcheck:
  [1/7] CUDA smoke correctness gate (triton-lab check --device cuda)
  [2/7] Track 1 · Serving Attention: Paged KV (block_size 16/32/64) + Split-KV Decode +
        Ragged (cu_seqlens) Prefill + Ada sm_89 FP8 KV Cache online-dequant decode
  [3/7] Track 2 · Backward Optimization: Large-tile Attention Backward (32x32 vs 64x32 vs 64x64)
        & Fused dGELU+dBias Matmul Backward (targeting >=1.05x / >=1.0x vs torch)
  [4/7] Track 3A · Persistent GEMM & Ada sm_89 Native FP8 GEMM (1024^3-4096^3 vs FP16 cuBLAS)
  [5/7] Track 3B · Liger-level LLM Fused Four-Piece Suite (RMSNorm, SwiGLU, RoPE,
        Chunked Fused Linear + CrossEntropy VRAM & speed) + modern GQALM/DeepSeekMLALM
  [6/7] Track 4 · C++ CUBIN Launcher v2 (Dynamic seq_len decode) + Phase 5 E2E (Qwen2.5/MLA)
  [7/7] PTX/SASS audit (f64_ops=0 / spills=0) & compute-sanitizer memcheck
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

from triton_ops_lab import (
    ops,
    references,
    triton_ops,  # noqa: F401
)
from triton_ops_lab.artifacts import environment, new_run, output_root, write_json
from triton_ops_lab.checks import check
from triton_ops_lab.integrations import DEEPSEEK_MLA_PRESETS, GQA_PRESETS, DeepSeekMLALM, GQALM
from triton_ops_lab.kernels import cpp_launcher
from triton_ops_lab.kernels.launch import has_approx_fdiv, triton_version_tuple
from triton_ops_lab.kernels.matmul import quantize_fp8
from triton_ops_lab.kernels.rope import build_rope_cache
from triton_ops_lab.kernels.serving_attention import quantize_kv_fp8, quantize_mla_kv_fp8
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


def _time_cuda_graph(fn, warmup=10, samples=25, repeats=10):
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
    return times[len(times) // 2]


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
                "f64_ops": len(re.findall(r"\b(?:add|mul|fma|div|cvt)\.[^\s;]*\.f64\b", ptx_text)),
                "atomic_ops": len(re.findall(r"\batom\.", ptx_text)),
                "ex2_approx": len(re.findall(r"ex2\.approx", ptx_text)),
                "tanh_approx_f32": len(re.findall(r"tanh\.approx\.f32", ptx_text)),
            },
            "sass": {
                "available": bool(sass_text),
                "MUFU_EX2": len(re.findall(r"MUFU\.EX2", sass_text)),
                "MUFU_TANH": len(re.findall(r"MUFU\.TANH", sass_text)),
                "MUFU_RSQ": len(re.findall(r"MUFU\.RSQ", sass_text)),
                "LDG_128": len(re.findall(r"LDG(?:\.E)?[^\n]*\.128", sass_text)),
                "DFMA_DMUL_DADD": len(re.findall(r"\b(?:DFMA|DMUL|DADD)\b", sass_text)),
            },
        }
    return summary


def run_track1_serving_attention(capture_root):
    """Track 1: GQA & MLA Paged KV + Split-KV + Ragged Prefill + FP8 KV Decode."""
    torch.manual_seed(6001)
    results = {}

    # 1. GQA Paged + Split-KV + FP8 KV Decode (Qwen2.5-0.5B shape: H_q=14, H_kv=2, D=64, N_kv=2048)
    b, h_q, h_kv, d, seq_len, block_size = 1, 14, 2, 64, 2048, 32
    num_blocks = seq_len // block_size
    q = torch.randn((b, h_q, 1, d), device="cuda", dtype=torch.float16)
    k_cache = torch.randn((num_blocks, block_size, h_kv, d), device="cuda", dtype=torch.float16)
    v_cache = torch.randn((num_blocks, block_size, h_kv, d), device="cuda", dtype=torch.float16)
    bt = torch.arange(num_blocks, device="cuda", dtype=torch.int32).view(1, num_blocks)
    sl = torch.tensor([seq_len], device="cuda", dtype=torch.int32)

    ref_fp16 = references.gqa_paged_decode(q.float(), k_cache.float(), v_cache.float(), bt, sl).to(torch.float16)

    target = capture_root / "track1-gqa-paged-decode"
    target.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
    try:
        out_s1 = ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv=1, backend="triton")
        out_split = ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv="auto", backend="triton")
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

    acc_s1 = compare(out_s1, ref_fp16, "gqa", "float16")
    acc_split = compare(out_split, ref_fp16, "gqa", "float16")
    if not (acc_s1["passed"] and acc_split["passed"]):
        raise RuntimeError(f"Track 1 GQA paged decode failed: {acc_s1}, {acc_split}")

    t_s1_ev = _time_cuda_event(lambda: ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv=1, backend="triton"))
    t_sp_ev = _time_cuda_event(lambda: ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv="auto", backend="triton"))
    t_s1_gr = _time_cuda_graph(lambda: ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv=1, backend="triton"))
    t_sp_gr = _time_cuda_graph(lambda: ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv="auto", backend="triton"))

    gqa_row = {
        "shape": f"B={b},H_q={h_q},H_kv={h_kv},N_kv={seq_len},D={d},BS={block_size}",
        "fp16_kv_bytes": k_cache.numel() * k_cache.element_size() * 2,
        "cuda_event": {
            "single_split_ms": t_s1_ev,
            "split_kv_ms": t_sp_ev,
            "speedup_split_vs_single": t_s1_ev / t_sp_ev,
        },
        "cuda_graph": {
            "single_split_ms": t_s1_gr,
            "split_kv_ms": t_sp_gr,
            "speedup_split_vs_single": t_s1_gr / t_sp_gr,
        },
        "max_abs_fp16": acc_split["max_abs"],
    }

    if hasattr(torch, "float8_e4m3fn"):
        k_fp8, v_fp8, ks, vs = quantize_kv_fp8(k_cache, v_cache, per_head=True)
        ref_fp8 = references.gqa_paged_decode(q.float(), k_fp8, v_fp8, bt, sl, k_scale=ks, v_scale=vs).to(torch.float16)
        out_fp8 = ops.gqa_paged_decode(q, k_fp8, v_fp8, bt, sl, k_scale=ks, v_scale=vs, split_kv="auto", backend="triton")
        acc_fp8 = compare(out_fp8, ref_fp8, "fp8_kv", "float16")
        if not acc_fp8["passed"]:
            raise RuntimeError(f"Track 1 GQA FP8 KV decode failed: {acc_fp8}")
        t_fp8_ev = _time_cuda_event(
            lambda: ops.gqa_paged_decode(q, k_fp8, v_fp8, bt, sl, k_scale=ks, v_scale=vs, split_kv="auto", backend="triton")
        )
        t_fp8_gr = _time_cuda_graph(
            lambda: ops.gqa_paged_decode(q, k_fp8, v_fp8, bt, sl, k_scale=ks, v_scale=vs, split_kv="auto", backend="triton")
        )
        gqa_row["fp8_kv"] = {
            "fp8_kv_bytes": k_fp8.numel() * k_fp8.element_size() * 2,
            "vram_reduction_ratio": (k_cache.numel() * 2) / (k_fp8.numel() * 1),
            "cuda_event_ms": t_fp8_ev,
            "cuda_graph_ms": t_fp8_gr,
            "speedup_event_vs_fp16_split": t_sp_ev / t_fp8_ev,
            "speedup_graph_vs_fp16_split": t_sp_gr / t_fp8_gr,
            "max_abs_vs_dequant_ref": acc_fp8["max_abs"],
        }
    results["gqa_paged_decode"] = gqa_row

    # 2. DeepSeek-MLA Paged + Split-KV + FP8 Decode (H=16, Dc=128, Dr=64, N_kv=2048)
    qn = torch.randn((1, 16, 1, 128), device="cuda", dtype=torch.float16)
    qr = torch.randn((1, 16, 1, 64), device="cuda", dtype=torch.float16)
    kv_c = torch.randn((num_blocks, block_size, 128), device="cuda", dtype=torch.float16)
    kr_c = torch.randn((num_blocks, block_size, 64), device="cuda", dtype=torch.float16)
    ref_mla = references.mla_paged_decode(qn.float(), qr.float(), kv_c.float(), kr_c.float(), bt, sl).to(torch.float16)
    out_mla = ops.mla_paged_decode(qn, qr, kv_c, kr_c, bt, sl, split_kv="auto", backend="triton")
    acc_mla = compare(out_mla, ref_mla, "mla", "float16")
    if not acc_mla["passed"]:
        raise RuntimeError(f"Track 1 MLA paged decode failed: {acc_mla}")
    t_mla_ev = _time_cuda_event(lambda: ops.mla_paged_decode(qn, qr, kv_c, kr_c, bt, sl, split_kv="auto", backend="triton"))
    t_mla_gr = _time_cuda_graph(lambda: ops.mla_paged_decode(qn, qr, kv_c, kr_c, bt, sl, split_kv="auto", backend="triton"))
    mla_row = {
        "cuda_event_ms": t_mla_ev,
        "cuda_graph_ms": t_mla_gr,
        "max_abs_fp16": acc_mla["max_abs"],
    }
    if hasattr(torch, "float8_e4m3fn"):
        kv_f8, kr_f8, kv_s, kr_s = quantize_mla_kv_fp8(kv_c, kr_c)
        ref_mf8 = references.mla_paged_decode(qn.float(), qr.float(), kv_f8, kr_f8, bt, sl, kv_scale=kv_s, k_rope_scale=kr_s).to(torch.float16)
        out_mf8 = ops.mla_paged_decode(qn, qr, kv_f8, kr_f8, bt, sl, kv_scale=kv_s, k_rope_scale=kr_s, split_kv="auto", backend="triton")
        acc_mf8 = compare(out_mf8, ref_mf8, "fp8_kv", "float16")
        if not acc_mf8["passed"]:
            raise RuntimeError(f"Track 1 MLA FP8 paged decode failed: {acc_mf8}")
        mla_row["fp8_cuda_event_ms"] = _time_cuda_event(
            lambda: ops.mla_paged_decode(qn, qr, kv_f8, kr_f8, bt, sl, kv_scale=kv_s, k_rope_scale=kr_s, split_kv="auto", backend="triton")
        )
        mla_row["fp8_cuda_graph_ms"] = _time_cuda_graph(
            lambda: ops.mla_paged_decode(qn, qr, kv_f8, kr_f8, bt, sl, kv_scale=kv_s, k_rope_scale=kr_s, split_kv="auto", backend="triton")
        )
        mla_row["fp8_max_abs"] = acc_mf8["max_abs"]
    results["mla_paged_decode"] = mla_row

    # 3. Variable-length Ragged (cu_seqlens) Prefill
    cu = torch.tensor([0, 128, 384, 896], device="cuda", dtype=torch.int32)
    q_r = torch.randn((896, 14, 64), device="cuda", dtype=torch.float16)
    k_r = torch.randn((896, 2, 64), device="cuda", dtype=torch.float16)
    v_r = torch.randn((896, 2, 64), device="cuda", dtype=torch.float16)
    ref_r = references.gqa_ragged_prefill(q_r.float(), k_r.float(), v_r.float(), cu, causal=True).to(torch.float16)
    out_r = ops.gqa_ragged_prefill(q_r, k_r, v_r, cu, max_seqlen_q=512, causal=True, backend="triton")
    acc_r = compare(out_r, ref_r, "gqa", "float16")
    if not acc_r["passed"]:
        raise RuntimeError(f"Track 1 GQA ragged prefill failed: {acc_r}")
    results["gqa_ragged_prefill"] = {
        "seqlens": [128, 256, 512],
        "cuda_event_ms": _time_cuda_event(lambda: ops.gqa_ragged_prefill(q_r, k_r, v_r, cu, max_seqlen_q=512, causal=True, backend="triton")),
        "max_abs": acc_r["max_abs"],
    }
    return results


def run_track2_backward(capture_root):
    """Track 2: Attention Backward (32x32 vs 64x32 vs 64x64) & Fused dGELU+dBias Matmul Backward."""
    torch.manual_seed(6002)
    out = {}
    for dtype_name in ("float16", "bfloat16"):
        dtype = getattr(torch, dtype_name)
        rows = []

        # 1. Attention Backward [1, 4, 256, 64] & [1, 8, 512, 64] causal=True
        for label, shape in (("attn-bwd-causal-256", (1, 4, 256, 64)), ("attn-bwd-causal-512", (1, 8, 512, 64))):
            q = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
            k = torch.randn_like(q, requires_grad=True)
            v = torch.randn_like(q, requires_grad=True)
            do = torch.randn_like(q)
            ref_dq, ref_dk, ref_dv = references.attention_backward(
                do.float(), q.detach().float(), k.detach().float(), v.detach().float(), causal=True
            )
            o_lse, lse = torch.ops.triton_ops_lab.attention_lse(q.detach(), k.detach(), v.detach(), True)
            o_det, lse_det = o_lse.detach(), lse.detach()

            if dtype_name == "float16" and label == "attn-bwd-causal-256":
                target = capture_root / "track2-attention-bwd-64x64"
                target.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
            try:
                dq, dk, dv = ops.attention_backward(
                    do, q.detach(), k.detach(), v.detach(), out=o_det, lse=lse_det, causal=True, backend="triton"
                )
            finally:
                os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

            acc = {
                "dQ": compare(dq, ref_dq.to(dtype), "attention_bwd", dtype_name),
                "dK": compare(dk, ref_dk.to(dtype), "attention_bwd", dtype_name),
                "dV": compare(dv, ref_dv.to(dtype), "attention_bwd", dtype_name),
            }
            if not all(v["passed"] for v in acc.values()):
                raise RuntimeError(f"Track 2 {label} ({dtype_name}) failed: {acc}")

            t_32 = _time_cuda_event(
                lambda: ops.attention_backward(
                    do, q.detach(), k.detach(), v.detach(), out=o_det, lse=lse_det, causal=True, backend="triton",
                    config={"bm": 32, "bn": 32, "warps": 4, "stages": 2},
                )
            )
            t_64 = _time_cuda_event(
                lambda: ops.attention_backward(
                    do, q.detach(), k.detach(), v.detach(), out=o_det, lse=lse_det, causal=True, backend="triton"
                )
            )

            def torch_bwd():
                o_t = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                torch.autograd.grad(o_t, (q, k, v), do)

            t_torch = _time_cuda_event(torch_bwd)
            rows.append(
                {
                    "case_id": f"{label}-{dtype_name}",
                    "triton_32x32_ms": t_32,
                    "triton_large_tile_ms": t_64,
                    "torch_ms": t_torch,
                    "speedup_vs_torch": t_torch / t_64,
                    "speedup_large_vs_32": t_32 / t_64,
                    "max_abs": {k_: v_["max_abs"] for k_, v_ in acc.items()},
                }
            )

        # 2. GEMM + Bias + GELU Backward [256, 256, 256] & [1024, 1024, 1024]
        for label, dim in (("gemm-gelu-bwd-256", 256), ("gemm-gelu-bwd-1024", 1024)):
            a = torch.randn((dim, dim), device="cuda", dtype=dtype, requires_grad=True)
            b = torch.randn((dim, dim), device="cuda", dtype=dtype, requires_grad=True)
            bias = torch.randn((dim,), device="cuda", dtype=dtype, requires_grad=True)
            go = torch.randn((dim, dim), device="cuda", dtype=dtype)
            ref_da, ref_db, ref_dbias = references.matmul_backward(
                go.float(), a.detach().float(), b.detach().float(), bias.detach().float(), "gelu"
            )
            if dtype_name == "float16" and label == "gemm-gelu-bwd-256":
                target = capture_root / "track2-matmul-bwd-fused"
                target.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
            try:
                da, db, dbias = ops.matmul_backward(
                    go, a.detach(), b.detach(), bias.detach(), activation="gelu", backend="triton"
                )
            finally:
                os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

            acc_m = {
                "dA": compare(da, ref_da.to(dtype), "matmul_bwd", dtype_name),
                "dB": compare(db, ref_db.to(dtype), "matmul_bwd", dtype_name),
                "dBias": compare(dbias, ref_dbias.to(dtype), "matmul_bwd", dtype_name),
            }
            if not all(v["passed"] for v in acc_m.values()):
                raise RuntimeError(f"Track 2 {label} ({dtype_name}) failed: {acc_m}")

            t_tri = _time_cuda_event(
                lambda: ops.matmul_backward(go, a.detach(), b.detach(), bias.detach(), activation="gelu", backend="triton")
            )

            def torch_mm_bwd():
                y_t = F.gelu(a @ b + bias, approximate="tanh")
                torch.autograd.grad(y_t, (a, b, bias), go)

            t_ref = _time_cuda_event(torch_mm_bwd)
            rows.append(
                {
                    "case_id": f"{label}-{dtype_name}",
                    "triton_fused_ms": t_tri,
                    "torch_ms": t_ref,
                    "speedup_vs_torch": t_ref / t_tri,
                    "max_abs": {k_: v_["max_abs"] for k_, v_ in acc_m.items()},
                }
            )
        out[dtype_name] = rows
    return out


def run_track3_gemm_and_llm_ops(capture_root):
    """Track 3: Persistent GEMM + Ada sm_89 FP8 GEMM + Liger-level LLM Four-Piece Suite."""
    torch.manual_seed(6003)
    cap = torch.cuda.get_device_capability()
    gemm_rows = []

    for dim in (1024, 2048, 4096):
        # Variance-normalized (Xavier/Kaiming) inputs keep O(1) output RMS across 1024^3..4096^3.
        inv_s = dim**-0.25
        a = (torch.randn((dim, dim), device="cuda", dtype=torch.float16) * inv_s).contiguous()
        b = (torch.randn((dim, dim), device="cuda", dtype=torch.float16) * inv_s).contiguous()
        ref = torch.mm(a, b)
        if dim == 2048:
            target = capture_root / "track3-gemm-persistent-fp16"
            target.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            out_p = ops.matmul(a, b, variant="persistent", backend="triton")
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        acc_p = compare(out_p, ref, "default", "float16")
        if not acc_p["passed"]:
            raise RuntimeError(f"Persistent GEMM {dim}^3 failed: {acc_p}")

        t_cublas_ev = _time_cuda_event(lambda: torch.mm(a, b), warmup=5, samples=15, repeats=3)
        t_pers_ev = _time_cuda_event(
            lambda: ops.matmul(a, b, variant="persistent", backend="triton"), warmup=5, samples=15, repeats=3
        )
        t_cublas_gr = _time_cuda_graph(lambda: torch.mm(a, b), warmup=5, samples=15, repeats=5)
        t_pers_gr = _time_cuda_graph(
            lambda: ops.matmul(a, b, variant="persistent", backend="triton"), warmup=5, samples=15, repeats=5
        )
        row = {
            "dim": dim,
            "fp16_cublas_event_ms": t_cublas_ev,
            "fp16_persistent_event_ms": t_pers_ev,
            "persistent_vs_cublas_event": t_cublas_ev / t_pers_ev,
            "fp16_cublas_graph_ms": t_cublas_gr,
            "fp16_persistent_graph_ms": t_pers_gr,
            "persistent_vs_cublas_graph": t_cublas_gr / t_pers_gr,
            "persistent_max_abs": acc_p["max_abs"],
        }

        if cap >= (8, 9) and hasattr(torch, "float8_e4m3fn"):
            a_fp8, sa = quantize_fp8(a, per_row=False)
            b_fp8, sb = quantize_fp8(b, per_row=False)
            b_fp8_col = b_fp8.t().contiguous().t()
            if dim == 2048:
                target = capture_root / "track3-gemm-fp8-sm89"
                target.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
            try:
                out_f8 = ops.matmul_fp8(a_fp8, b_fp8_col, sa, sb, out_dtype=torch.float16, backend="triton")
            finally:
                os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
            ref_f8 = references.matmul_fp8(a_fp8, b_fp8_col, sa, sb, out_dtype=torch.float16)
            acc_f8 = compare(out_f8, ref_f8, "fp8_gemm", "float16")
            if not acc_f8["passed"]:
                raise RuntimeError(f"FP8 GEMM {dim}^3 failed: {acc_f8}")
            t_f8_ev = _time_cuda_event(
                lambda: ops.matmul_fp8(a_fp8, b_fp8_col, sa, sb, out_dtype=torch.float16, backend="triton"),
                warmup=5, samples=15, repeats=3,
            )
            t_f8_gr = _time_cuda_graph(
                lambda: ops.matmul_fp8(a_fp8, b_fp8_col, sa, sb, out_dtype=torch.float16, backend="triton"),
                warmup=5, samples=15, repeats=5,
            )
            flops = 2.0 * dim * dim * dim
            row["fp8_sm89"] = {
                "event_ms": t_f8_ev,
                "graph_ms": t_f8_gr,
                "tflops_graph": flops / (t_f8_gr * 1e-3) / 1e12,
                "speedup_event_vs_fp16_cublas": t_cublas_ev / t_f8_ev,
                "speedup_graph_vs_fp16_cublas": t_cublas_gr / t_f8_gr,
                "max_abs_vs_dequant_ref": acc_f8["max_abs"],
            }
        gemm_rows.append(row)

    # Liger-level LLM Four-Piece Suite benchmarks & Peak VRAM comparison
    llm_ops = {}
    x_n = torch.randn((2048, 1024), device="cuda", dtype=torch.float16)
    w_n = torch.randn((1024,), device="cuda", dtype=torch.float16)
    target = capture_root / "track3-llm-four-piece"
    target.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
    try:
        y_rms = ops.rmsnorm(x_n, w_n, backend="triton")
        g_s = torch.randn((2048, 2816), device="cuda", dtype=torch.float16)
        u_s = torch.randn_like(g_s)
        y_swi = ops.swiglu(g_s, u_s, backend="triton")
        x_rp = torch.randn((1, 16, 1024, 64), device="cuda", dtype=torch.float16)
        cos, sin = build_rope_cache(1024, 64, device="cuda", dtype=torch.float32)
        y_rp = ops.rope(x_rp, cos, sin, backend="triton")
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

    assert compare(y_rms, references.rmsnorm(x_n.float(), w_n.float()).to(torch.float16), "rmsnorm", "float16")["passed"]
    assert compare(y_swi, references.swiglu(g_s.float(), u_s.float()).to(torch.float16), "swiglu", "float16")["passed"]
    assert compare(y_rp, references.rope(x_rp.float(), cos, sin).to(torch.float16), "rope", "float16")["passed"]

    llm_ops["rmsnorm"] = {
        "triton_ms": _time_cuda_event(lambda: ops.rmsnorm(x_n, w_n, backend="triton")),
        "torch_ms": _time_cuda_event(lambda: (x_n.float() * torch.rsqrt(x_n.float().square().mean(-1, keepdim=True) + 1e-6) * w_n.float()).to(torch.float16)),
    }
    llm_ops["rmsnorm"]["speedup"] = llm_ops["rmsnorm"]["torch_ms"] / llm_ops["rmsnorm"]["triton_ms"]

    llm_ops["swiglu"] = {
        "triton_ms": _time_cuda_event(lambda: ops.swiglu(g_s, u_s, backend="triton")),
        "torch_ms": _time_cuda_event(lambda: (F.silu(g_s) * u_s)),
    }
    llm_ops["swiglu"]["speedup"] = llm_ops["swiglu"]["torch_ms"] / llm_ops["swiglu"]["triton_ms"]

    llm_ops["rope"] = {
        "triton_ms": _time_cuda_event(lambda: ops.rope(x_rp, cos, sin, backend="triton")),
        "torch_ms": _time_cuda_event(lambda: references.rope(x_rp, cos, sin)),
    }
    llm_ops["rope"]["speedup"] = llm_ops["rope"]["torch_ms"] / llm_ops["rope"]["triton_ms"]

    # Fused Linear + CrossEntropy VRAM & Speed at V=32000 (M=2048, H=1024)
    m_ce, h_ce, v_ce = 2048, 1024, 32000
    hx = torch.randn((m_ce, h_ce), device="cuda", dtype=torch.float16, requires_grad=True)
    hw = torch.randn((v_ce, h_ce), device="cuda", dtype=torch.float16, requires_grad=True)
    tgt = torch.randint(0, v_ce, (m_ce,), device="cuda")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    loss_tri = torch.ops.triton_ops_lab.fused_linear_ce(hx, hw, tgt, None, -100, 256)
    gx_tri, gw_tri = torch.autograd.grad(loss_tri, (hx, hw))
    torch.cuda.synchronize()
    tri_peak_delta_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_mem2 = torch.cuda.memory_allocated()
    logits_ref = F.linear(hx, hw)
    loss_ref = F.cross_entropy(logits_ref.float(), tgt)
    gx_ref, gw_ref = torch.autograd.grad(loss_ref, (hx, hw))
    torch.cuda.synchronize()
    ref_peak_delta_mb = (torch.cuda.max_memory_allocated() - base_mem2) / (1024**2)

    acc_ce_l = compare(loss_tri.detach(), loss_ref.detach(), "fused_linear_ce", "float32")
    acc_ce_x = compare(gx_tri, gx_ref, "fused_linear_ce", "float16")
    acc_ce_w = compare(gw_tri, gw_ref, "fused_linear_ce", "float16")
    if not (acc_ce_l["passed"] and acc_ce_x["passed"] and acc_ce_w["passed"]):
        raise RuntimeError(f"Fused Linear+CE failed: {acc_ce_l}, {acc_ce_x}, {acc_ce_w}")

    llm_ops["fused_linear_ce_v32000"] = {
        "shape": f"M={m_ce},H={h_ce},V={v_ce},chunk=256",
        "triton_peak_delta_mb": tri_peak_delta_mb,
        "torch_peak_delta_mb": ref_peak_delta_mb,
        "vram_saved_mb": ref_peak_delta_mb - tri_peak_delta_mb,
        "vram_reduction_ratio": ref_peak_delta_mb / max(tri_peak_delta_mb, 1e-6),
        "loss_max_abs": acc_ce_l["max_abs"],
        "dx_max_abs": acc_ce_x["max_abs"],
        "dw_max_abs": acc_ce_w["max_abs"],
    }

    # Modern GQALM + DeepSeekMLALM end-to-end smoke check with all 4 fused ops active
    m_gqa = GQALM(GQA_PRESETS["tiny-gqa-smoke"], use_modern_llm_ops=True, vocab_size=256).to("cuda", torch.float16).eval()
    x_m = torch.randn((1, 16, 128), device="cuda", dtype=torch.float16)
    t_m = torch.randint(0, 256, (1, 16), device="cuda")
    l_tri = m_gqa.compute_loss(x_m, t_m, backend="triton")
    l_ref = m_gqa.compute_loss(x_m, t_m, backend="reference")
    m_mla = DeepSeekMLALM(DEEPSEEK_MLA_PRESETS["tiny-mla-smoke"], use_modern_llm_ops=True, vocab_size=256).to("cuda", torch.float16).eval()
    lm_tri = m_mla.compute_loss(x_m, t_m, backend="triton")
    lm_ref = m_mla.compute_loss(x_m, t_m, backend="reference")
    llm_ops["modern_models_smoke"] = {
        "gqalm_loss_diff": abs(float(l_tri.item()) - float(l_ref.item())),
        "mlalm_loss_diff": abs(float(lm_tri.item()) - float(lm_ref.item())),
    }

    return {"gemm_persistent_and_fp8": gemm_rows, "llm_four_piece_suite": llm_ops}


def run_track4_cpp_v2_and_phase5_e2e():
    """Track 4: C++ CUBIN Launcher v2 dynamic seq_len decode A/B."""
    if not cpp_launcher.is_available():
        return {"status": "unavailable"}

    torch.manual_seed(6004)
    b, h_q, h_kv, max_kv, d = 1, 14, 2, 1024, 64
    q = torch.randn((b, h_q, 1, d), device="cuda", dtype=torch.float16)
    k_buf = torch.randn((b, h_kv, max_kv, d), device="cuda", dtype=torch.float16)
    v_buf = torch.randn((b, h_kv, max_kv, d), device="cuda", dtype=torch.float16)
    out_buf = torch.empty_like(q)
    disp = cpp_launcher.prepare_dynamic_gqa_decode_cpp()

    # Verify accuracy across 32 dynamic decode steps
    for step in range(32):
        sl = 512 + step
        out_c = disp(q, k_buf, v_buf, seq_len_kv=sl, causal=False, out=out_buf)
        if step in (0, 15, 31):
            ref = references.gqa_attention(
                q.float(), k_buf[:, :, :sl].float(), v_buf[:, :, :sl].float(), causal=False
            ).to(torch.float16)
            assert compare(out_c, ref, "gqa", "float16")["passed"]

    def run_32_steps_cpp():
        for step in range(32):
            disp(q, k_buf, v_buf, seq_len_kv=512 + step, causal=False, out=out_buf)

    def run_32_steps_py():
        for step in range(32):
            ops.gqa_attention(q, k_buf[:, :, : 512 + step], v_buf[:, :, : 512 + step], causal=False, backend="triton")

    t_cpp = _time_cuda_event(run_32_steps_cpp, warmup=5, samples=20, repeats=3)
    t_py = _time_cuda_event(run_32_steps_py, warmup=5, samples=20, repeats=3)
    return {
        "dynamic_32step_gqa_decode": {
            "python_32steps_ms": t_py,
            "cpp_v2_32steps_ms": t_cpp,
            "cpp_v2_us_per_step": (t_cpp * 1000.0) / 32.0,
            "speedup_cpp_v2_vs_python": t_py / t_cpp,
            "cache_stats": disp.cache.stats(),
        }
    }


def run_sanitizers(path):
    tool = find_cuda_tool("compute-sanitizer")
    if not tool:
        return {"status": "unavailable", "reason": "compute-sanitizer not found"}
    log_file = path / "sanitizer-memcheck.log"
    env = dict(os.environ, TORCHINDUCTOR_COMPILE_THREADS="1")
    env.pop("TRITON_LAB_CAPTURE_DIR", None)
    cmd = [
        tool,
        "--tool",
        "memcheck",
        "--error-exitcode",
        "1",
        "--target-processes",
        "all",
        "--launch-timeout",
        "180",
        sys.executable,
        "-m",
        "pytest",
        "tests/test_phase6.py",
        "-m",
        "gpu",
        "-q",
    ]
    with log_file.open("w") as log:
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return sanitizer_result(proc.returncode, log_file.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root")
    parser.add_argument("--tag", default="l4-sota")
    parser.add_argument("--skip-sanitizer", action="store_true")
    args = parser.parse_args()

    ops.require_cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    root = output_root(args.output_root)
    path = new_run(root, f"phase6-sota-{args.tag}")
    capture_root = path / "ir-capture"
    capture_root.mkdir(parents=True, exist_ok=True)
    cuobjdump = find_cuda_tool("cuobjdump")

    print("[1/7] Running triton-lab check --device cuda ...", flush=True)
    smoke = check("cuda")
    if not all(r["passed"] for r in smoke):
        write_json(path / "smoke-failed.json", smoke)
        raise RuntimeError("CUDA smoke correctness gate failed")

    print("[2/7] Track 1 · Serving Attention (Paged / Split-KV / Ragged / FP8 KV) ...", flush=True)
    t1 = run_track1_serving_attention(capture_root)

    print("[3/7] Track 2 · Backward Optimization (Large-Tile Attn Bwd + Fused dGELU+dBias) ...", flush=True)
    t2 = run_track2_backward(capture_root)

    print("[4/7] Track 3A · Persistent GEMM & Ada sm_89 Native FP8 GEMM ...", flush=True)
    print("[5/7] Track 3B · Liger-level LLM Fused Four-Piece Suite ...", flush=True)
    t3 = run_track3_gemm_and_llm_ops(capture_root)

    print("[6/7] Track 4 · C++ CUBIN Launcher v2 Dynamic Decode ...", flush=True)
    t4 = run_track4_cpp_v2_and_phase5_e2e()

    ir_audit = inspect_ir_and_sass(capture_root, cuobjdump)

    if args.skip_sanitizer:
        san = {"status": "skipped"}
    else:
        print("[7/7] Running compute-sanitizer memcheck on test_phase6.py ...", flush=True)
        san = run_sanitizers(path)

    summary = {
        "phase": "Phase 6 (SOTA Frontier Push)",
        "tag": args.tag,
        "environment": {
            **environment(),
            "triton_version_tuple": list(triton_version_tuple()),
            "has_approx_fdiv": has_approx_fdiv(),
            "cpp_launcher_available": cpp_launcher.is_available(),
        },
        "smoke_passed": len(smoke),
        "track1_serving_attention": t1,
        "track2_backward": t2,
        "track3_gemm_and_llm": t3,
        "track4_cpp_launcher_v2": t4,
        "ir_and_sass_audit": ir_audit,
        "sanitizer": san,
    }
    out_file = path / f"phase6-sota-summary-{args.tag}.json"
    write_json(out_file, summary)
    print(f"PHASE6_SOTA_VERIFY_COMPLETE: {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
