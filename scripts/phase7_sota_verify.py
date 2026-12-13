"""Phase 7 Universal SOTA Verification Suite (L4 sm_89 / A10 sm_86 / A100 sm_80).

Comprehensive real-GPU correctness, performance (Event vs CUDA Graph strictly separated),
bandwidth/TFLOPS roofline, PTX/SASS resource audit, and compute-sanitizer verification:
  [1/8] CUDA smoke correctness gate (triton-lab check --device cuda)
  [2/8] Track 1 · Universal Serving Attention (Head-Grouped Tensor Core Paged/FP8/Contiguous
        GQA & MLA Split-KV Decode, Ragged Prefill, Sliding Window, reshape_and_cache_paged)
  [3/8] Track 2 · Decode GEMV & Small-M Skinny GEMM (FP16, W8A16 FP8, Col-Major, Fused SwiGLU)
  [4/8] Track 3 · Persistent FP16 GEMM & Ada sm_89 0-Spill FP8 GEMM (+ tile sweep diagnostic)
  [5/8] Track 4 · Liger-Level LLM Fused Suite v2 (RMSNorm, Residual+RMSNorm, SwiGLU/Packed,
        2D-Tiled RoPE, Fused RoPE+Cache, Zero-Temp Chunked Linear+CE)
  [6/8] Track 5 · Zero-Spill Backward Autograd (Attention Bwd warps=8, Split-M dGELU+dBias Bwd)
  [7/8] Track 6 · Full-Model E2E LLM Inference (Qwen2.5-0.5B 24L Standard/Modern +
        prepare_gqa_lm_decode_cpp FP16 & W8A16 FP8 + DeepSeek-MLA-Lite 12L)
  [8/8] Full PTX/SASS Audit (f64_ops=0, atomic_ops=0, spills=0, LDG_128) & compute-sanitizer
"""

from __future__ import annotations

import argparse
from dataclasses import replace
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
from triton_ops_lab.integrations import (
    DEEPSEEK_MLA_PRESETS,
    GQA_PRESETS,
    DeepSeekMLALM,
    GQALM,
    prepare_gqa_lm_decode_cpp,
    prepare_mla_lm_decode_cpp,
)
from triton_ops_lab.kernels import cpp_launcher
from triton_ops_lab.kernels.launch import has_approx_fdiv, triton_version_tuple
from triton_ops_lab.kernels.matmul import quantize_fp8
from triton_ops_lab.kernels.rope import build_rope_cache
from triton_ops_lab.kernels.serving_attention import quantize_kv_fp8, quantize_mla_kv_fp8
from triton_ops_lab.resource_audit import sanitizer_result
from triton_ops_lab.validation import compare


def find_cuda_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for pattern in (f"cuda*/bin/{name}", f"cuda*/compute-sanitizer/{name}"):
        for candidate in sorted(Path("/usr/local").glob(pattern), reverse=True):
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
    return None


def _time_cuda_event(fn, warmup: int = 10, samples: int = 25, repeats: int = 5) -> float:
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
                "ex2_approx": len(re.findall(r"ex2\.approx", ptx_text)),
                "tanh_approx_f32": len(re.findall(r"tanh\.approx\.f32", ptx_text)),
            },
            "sass": {
                "available": bool(sass_text),
                "MUFU_EX2": len(re.findall(r"MUFU\.EX2", sass_text)),
                "MUFU_TANH": len(re.findall(r"MUFU\.TANH", sass_text)),
                "MUFU_RSQ": len(re.findall(r"MUFU\.RSQ", sass_text)),
                "LDG_128": len(re.findall(r"LDG(?:\.E)?[^\n]*\.128", sass_text)),
                "HMMA": len(re.findall(r"\bHMMA\.", sass_text)),
                "DFMA_DMUL_DADD": len(re.findall(r"\b(?:DFMA|DMUL|DADD)\b", sass_text)),
            },
        }
    return summary


def run_track1_serving_attention(capture_root: Path) -> dict:
    """Track 1: Head-Grouped Tensor Core Paged/FP8/Contiguous GQA & MLA + Window + Cache Write."""
    torch.manual_seed(7001)
    results: dict = {}

    # 1. GQA Paged Split-KV Decode across N_kv=2048 & 8192, B=1 & B=8 (FP16 & FP8 KV)
    gqa_paged_rows = []
    for b, seq_len in ((1, 2048), (1, 8192), (8, 2048)):
        h_q, h_kv, d, bs = 14, 2, 64, 32
        num_blocks_per_seq = seq_len // bs
        total_blocks = b * num_blocks_per_seq
        q = torch.randn((b, h_q, 1, d), device="cuda", dtype=torch.float16)
        k_cache = torch.randn((total_blocks, bs, h_kv, d), device="cuda", dtype=torch.float16)
        v_cache = torch.randn((total_blocks, bs, h_kv, d), device="cuda", dtype=torch.float16)
        bt = torch.arange(total_blocks, device="cuda", dtype=torch.int32).view(b, num_blocks_per_seq)
        sl = torch.full((b,), seq_len, device="cuda", dtype=torch.int32)

        ref = references.gqa_paged_decode(q.float(), k_cache.float(), v_cache.float(), bt, sl).to(
            torch.float16
        )
        if b == 1 and seq_len == 2048:
            target = capture_root / "track1-gqa-paged-grouped"
            target.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            out_sp = ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv="auto", backend="triton")
            out_s1 = ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv=1, backend="triton")
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

        acc_sp = compare(out_sp, ref, "gqa", "float16")
        acc_s1 = compare(out_s1, ref, "gqa", "float16")
        if not (acc_sp["passed"] and acc_s1["passed"]):
            raise RuntimeError(f"Track 1 GQA paged decode B={b} N={seq_len} failed: {acc_sp}, {acc_s1}")

        # Contiguous SDPA baseline on same KV volume
        k_contig = k_cache.view(b, seq_len, h_kv, d).transpose(1, 2).contiguous()
        v_contig = v_cache.view(b, seq_len, h_kv, d).transpose(1, 2).contiguous()

        t_s1_ev = _time_cuda_event(lambda: ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv=1, backend="triton"))
        t_sp_ev = _time_cuda_event(lambda: ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv="auto", backend="triton"))
        t_sdpa_ev = _time_cuda_event(lambda: F.scaled_dot_product_attention(q, k_contig, v_contig, is_causal=False, enable_gqa=True))
        t_s1_gr = _time_cuda_graph(lambda: ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv=1, backend="triton"))
        t_sp_gr = _time_cuda_graph(lambda: ops.gqa_paged_decode(q, k_cache, v_cache, bt, sl, split_kv="auto", backend="triton"))
        t_sdpa_gr = _time_cuda_graph(lambda: F.scaled_dot_product_attention(q, k_contig, v_contig, is_causal=False, enable_gqa=True))

        kv_bytes_fp16 = k_cache.numel() * 2 * 2
        row = {
            "shape": f"B={b},H_q={h_q},H_kv={h_kv},N_kv={seq_len},D={d},BS={bs}",
            "kv_bytes_fp16": kv_bytes_fp16,
            "cuda_event": {
                "single_split_ms": round(t_s1_ev, 5),
                "split_kv_ms": round(t_sp_ev, 5),
                "sdpa_contig_ms": round(t_sdpa_ev, 5),
                "speedup_vs_single": round(t_s1_ev / t_sp_ev, 3),
                "speedup_vs_sdpa": round(t_sdpa_ev / t_sp_ev, 3),
                "eff_bw_gbps": _gbps(kv_bytes_fp16, t_sp_ev),
            },
            "cuda_graph": {
                "single_split_ms": round(t_s1_gr, 5),
                "split_kv_ms": round(t_sp_gr, 5),
                "sdpa_contig_ms": round(t_sdpa_gr, 5),
                "speedup_vs_single": round(t_s1_gr / t_sp_gr, 3),
                "speedup_vs_sdpa": round(t_sdpa_gr / t_sp_gr, 3),
                "eff_bw_gbps": _gbps(kv_bytes_fp16, t_sp_gr),
            },
            "max_abs_fp16": acc_sp["max_abs"],
        }

        if hasattr(torch, "float8_e4m3fn"):
            k_fp8, v_fp8, ks, vs = quantize_kv_fp8(k_cache, v_cache, per_head=True)
            ref_fp8 = references.gqa_paged_decode(
                q.float(), k_fp8, v_fp8, bt, sl, k_scale=ks, v_scale=vs
            ).to(torch.float16)
            if b == 1 and seq_len == 2048:
                target = capture_root / "track1-gqa-paged-fp8"
                target.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
            try:
                out_fp8 = ops.gqa_paged_decode(
                    q, k_fp8, v_fp8, bt, sl, k_scale=ks, v_scale=vs, split_kv="auto", backend="triton"
                )
            finally:
                os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
            acc_fp8 = compare(out_fp8, ref_fp8, "fp8_kv", "float16")
            if not acc_fp8["passed"]:
                raise RuntimeError(f"Track 1 GQA FP8 KV decode B={b} N={seq_len} failed: {acc_fp8}")
            t_f8_ev = _time_cuda_event(
                lambda: ops.gqa_paged_decode(
                    q, k_fp8, v_fp8, bt, sl, k_scale=ks, v_scale=vs, split_kv="auto", backend="triton"
                )
            )
            t_f8_gr = _time_cuda_graph(
                lambda: ops.gqa_paged_decode(
                    q, k_fp8, v_fp8, bt, sl, k_scale=ks, v_scale=vs, split_kv="auto", backend="triton"
                )
            )
            kv_bytes_fp8 = k_fp8.numel() * 2
            row["fp8_kv"] = {
                "cuda_event_ms": round(t_f8_ev, 5),
                "cuda_graph_ms": round(t_f8_gr, 5),
                "speedup_event_vs_fp16": round(t_sp_ev / t_f8_ev, 3),
                "speedup_graph_vs_fp16": round(t_sp_gr / t_f8_gr, 3),
                "speedup_graph_vs_sdpa_fp16": round(t_sdpa_gr / t_f8_gr, 3),
                "eff_bw_gbps_graph": _gbps(kv_bytes_fp8, t_f8_gr),
                "max_abs": acc_fp8["max_abs"],
            }

        # Sliding Window Decode W=256 check at B=1, N_kv=2048
        if b == 1 and seq_len == 2048:
            ref_w = references.gqa_paged_decode(
                q.float(), k_cache.float(), v_cache.float(), bt, sl, window_size=256
            ).to(torch.float16)
            out_w = ops.gqa_paged_decode(
                q, k_cache, v_cache, bt, sl, split_kv="auto", window_size=256, backend="triton"
            )
            acc_w = compare(out_w, ref_w, "gqa", "float16")
            if not acc_w["passed"]:
                raise RuntimeError(f"Track 1 GQA paged sliding window failed: {acc_w}")
            t_w_ev = _time_cuda_event(
                lambda: ops.gqa_paged_decode(
                    q, k_cache, v_cache, bt, sl, split_kv="auto", window_size=256, backend="triton"
                )
            )
            t_w_gr = _time_cuda_graph(
                lambda: ops.gqa_paged_decode(
                    q, k_cache, v_cache, bt, sl, split_kv="auto", window_size=256, backend="triton"
                )
            )
            row["sliding_window_256"] = {
                "cuda_event_ms": round(t_w_ev, 5),
                "cuda_graph_ms": round(t_w_gr, 5),
                "speedup_graph_vs_full": round(t_sp_gr / t_w_gr, 3),
                "max_abs": acc_w["max_abs"],
            }
        gqa_paged_rows.append(row)
    results["gqa_paged_decode"] = gqa_paged_rows

    # 2. DeepSeek-MLA Paged Split-KV Decode (H=16, Dc=128, Dr=64, N_kv=2048 & 8192)
    mla_paged_rows = []
    for seq_len in (2048, 8192):
        bs = 32
        num_blocks = seq_len // bs
        qn = torch.randn((1, 16, 1, 128), device="cuda", dtype=torch.float16)
        qr = torch.randn((1, 16, 1, 64), device="cuda", dtype=torch.float16)
        kv_c = torch.randn((num_blocks, bs, 128), device="cuda", dtype=torch.float16)
        kr_c = torch.randn((num_blocks, bs, 64), device="cuda", dtype=torch.float16)
        bt = torch.arange(num_blocks, device="cuda", dtype=torch.int32).view(1, num_blocks)
        sl = torch.tensor([seq_len], device="cuda", dtype=torch.int32)
        ref_m = references.mla_paged_decode(qn.float(), qr.float(), kv_c.float(), kr_c.float(), bt, sl).to(
            torch.float16
        )
        if seq_len == 2048:
            target = capture_root / "track1-mla-paged-grouped"
            target.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            out_m = ops.mla_paged_decode(qn, qr, kv_c, kr_c, bt, sl, split_kv="auto", backend="triton")
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        acc_m = compare(out_m, ref_m, "mla", "float16")
        if not acc_m["passed"]:
            raise RuntimeError(f"Track 1 MLA paged decode N={seq_len} failed: {acc_m}")
        t_m_ev = _time_cuda_event(lambda: ops.mla_paged_decode(qn, qr, kv_c, kr_c, bt, sl, split_kv="auto", backend="triton"))
        t_m_gr = _time_cuda_graph(lambda: ops.mla_paged_decode(qn, qr, kv_c, kr_c, bt, sl, split_kv="auto", backend="triton"))
        mla_bytes = (kv_c.numel() + kr_c.numel()) * 2
        mrow = {
            "shape": f"B=1,H=16,Dc=128,Dr=64,N_kv={seq_len},BS={bs}",
            "cuda_event_ms": round(t_m_ev, 5),
            "cuda_graph_ms": round(t_m_gr, 5),
            "eff_bw_gbps_graph": _gbps(mla_bytes, t_m_gr),
            "max_abs_fp16": acc_m["max_abs"],
        }
        if hasattr(torch, "float8_e4m3fn"):
            kv_f8, kr_f8, kvs, krs = quantize_mla_kv_fp8(kv_c, kr_c)
            ref_mf8 = references.mla_paged_decode(
                qn.float(), qr.float(), kv_f8, kr_f8, bt, sl, kv_scale=kvs, k_rope_scale=krs
            ).to(torch.float16)
            out_mf8 = ops.mla_paged_decode(
                qn, qr, kv_f8, kr_f8, bt, sl, kv_scale=kvs, k_rope_scale=krs, split_kv="auto", backend="triton"
            )
            acc_mf8 = compare(out_mf8, ref_mf8, "fp8_kv", "float16")
            if not acc_mf8["passed"]:
                raise RuntimeError(f"Track 1 MLA FP8 paged decode N={seq_len} failed: {acc_mf8}")
            t_mf8_ev = _time_cuda_event(
                lambda: ops.mla_paged_decode(
                    qn, qr, kv_f8, kr_f8, bt, sl, kv_scale=kvs, k_rope_scale=krs, split_kv="auto", backend="triton"
                )
            )
            t_mf8_gr = _time_cuda_graph(
                lambda: ops.mla_paged_decode(
                    qn, qr, kv_f8, kr_f8, bt, sl, kv_scale=kvs, k_rope_scale=krs, split_kv="auto", backend="triton"
                )
            )
            mrow["fp8_kv"] = {
                "cuda_event_ms": round(t_mf8_ev, 5),
                "cuda_graph_ms": round(t_mf8_gr, 5),
                "speedup_graph_vs_fp16": round(t_m_gr / t_mf8_gr, 3),
                "max_abs": acc_mf8["max_abs"],
            }
        mla_paged_rows.append(mrow)
    results["mla_paged_decode"] = mla_paged_rows

    # 3. Contiguous GQA Prefill (N=512, 2048) & Decode (N_q=1, N_kv=2048) vs PyTorch SDPA
    gqa_contig_rows = []
    for label, n_q, n_kv, causal in (
        ("gqa-prefill-512", 512, 512, True),
        ("gqa-prefill-2048", 2048, 2048, True),
        ("gqa-decode-2048", 1, 2048, False),
    ):
        q = torch.randn((1, 14, n_q, 64), device="cuda", dtype=torch.float16)
        k = torch.randn((1, 2, n_kv, 64), device="cuda", dtype=torch.float16)
        v = torch.randn((1, 2, n_kv, 64), device="cuda", dtype=torch.float16)
        ref = references.gqa_attention(q.float(), k.float(), v.float(), causal=causal).to(torch.float16)
        if label == "gqa-decode-2048":
            target = capture_root / "track1-gqa-decode-grouped"
            target.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            out = ops.gqa_attention(q, k, v, causal=causal, backend="triton")
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        acc = compare(out, ref, "gqa", "float16")
        if not acc["passed"]:
            raise RuntimeError(f"Track 1 contiguous {label} failed: {acc}")
        t_tri_ev = _time_cuda_event(lambda: ops.gqa_attention(q, k, v, causal=causal, backend="triton"))
        t_sdpa_ev = _time_cuda_event(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True))
        t_tri_gr = _time_cuda_graph(lambda: ops.gqa_attention(q, k, v, causal=causal, backend="triton"))
        t_sdpa_gr = _time_cuda_graph(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True))
        gqa_contig_rows.append(
            {
                "case_id": label,
                "triton_event_ms": round(t_tri_ev, 5),
                "sdpa_event_ms": round(t_sdpa_ev, 5),
                "speedup_event": round(t_sdpa_ev / t_tri_ev, 3),
                "triton_graph_ms": round(t_tri_gr, 5),
                "sdpa_graph_ms": round(t_sdpa_gr, 5),
                "speedup_graph": round(t_sdpa_gr / t_tri_gr, 3),
                "max_abs": acc["max_abs"],
            }
        )
    results["gqa_contiguous"] = gqa_contig_rows

    # 4. Ragged Prefill (Causal & Sliding Window W=256)
    cu = torch.tensor([0, 128, 384, 896], device="cuda", dtype=torch.int32)
    q_r = torch.randn((896, 14, 64), device="cuda", dtype=torch.float16)
    k_r = torch.randn((896, 2, 64), device="cuda", dtype=torch.float16)
    v_r = torch.randn((896, 2, 64), device="cuda", dtype=torch.float16)
    ref_r = references.gqa_ragged_prefill(q_r.float(), k_r.float(), v_r.float(), cu, causal=True).to(torch.float16)
    out_r = ops.gqa_ragged_prefill(q_r, k_r, v_r, cu, max_seqlen_q=512, causal=True, backend="triton")
    assert compare(out_r, ref_r, "gqa", "float16")["passed"]
    ref_rw = references.gqa_ragged_prefill(
        q_r.float(), k_r.float(), v_r.float(), cu, causal=True, window_size=256
    ).to(torch.float16)
    out_rw = ops.gqa_ragged_prefill(
        q_r, k_r, v_r, cu, max_seqlen_q=512, causal=True, window_size=256, backend="triton"
    )
    assert compare(out_rw, ref_rw, "gqa", "float16")["passed"]
    t_r_ev = _time_cuda_event(lambda: ops.gqa_ragged_prefill(q_r, k_r, v_r, cu, max_seqlen_q=512, causal=True, backend="triton"))
    t_rw_ev = _time_cuda_event(lambda: ops.gqa_ragged_prefill(q_r, k_r, v_r, cu, max_seqlen_q=512, causal=True, window_size=256, backend="triton"))
    results["gqa_ragged_prefill"] = {
        "seqlens": [128, 256, 512],
        "causal_event_ms": round(t_r_ev, 5),
        "window256_event_ms": round(t_rw_ev, 5),
        "speedup_window_vs_causal": round(t_r_ev / t_rw_ev, 3),
    }

    # 5. Fused reshape_and_cache_paged (FP16 & FP8 quantization)
    n_tok, h_kv, d, bs, n_blk = 512, 8, 128, 32, 32
    k_in = torch.randn((n_tok, h_kv, d), device="cuda", dtype=torch.float16)
    v_in = torch.randn((n_tok, h_kv, d), device="cuda", dtype=torch.float16)
    slot_map = torch.randperm(n_blk * bs, device="cuda", dtype=torch.int32)[:n_tok]
    kc_tri = torch.zeros((n_blk, bs, h_kv, d), device="cuda", dtype=torch.float16)
    vc_tri = torch.zeros_like(kc_tri)
    kc_ref = torch.zeros_like(kc_tri)
    vc_ref = torch.zeros_like(kc_tri)
    target = capture_root / "track1-reshape-cache-paged"
    target.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
    try:
        ops.reshape_and_cache_paged(k_in, v_in, kc_tri, vc_tri, slot_map, backend="triton")
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    references.reshape_and_cache_paged(k_in, v_in, kc_ref, vc_ref, slot_map)
    assert torch.equal(kc_tri, kc_ref) and torch.equal(vc_tri, vc_ref)
    t_rc_tri = _time_cuda_event(lambda: ops.reshape_and_cache_paged(k_in, v_in, kc_tri, vc_tri, slot_map, backend="triton"))
    t_rc_ref = _time_cuda_event(lambda: references.reshape_and_cache_paged(k_in, v_in, kc_ref, vc_ref, slot_map))
    results["reshape_and_cache_paged"] = {
        "shape": f"T={n_tok},H_kv={h_kv},D={d},BS={bs}",
        "triton_event_ms": round(t_rc_tri, 5),
        "torch_event_ms": round(t_rc_ref, 5),
        "speedup": round(t_rc_ref / t_rc_tri, 3),
        "exact_match": True,
    }
    return results


def run_track2_decode_gemv(capture_root: Path) -> dict:
    """Track 2: Bandwidth-Optimal Decode GEMV & Small-M Skinny GEMM (FP16 / W8A16 FP8 / SwiGLU)."""
    torch.manual_seed(7002)
    gemv_rows = []
    shapes = (
        ("qwen05b-qkv-m1", 1, 896, 1152),
        ("qwen05b-up-m1", 1, 896, 4864),
        ("qwen05b-down-m1", 1, 4864, 896),
        ("llama1b-up-m1", 1, 2048, 8192),
        ("llama8b-proj-m1", 1, 4096, 4096),
        ("llama8b-up-m1", 1, 4096, 14336),
        ("qwen05b-up-m4", 4, 896, 4864),
        ("llama1b-up-m8", 8, 2048, 8192),
        ("llama8b-proj-m16", 16, 4096, 4096),
    )

    for label, m, k, n in shapes:
        scale = k**-0.5
        a = (torch.randn((m, k), device="cuda", dtype=torch.float16) * scale).contiguous()
        b = (torch.randn((k, n), device="cuda", dtype=torch.float16) * scale).contiguous()
        ref = torch.mm(a, b)

        if label in ("qwen05b-up-m1", "llama1b-up-m8"):
            target = capture_root / f"track2-{label}"
            target.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            out_fp16 = ops.gemv(a, b, backend="triton")
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        acc = compare(out_fp16, ref, "default", "float16")
        if not acc["passed"]:
            raise RuntimeError(f"Track 2 GEMV {label} FP16 failed: {acc}")

        t_tri_ev = _time_cuda_event(lambda: ops.gemv(a, b, backend="triton"))
        t_cub_ev = _time_cuda_event(lambda: torch.mm(a, b))
        t_tri_gr = _time_cuda_graph(lambda: ops.gemv(a, b, backend="triton"))
        t_cub_gr = _time_cuda_graph(lambda: torch.mm(a, b))
        bytes_fp16 = (m * k + k * n + m * n) * 2

        row = {
            "case_id": label,
            "shape": f"M={m},K={k},N={n}",
            "fp16": {
                "triton_event_ms": round(t_tri_ev, 5),
                "cublas_event_ms": round(t_cub_ev, 5),
                "speedup_event": round(t_cub_ev / t_tri_ev, 3),
                "triton_graph_ms": round(t_tri_gr, 5),
                "cublas_graph_ms": round(t_cub_gr, 5),
                "speedup_graph": round(t_cub_gr / t_tri_gr, 3),
                "triton_bw_gbps_graph": _gbps(bytes_fp16, t_tri_gr),
                "cublas_bw_gbps_graph": _gbps(bytes_fp16, t_cub_gr),
                "max_abs": acc["max_abs"],
            },
        }

        if hasattr(torch, "float8_e4m3fn"):
            bf = b.float()
            amax = bf.abs().amax(dim=0).clamp_min(1e-6)
            sb = (amax / 448.0).to(torch.float32).contiguous()
            b_fp8 = (bf / sb[None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            ref_w8 = references.gemv(a, b_fp8, scale_b=sb)
            if label == "llama8b-up-m1":
                target = capture_root / "track2-gemv-m1-w8a16"
                target.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
            try:
                out_w8 = ops.gemv(a, b_fp8, scale_b=sb, backend="triton")
            finally:
                os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
            acc_w8 = compare(out_w8, ref_w8, "default", "float16")
            if not acc_w8["passed"]:
                raise RuntimeError(f"Track 2 W8A16 GEMV {label} failed: {acc_w8}")
            t_w8_ev = _time_cuda_event(lambda: ops.gemv(a, b_fp8, scale_b=sb, backend="triton"))
            t_w8_gr = _time_cuda_graph(lambda: ops.gemv(a, b_fp8, scale_b=sb, backend="triton"))
            bytes_w8 = m * k * 2 + k * n * 1 + m * n * 2
            row["w8a16_fp8"] = {
                "triton_event_ms": round(t_w8_ev, 5),
                "triton_graph_ms": round(t_w8_gr, 5),
                "speedup_event_vs_fp16_cublas": round(t_cub_ev / t_w8_ev, 3),
                "speedup_graph_vs_fp16_cublas": round(t_cub_gr / t_w8_gr, 3),
                "eff_bw_gbps_graph": _gbps(bytes_w8, t_w8_gr),
                "max_abs_vs_exact_dequant": acc_w8["max_abs"],
            }
        gemv_rows.append(row)

    # Col-major nn.Linear layout (W [N, K] contiguous -> B = W.T)
    x_cm = torch.randn((1, 4096), device="cuda", dtype=torch.float16) * (4096**-0.5)
    w_cm = torch.randn((4096, 4096), device="cuda", dtype=torch.float16) * (4096**-0.5)
    out_cm = ops.gemv(x_cm, w_cm.t(), backend="triton")
    ref_cm = F.linear(x_cm, w_cm)
    assert compare(out_cm, ref_cm, "default", "float16")["passed"]
    colmajor_row = {
        "shape": "M=1,K=4096,N=4096 (nn.Linear W.T)",
        "triton_event_ms": round(_time_cuda_event(lambda: ops.gemv(x_cm, w_cm.t(), backend="triton")), 5),
        "torch_event_ms": round(_time_cuda_event(lambda: F.linear(x_cm, w_cm)), 5),
        "triton_graph_ms": round(_time_cuda_graph(lambda: ops.gemv(x_cm, w_cm.t(), backend="triton")), 5),
        "torch_graph_ms": round(_time_cuda_graph(lambda: F.linear(x_cm, w_cm)), 5),
    }
    colmajor_row["speedup_event"] = round(colmajor_row["torch_event_ms"] / colmajor_row["triton_event_ms"], 3)
    colmajor_row["speedup_graph"] = round(colmajor_row["torch_graph_ms"] / colmajor_row["triton_graph_ms"], 3)

    # Fused Gate+Up+SwiGLU GEMV (FP16 & W8A16 FP8)
    swiglu_rows = []
    for label, k, n in (("qwen05b-ffn-m1", 896, 4864), ("llama1b-ffn-m1", 2048, 8192)):
        sc = k**-0.5
        a = (torch.randn((1, k), device="cuda", dtype=torch.float16) * sc).contiguous()
        wg = (torch.randn((k, n), device="cuda", dtype=torch.float16) * sc).contiguous()
        wu = (torch.randn((k, n), device="cuda", dtype=torch.float16) * sc).contiguous()
        w_gu = torch.cat([wg, wu], dim=1).contiguous()
        ref_s = F.silu(torch.mm(a, wg).float()) * torch.mm(a, wu).float()
        if label == "qwen05b-ffn-m1":
            target = capture_root / "track2-gemv-swiglu"
            target.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            out_s = ops.gemv_swiglu(a, w_gu, backend="triton")
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        acc_s = compare(out_s, ref_s.to(torch.float16), "swiglu", "float16")
        if not acc_s["passed"]:
            raise RuntimeError(f"Track 2 gemv_swiglu {label} failed: {acc_s}")

        def torch_swiglu_ffn():
            return F.silu(torch.mm(a, wg)) * torch.mm(a, wu)

        t_s_ev = _time_cuda_event(lambda: ops.gemv_swiglu(a, w_gu, backend="triton"))
        t_t_ev = _time_cuda_event(torch_swiglu_ffn)
        t_s_gr = _time_cuda_graph(lambda: ops.gemv_swiglu(a, w_gu, backend="triton"))
        t_t_gr = _time_cuda_graph(torch_swiglu_ffn)
        srow = {
            "case_id": label,
            "shape": f"M=1,K={k},N={n}",
            "fp16_event_ms": round(t_s_ev, 5),
            "torch_event_ms": round(t_t_ev, 5),
            "speedup_event": round(t_t_ev / t_s_ev, 3),
            "fp16_graph_ms": round(t_s_gr, 5),
            "torch_graph_ms": round(t_t_gr, 5),
            "speedup_graph": round(t_t_gr / t_s_gr, 3),
            "max_abs": acc_s["max_abs"],
        }
        if hasattr(torch, "float8_e4m3fn"):
            wf = w_gu.float()
            s_gu = (wf.abs().amax(dim=0).clamp_min(1e-6) / 448.0).to(torch.float32).contiguous()
            w_gu_f8 = (wf / s_gu[None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            out_sf8 = ops.gemv_swiglu(a, w_gu_f8, scale_gu=s_gu, backend="triton")
            ref_sf8 = references.gemv_swiglu(a, w_gu_f8, scale_gu=s_gu)
            assert compare(out_sf8, ref_sf8, "swiglu", "float16")["passed"]
            t_sf8_ev = _time_cuda_event(lambda: ops.gemv_swiglu(a, w_gu_f8, scale_gu=s_gu, backend="triton"))
            t_sf8_gr = _time_cuda_graph(lambda: ops.gemv_swiglu(a, w_gu_f8, scale_gu=s_gu, backend="triton"))
            srow["w8a16_event_ms"] = round(t_sf8_ev, 5)
            srow["w8a16_graph_ms"] = round(t_sf8_gr, 5)
            srow["w8a16_speedup_event_vs_torch"] = round(t_t_ev / t_sf8_ev, 3)
            srow["w8a16_speedup_graph_vs_torch"] = round(t_t_gr / t_sf8_gr, 3)
        swiglu_rows.append(srow)

    return {
        "decode_gemv": gemv_rows,
        "colmajor_linear": colmajor_row,
        "fused_gemv_swiglu": swiglu_rows,
    }


def run_track3_gemm_and_fp8(capture_root: Path) -> dict:
    """Track 3: Persistent FP16 GEMM & Ada sm_89 0-Spill FP8 GEMM + live FP8 config diagnostic."""
    torch.manual_seed(7003)
    cap = torch.cuda.get_device_capability()
    rows = []

    for dim in (1024, 2048, 4096):
        inv_s = dim**-0.25
        a = (torch.randn((dim, dim), device="cuda", dtype=torch.float16) * inv_s).contiguous()
        b = (torch.randn((dim, dim), device="cuda", dtype=torch.float16) * inv_s).contiguous()
        ref = torch.mm(a, b)
        if dim == 2048:
            target = capture_root / "track3-gemm-persistent-2048"
            target.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            out_p = ops.matmul(a, b, variant="persistent", backend="triton")
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        acc_p = compare(out_p, ref, "default", "float16")
        if not acc_p["passed"]:
            raise RuntimeError(f"Persistent GEMM {dim}^3 failed: {acc_p}")

        flops = 2.0 * dim * dim * dim
        t_cub_ev = _time_cuda_event(lambda: torch.mm(a, b), warmup=5, samples=15, repeats=3)
        t_pers_ev = _time_cuda_event(lambda: ops.matmul(a, b, variant="persistent", backend="triton"), warmup=5, samples=15, repeats=3)
        t_cub_gr = _time_cuda_graph(lambda: torch.mm(a, b), warmup=5, samples=15, repeats=5)
        t_pers_gr = _time_cuda_graph(lambda: ops.matmul(a, b, variant="persistent", backend="triton"), warmup=5, samples=15, repeats=5)
        row: dict = {
            "dim": dim,
            "fp16_cublas_event_ms": round(t_cub_ev, 5),
            "fp16_persistent_event_ms": round(t_pers_ev, 5),
            "persistent_vs_cublas_event": round(t_cub_ev / t_pers_ev, 3),
            "fp16_cublas_graph_ms": round(t_cub_gr, 5),
            "fp16_persistent_graph_ms": round(t_pers_gr, 5),
            "persistent_vs_cublas_graph": round(t_cub_gr / t_pers_gr, 3),
            "fp16_persistent_tflops_graph": _tflops(flops, t_pers_gr),
            "fp16_cublas_tflops_graph": _tflops(flops, t_cub_gr),
            "persistent_max_abs": acc_p["max_abs"],
        }

        if cap >= (8, 9) and hasattr(torch, "float8_e4m3fn"):
            a_fp8, sa = quantize_fp8(a, per_row=False)
            b_fp8, sb = quantize_fp8(b, per_row=False)
            b_fp8_col = b_fp8.t().contiguous().t()
            if dim in (2048, 4096):
                target = capture_root / f"track3-gemm-fp8-{dim}"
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
            row["fp8_sm89"] = {
                "event_ms": round(t_f8_ev, 5),
                "graph_ms": round(t_f8_gr, 5),
                "tflops_event": _tflops(flops, t_f8_ev),
                "tflops_graph": _tflops(flops, t_f8_gr),
                "speedup_event_vs_fp16_cublas": round(t_cub_ev / t_f8_ev, 3),
                "speedup_graph_vs_fp16_cublas": round(t_cub_gr / t_f8_gr, 3),
                "max_abs": acc_f8["max_abs"],
            }
        rows.append(row)

    # Diagnostic Ada sm_89 FP8 tile sweep at 4096^3 (helps verify optimal 0-spill tile on live silicon)
    fp8_sweep = []
    if cap >= (8, 9) and hasattr(torch, "float8_e4m3fn"):
        dim = 4096
        inv_s = dim**-0.25
        a = (torch.randn((dim, dim), device="cuda", dtype=torch.float16) * inv_s).contiguous()
        b = (torch.randn((dim, dim), device="cuda", dtype=torch.float16) * inv_s).contiguous()
        a_fp8, sa = quantize_fp8(a, per_row=False)
        b_fp8, sb = quantize_fp8(b, per_row=False)
        b_fp8_col = b_fp8.t().contiguous().t()
        flops = 2.0 * dim * dim * dim
        candidates = (
            dict(bm=128, bn=128, bk=64, group=8, warps=8, stages=3, persistent=True),
            dict(bm=128, bn=128, bk=64, group=8, warps=8, stages=4, persistent=True),
            dict(bm=128, bn=128, bk=128, group=8, warps=8, stages=3, persistent=True),
            dict(bm=128, bn=64, bk=128, group=8, warps=4, stages=3, persistent=True),
            dict(bm=64, bn=128, bk=128, group=8, warps=4, stages=3, persistent=True),
            dict(bm=128, bn=128, bk=64, group=8, warps=8, stages=3, persistent=False),
        )
        for cfg in candidates:
            try:
                t_gr = _time_cuda_graph(
                    lambda c=cfg: ops.matmul_fp8(
                        a_fp8, b_fp8_col, sa, sb, out_dtype=torch.float16, config=c, backend="triton"
                    ),
                    warmup=3, samples=10, repeats=3,
                )
                fp8_sweep.append({"config": cfg, "graph_ms": round(t_gr, 5), "tflops_graph": _tflops(flops, t_gr)})
            except Exception as exc:
                fp8_sweep.append({"config": cfg, "error": str(exc)[:180]})

    return {"gemm_rows": rows, "fp8_4096_sweep": fp8_sweep}


def run_track4_llm_ops_v2(capture_root: Path) -> dict:
    """Track 4: Liger-Level LLM Fused Suite v2 (Event & Graph + Peak VRAM)."""
    torch.manual_seed(7004)
    llm: dict = {}

    target = capture_root / "track4-llm-ops-v2"
    target.mkdir(parents=True, exist_ok=True)

    # 1. RMSNorm & Residual+RMSNorm
    for label, shape in (("2048x1024", (2048, 1024)), ("2048x4096", (2048, 4096))):
        x = torch.randn(shape, device="cuda", dtype=torch.float16)
        r = torch.randn_like(x)
        w = torch.randn((shape[-1],), device="cuda", dtype=torch.float16)
        if label == "2048x1024":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            y_rms = ops.rmsnorm(x, w, backend="triton")
            y_rrms, h_rrms = ops.residual_rmsnorm(x, r, w, backend="triton")
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        assert compare(y_rms, references.rmsnorm(x.float(), w.float()).to(torch.float16), "rmsnorm", "float16")["passed"]
        ref_ry, ref_rh = references.residual_rmsnorm(x.float(), r.float(), w.float())
        assert compare(y_rrms, ref_ry.to(torch.float16), "rmsnorm", "float16")["passed"]
        assert compare(h_rrms, ref_rh.to(torch.float16), "default", "float16")["passed"]

        def torch_rms(x_=x, w_=w):
            return (x_.float() * torch.rsqrt(x_.float().square().mean(-1, keepdim=True) + 1e-6) * w_.float()).to(torch.float16)

        def torch_rrms(x_=x, r_=r, w_=w):
            h = x_ + r_
            return (h.float() * torch.rsqrt(h.float().square().mean(-1, keepdim=True) + 1e-6) * w_.float()).to(torch.float16), h

        t_ev = _time_cuda_event(lambda: ops.rmsnorm(x, w, backend="triton"))
        t_ref_ev = _time_cuda_event(torch_rms)
        t_gr = _time_cuda_graph(lambda: ops.rmsnorm(x, w, backend="triton"))
        t_ref_gr = _time_cuda_graph(torch_rms)
        llm[f"rmsnorm_{label}"] = {
            "triton_event_ms": round(t_ev, 5),
            "torch_event_ms": round(t_ref_ev, 5),
            "speedup_event": round(t_ref_ev / t_ev, 3),
            "triton_graph_ms": round(t_gr, 5),
            "torch_graph_ms": round(t_ref_gr, 5),
            "speedup_graph": round(t_ref_gr / t_gr, 3),
        }

        tr_ev = _time_cuda_event(lambda: ops.residual_rmsnorm(x, r, w, backend="triton"))
        tr_ref_ev = _time_cuda_event(torch_rrms)
        tr_gr = _time_cuda_graph(lambda: ops.residual_rmsnorm(x, r, w, backend="triton"))
        tr_ref_gr = _time_cuda_graph(torch_rrms)
        llm[f"residual_rmsnorm_{label}"] = {
            "triton_event_ms": round(tr_ev, 5),
            "torch_event_ms": round(tr_ref_ev, 5),
            "speedup_event": round(tr_ref_ev / tr_ev, 3),
            "triton_graph_ms": round(tr_gr, 5),
            "torch_graph_ms": round(tr_ref_gr, 5),
            "speedup_graph": round(tr_ref_gr / tr_gr, 3),
        }

    # 2. SwiGLU & SwiGLU Packed
    for label, shape in (("2048x2816", (2048, 2816)), ("2048x8192", (2048, 8192))):
        g = torch.randn(shape, device="cuda", dtype=torch.float16)
        u = torch.randn_like(g)
        gu = torch.cat([g, u], dim=-1).contiguous()
        if label == "2048x2816":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
        try:
            y_sw = ops.swiglu(g, u, backend="triton")
            y_swp = ops.swiglu_packed(gu, backend="triton")
        finally:
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        ref_sw = references.swiglu(g.float(), u.float()).to(torch.float16)
        assert compare(y_sw, ref_sw, "swiglu", "float16")["passed"]
        assert compare(y_swp, ref_sw, "swiglu", "float16")["passed"]

        t_ev = _time_cuda_event(lambda: ops.swiglu(g, u, backend="triton"))
        t_ref_ev = _time_cuda_event(lambda: F.silu(g) * u)
        t_gr = _time_cuda_graph(lambda: ops.swiglu(g, u, backend="triton"))
        t_ref_gr = _time_cuda_graph(lambda: F.silu(g) * u)
        llm[f"swiglu_{label}"] = {
            "triton_event_ms": round(t_ev, 5),
            "torch_event_ms": round(t_ref_ev, 5),
            "speedup_event": round(t_ref_ev / t_ev, 3),
            "triton_graph_ms": round(t_gr, 5),
            "torch_graph_ms": round(t_ref_gr, 5),
            "speedup_graph": round(t_ref_gr / t_gr, 3),
        }

        def torch_swp(gu_=gu):
            a_, b_ = gu_.chunk(2, dim=-1)
            return F.silu(a_) * b_

        tp_ev = _time_cuda_event(lambda: ops.swiglu_packed(gu, backend="triton"))
        tp_ref_ev = _time_cuda_event(torch_swp)
        tp_gr = _time_cuda_graph(lambda: ops.swiglu_packed(gu, backend="triton"))
        tp_ref_gr = _time_cuda_graph(torch_swp)
        llm[f"swiglu_packed_{label}"] = {
            "triton_event_ms": round(tp_ev, 5),
            "torch_event_ms": round(tp_ref_ev, 5),
            "speedup_event": round(tp_ref_ev / tp_ev, 3),
            "triton_graph_ms": round(tp_gr, 5),
            "torch_graph_ms": round(tp_ref_gr, 5),
            "speedup_graph": round(tp_ref_gr / tp_gr, 3),
        }

    # 3. 2D-Tiled RoPE & Fused RoPE + KV Cache Update
    x_rp = torch.randn((1, 16, 1024, 64), device="cuda", dtype=torch.float16)
    cos, sin = build_rope_cache(2048, 64, device="cuda", dtype=torch.float32)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
    try:
        y_rp = ops.rope(x_rp, cos[:1024], sin[:1024], backend="triton")
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    assert compare(y_rp, references.rope(x_rp.float(), cos[:1024], sin[:1024]).to(torch.float16), "rope", "float16")["passed"]
    llm["rope_2d_1x16x1024x64"] = {
        "triton_event_ms": round(_time_cuda_event(lambda: ops.rope(x_rp, cos[:1024], sin[:1024], backend="triton")), 5),
        "torch_event_ms": round(_time_cuda_event(lambda: references.rope(x_rp, cos[:1024], sin[:1024])), 5),
        "triton_graph_ms": round(_time_cuda_graph(lambda: ops.rope(x_rp, cos[:1024], sin[:1024], backend="triton")), 5),
        "torch_graph_ms": round(_time_cuda_graph(lambda: references.rope(x_rp, cos[:1024], sin[:1024])), 5),
    }
    llm["rope_2d_1x16x1024x64"]["speedup_event"] = round(
        llm["rope_2d_1x16x1024x64"]["torch_event_ms"] / llm["rope_2d_1x16x1024x64"]["triton_event_ms"], 3
    )
    llm["rope_2d_1x16x1024x64"]["speedup_graph"] = round(
        llm["rope_2d_1x16x1024x64"]["torch_graph_ms"] / llm["rope_2d_1x16x1024x64"]["triton_graph_ms"], 3
    )

    q_c = torch.randn((1, 14, 512, 64), device="cuda", dtype=torch.float16)
    k_c = torch.randn((1, 2, 512, 64), device="cuda", dtype=torch.float16)
    v_c = torch.randn((1, 2, 512, 64), device="cuda", dtype=torch.float16)
    kc = torch.zeros((1, 2, 1024, 64), device="cuda", dtype=torch.float16)
    vc = torch.zeros_like(kc)
    os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
    try:
        q_rot = ops.rope_and_cache_update(q_c, k_c, v_c, kc, vc, cos, sin, pos=0, backend="triton")
    finally:
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    kc_r, vc_r = torch.zeros_like(kc), torch.zeros_like(vc)
    q_rot_r = references.rope_and_cache_update(q_c, k_c, v_c, kc_r, vc_r, cos, sin, pos=0)
    assert compare(q_rot, q_rot_r, "rope", "float16")["passed"]
    assert compare(kc[:, :, :512], kc_r[:, :, :512], "rope", "float16")["passed"]
    assert torch.equal(vc[:, :, :512], vc_r[:, :, :512])
    llm["rope_and_cache_512"] = {
        "triton_event_ms": round(_time_cuda_event(lambda: ops.rope_and_cache_update(q_c, k_c, v_c, kc, vc, cos, sin, pos=0, backend="triton")), 5),
        "torch_event_ms": round(_time_cuda_event(lambda: references.rope_and_cache_update(q_c, k_c, v_c, kc_r, vc_r, cos, sin, pos=0)), 5),
        "triton_graph_ms": round(_time_cuda_graph(lambda: ops.rope_and_cache_update(q_c, k_c, v_c, kc, vc, cos, sin, pos=0, backend="triton")), 5),
        "torch_graph_ms": round(_time_cuda_graph(lambda: references.rope_and_cache_update(q_c, k_c, v_c, kc_r, vc_r, cos, sin, pos=0)), 5),
    }
    llm["rope_and_cache_512"]["speedup_event"] = round(
        llm["rope_and_cache_512"]["torch_event_ms"] / llm["rope_and_cache_512"]["triton_event_ms"], 3
    )
    llm["rope_and_cache_512"]["speedup_graph"] = round(
        llm["rope_and_cache_512"]["torch_graph_ms"] / llm["rope_and_cache_512"]["triton_graph_ms"], 3
    )

    # 4. Zero-Temp Chunked Fused Linear + CrossEntropy at V=32000 (M=2048, H=1024)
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

    assert compare(loss_tri.detach(), loss_ref.detach(), "fused_linear_ce", "float32")["passed"]
    assert compare(gx_tri, gx_ref, "fused_linear_ce", "float16")["passed"]
    assert compare(gw_tri, gw_ref, "fused_linear_ce", "float16")["passed"]

    def run_ce_tri():
        l_ = torch.ops.triton_ops_lab.fused_linear_ce(hx, hw, tgt, None, -100, 256)
        torch.autograd.grad(l_, (hx, hw))

    def run_ce_ref():
        l_ = F.cross_entropy(F.linear(hx, hw).float(), tgt)
        torch.autograd.grad(l_, (hx, hw))

    t_ce_tri = _time_cuda_event(run_ce_tri, warmup=3, samples=10, repeats=1)
    t_ce_ref = _time_cuda_event(run_ce_ref, warmup=3, samples=10, repeats=1)
    llm["fused_linear_ce_v32000"] = {
        "shape": f"M={m_ce},H={h_ce},V={v_ce},chunk=256",
        "triton_peak_delta_mb": round(tri_peak_delta_mb, 2),
        "torch_peak_delta_mb": round(ref_peak_delta_mb, 2),
        "vram_saved_mb": round(ref_peak_delta_mb - tri_peak_delta_mb, 2),
        "vram_reduction_ratio": round(ref_peak_delta_mb / max(tri_peak_delta_mb, 1e-6), 2),
        "triton_fwd_bwd_ms": round(t_ce_tri, 4),
        "torch_fwd_bwd_ms": round(t_ce_ref, 4),
        "speedup": round(t_ce_ref / t_ce_tri, 3),
    }
    return llm


def run_track5_backward(capture_root: Path) -> dict:
    """Track 5: Zero-Spill Attention Backward (warps=8) & Split-M Fused dGELU+dBias Backward."""
    torch.manual_seed(7005)
    out = {}
    for dtype_name in ("float16", "bfloat16"):
        dtype = getattr(torch, dtype_name)
        rows = []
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
            if dtype_name == "float16" and label == "attn-bwd-causal-512":
                target = capture_root / "track5-attention-bwd"
                target.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
            try:
                dq, dk, dv = ops.attention_backward(
                    do, q.detach(), k.detach(), v.detach(), out=o_det, lse=lse_det, causal=True, backend="triton"
                )
            finally:
                os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
            for name, got, exp in (("dQ", dq, ref_dq), ("dK", dk, ref_dk), ("dV", dv, ref_dv)):
                acc = compare(got, exp.to(dtype), "attention_bwd", dtype_name)
                if not acc["passed"]:
                    raise RuntimeError(f"Track 5 {label} {dtype_name} {name} failed: {acc}")

            t_tri = _time_cuda_event(
                lambda: ops.attention_backward(
                    do, q.detach(), k.detach(), v.detach(), out=o_det, lse=lse_det, causal=True, backend="triton"
                )
            )

            def torch_bwd(q_=q, k_=k, v_=v, do_=do):
                o_t = F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)
                torch.autograd.grad(o_t, (q_, k_, v_), do_)

            t_torch = _time_cuda_event(torch_bwd)
            rows.append(
                {
                    "case_id": f"{label}-{dtype_name}",
                    "triton_event_ms": round(t_tri, 5),
                    "torch_event_ms": round(t_torch, 5),
                    "speedup": round(t_torch / t_tri, 3),
                }
            )

        for label, dim in (("gemm-gelu-bwd-256", 256), ("gemm-gelu-bwd-1024", 1024)):
            a = torch.randn((dim, dim), device="cuda", dtype=dtype, requires_grad=True)
            b = torch.randn((dim, dim), device="cuda", dtype=dtype, requires_grad=True)
            bias = torch.randn((dim,), device="cuda", dtype=dtype, requires_grad=True)
            go = torch.randn((dim, dim), device="cuda", dtype=dtype)
            ref_da, ref_db, ref_dbias = references.matmul_backward(
                go.float(), a.detach().float(), b.detach().float(), bias.detach().float(), "gelu"
            )
            if dtype_name == "float16" and label == "gemm-gelu-bwd-1024":
                target = capture_root / "track5-matmul-bwd"
                target.mkdir(parents=True, exist_ok=True)
                os.environ["TRITON_LAB_CAPTURE_DIR"] = str(target)
            try:
                da, db, dbias = ops.matmul_backward(
                    go, a.detach(), b.detach(), bias.detach(), activation="gelu", backend="triton"
                )
            finally:
                os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
            for name, got, exp in (("dA", da, ref_da), ("dB", db, ref_db), ("dBias", dbias, ref_dbias)):
                acc = compare(got, exp.to(dtype), "matmul_bwd", dtype_name)
                if not acc["passed"]:
                    raise RuntimeError(f"Track 5 {label} {dtype_name} {name} failed: {acc}")

            t_tri = _time_cuda_event(
                lambda: ops.matmul_backward(go, a.detach(), b.detach(), bias.detach(), activation="gelu", backend="triton")
            )

            def torch_mm_bwd(a_=a, b_=b, bias_=bias, go_=go):
                y_t = F.gelu(a_ @ b_ + bias_, approximate="tanh")
                torch.autograd.grad(y_t, (a_, b_, bias_), go_)

            t_ref = _time_cuda_event(torch_mm_bwd)
            rows.append(
                {
                    "case_id": f"{label}-{dtype_name}",
                    "triton_event_ms": round(t_tri, 5),
                    "torch_event_ms": round(t_ref, 5),
                    "speedup": round(t_ref / t_tri, 3),
                }
            )
        out[dtype_name] = rows
    return out


def run_track6_e2e_llm() -> dict:
    """Track 6: Full-Model E2E LLM Inference (Qwen2.5-0.5B Standard/Modern + C++ Seq + W8A16 + MLA)."""
    torch.manual_seed(7006)
    results: dict = {}
    prompt_len, decode_steps = 512, 32

    def _bench_gqa_mode(modern: bool) -> dict:
        cfg = replace(GQA_PRESETS["qwen2.5-0.5b"], max_seq_len=max(1024, prompt_len + decode_steps))
        model = GQALM(cfg, use_modern_llm_ops=modern).to("cuda", torch.float16).eval()
        prompt = torch.randn((1, prompt_len, cfg.hidden_size), device="cuda", dtype=torch.float16)
        toks = [
            torch.randn((1, 1, cfg.hidden_size), device="cuda", dtype=torch.float16)
            for _ in range(decode_steps)
        ]

        # Parity gate: prefill + decode step 0
        c_ref = model.make_cache(1, device="cuda", dtype=torch.float16)
        c_tri = model.make_cache(1, device="cuda", dtype=torch.float16)
        with torch.no_grad():
            pre_ref = model(prompt, kv_cache=c_ref, pos=0, backend="torch")
            pre_tri = model(prompt, kv_cache=c_tri, pos=0, backend="triton")
            dec_ref = model(toks[0], kv_cache=c_ref, pos=prompt_len, backend="torch")
            dec_tri = model(toks[0], kv_cache=c_tri, pos=prompt_len, backend="triton")
        pre_diff = float((pre_tri - pre_ref).abs().max().item())
        dec_diff = float((dec_tri - dec_ref).abs().max().item())

        # Torch timings
        t_pre_torch = _time_cuda_event(lambda: model(prompt, kv_cache=c_ref, pos=0, backend="torch"), warmup=3, samples=10, repeats=1)
        t_dec_torch_ev = _time_cuda_event(
            lambda: [model(tok, kv_cache=c_ref, pos=prompt_len + i, backend="torch") for i, tok in enumerate(toks)],
            warmup=1, samples=5, repeats=1,
        ) / decode_steps
        t_dec_torch_gr = _time_cuda_graph(
            lambda: model(toks[0], kv_cache=c_ref, pos=prompt_len, backend="torch"),
            warmup=3, samples=15, repeats=3,
        )

        # Triton FP16 timings (automatic C++ CUBIN v3 fast dispatch + GEMV + fused ops)
        t_pre_tri = _time_cuda_event(lambda: model(prompt, kv_cache=c_tri, pos=0, backend="triton"), warmup=3, samples=10, repeats=1)
        t_dec_tri_ev = _time_cuda_event(
            lambda: [model(tok, kv_cache=c_tri, pos=prompt_len + i, backend="triton") for i, tok in enumerate(toks)],
            warmup=1, samples=5, repeats=1,
        ) / decode_steps
        t_dec_tri_gr = _time_cuda_graph(
            lambda: model(toks[0], kv_cache=c_tri, pos=prompt_len, backend="triton"),
            warmup=3, samples=15, repeats=3,
        )

        entry: dict = {
            "layers": cfg.num_hidden_layers,
            "use_modern_llm_ops": modern,
            "parity": {"prefill_max_abs": round(pre_diff, 6), "decode_max_abs": round(dec_diff, 6)},
            "prefill_ttft_event": {
                "torch_ms": round(t_pre_torch, 4),
                "triton_ms": round(t_pre_tri, 4),
                "speedup": round(t_pre_torch / t_pre_tri, 3),
            },
            "decode_tpot_event": {
                "torch_ms": round(t_dec_torch_ev, 4),
                "triton_fp16_ms": round(t_dec_tri_ev, 4),
                "speedup_triton_fp16": round(t_dec_torch_ev / t_dec_tri_ev, 3),
            },
            "decode_tpot_graph": {
                "torch_ms": round(t_dec_torch_gr, 4),
                "triton_fp16_ms": round(t_dec_tri_gr, 4),
                "speedup_triton_fp16": round(t_dec_torch_gr / t_dec_tri_gr, 3),
            },
        }

        # Single-call C++ CubinSequence Full-Model Decode (FP16)
        if cpp_launcher.is_available():
            c_cpp = model.make_cache(1, device="cuda", dtype=torch.float16)
            with torch.no_grad():
                model(prompt, kv_cache=c_cpp, pos=0, backend="triton")
            decode_cpp = prepare_gqa_lm_decode_cpp(model, c_cpp)
            out_cpp0 = decode_cpp(toks[0], pos=prompt_len)
            cpp_diff = float((out_cpp0 - dec_ref).abs().max().item())
            t_cpp_ev = _time_cuda_event(
                lambda: [decode_cpp(tok, pos=prompt_len + i) for i, tok in enumerate(toks)],
                warmup=1, samples=10, repeats=1,
            ) / decode_steps
            t_cpp_gr = _time_cuda_graph(
                lambda: decode_cpp(toks[0], pos=prompt_len),
                warmup=3, samples=15, repeats=3,
            )
            entry["cpp_sequence_fp16"] = {
                "kernel_count": decode_cpp.kernel_count,
                "decode_max_abs_vs_torch": round(cpp_diff, 6),
                "tpot_event_ms": round(t_cpp_ev, 4),
                "speedup_event_vs_torch": round(t_dec_torch_ev / t_cpp_ev, 3),
                "tpot_graph_ms": round(t_cpp_gr, 4),
                "speedup_graph_vs_torch": round(t_dec_torch_gr / t_cpp_gr, 3),
            }

            # W8A16 FP8 Full-Model C++ CubinSequence Decode
            if hasattr(torch, "float8_e4m3fn"):
                model.enable_fp8_w8a16()
                try:
                    c_w8 = model.make_cache(1, device="cuda", dtype=torch.float16)
                    with torch.no_grad():
                        model(prompt, kv_cache=c_w8, pos=0, backend="triton")
                    decode_w8 = prepare_gqa_lm_decode_cpp(model, c_w8)
                    out_w8_0 = decode_w8(toks[0], pos=prompt_len)
                    w8_diff = float((out_w8_0 - dec_ref).abs().max().item())
                    t_w8_ev = _time_cuda_event(
                        lambda: [decode_w8(tok, pos=prompt_len + i) for i, tok in enumerate(toks)],
                        warmup=1, samples=10, repeats=1,
                    ) / decode_steps
                    t_w8_gr = _time_cuda_graph(
                        lambda: decode_w8(toks[0], pos=prompt_len),
                        warmup=3, samples=15, repeats=3,
                    )
                    entry["cpp_sequence_w8a16_fp8"] = {
                        "kernel_count": decode_w8.kernel_count,
                        "decode_max_abs_vs_fp16_torch": round(w8_diff, 6),
                        "tpot_event_ms": round(t_w8_ev, 4),
                        "speedup_event_vs_torch": round(t_dec_torch_ev / t_w8_ev, 3),
                        "tpot_graph_ms": round(t_w8_gr, 4),
                        "speedup_graph_vs_torch": round(t_dec_torch_gr / t_w8_gr, 3),
                    }
                finally:
                    model.disable_fp8_w8a16()

        return entry

    for mode_label, modern in (("qwen25_05b_standard", False), ("qwen25_05b_modern", True)):
        results[mode_label] = _bench_gqa_mode(modern)
        torch.cuda.empty_cache()

    # DeepSeek-MLA-Lite 12L E2E
    cfg_m = replace(DEEPSEEK_MLA_PRESETS["deepseek-mla-lite"], max_seq_len=max(1024, prompt_len + decode_steps))
    m_mla = DeepSeekMLALM(cfg_m).to("cuda", torch.float16).eval()
    p_m = torch.randn((1, prompt_len, cfg_m.hidden_size), device="cuda", dtype=torch.float16)
    toks_m = [
        torch.randn((1, 1, cfg_m.hidden_size), device="cuda", dtype=torch.float16)
        for _ in range(decode_steps)
    ]
    cm_ref = m_mla.make_cache(1, device="cuda", dtype=torch.float16)
    cm_tri = m_mla.make_cache(1, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        mp_ref = m_mla(p_m, kv_cache=cm_ref, pos=0, backend="torch")
        mp_tri = m_mla(p_m, kv_cache=cm_tri, pos=0, backend="triton")
        md_ref = m_mla(toks_m[0], kv_cache=cm_ref, pos=prompt_len, backend="torch")
        md_tri = m_mla(toks_m[0], kv_cache=cm_tri, pos=prompt_len, backend="triton")

    t_mp_torch = _time_cuda_event(lambda: m_mla(p_m, kv_cache=cm_ref, pos=0, backend="torch"), warmup=3, samples=10, repeats=1)
    t_mp_tri = _time_cuda_event(lambda: m_mla(p_m, kv_cache=cm_tri, pos=0, backend="triton"), warmup=3, samples=10, repeats=1)
    t_md_torch_ev = _time_cuda_event(
        lambda: [m_mla(tok, kv_cache=cm_ref, pos=prompt_len + i, backend="torch") for i, tok in enumerate(toks_m)],
        warmup=1, samples=5, repeats=1,
    ) / decode_steps
    t_md_tri_ev = _time_cuda_event(
        lambda: [m_mla(tok, kv_cache=cm_tri, pos=prompt_len + i, backend="triton") for i, tok in enumerate(toks_m)],
        warmup=1, samples=5, repeats=1,
    ) / decode_steps
    t_md_torch_gr = _time_cuda_graph(lambda: m_mla(toks_m[0], kv_cache=cm_ref, pos=prompt_len, backend="torch"), warmup=3, samples=15, repeats=3)
    t_md_tri_gr = _time_cuda_graph(lambda: m_mla(toks_m[0], kv_cache=cm_tri, pos=prompt_len, backend="triton"), warmup=3, samples=15, repeats=3)

    mla_entry: dict = {
        "layers": cfg_m.num_hidden_layers,
        "parity": {
            "prefill_max_abs": round(float((mp_tri - mp_ref).abs().max().item()), 6),
            "decode_max_abs": round(float((md_tri - md_ref).abs().max().item()), 6),
        },
        "prefill_ttft_event": {
            "torch_ms": round(t_mp_torch, 4),
            "triton_ms": round(t_mp_tri, 4),
            "speedup": round(t_mp_torch / t_mp_tri, 3),
        },
        "decode_tpot_event": {
            "torch_ms": round(t_md_torch_ev, 4),
            "triton_fp16_ms": round(t_md_tri_ev, 4),
            "speedup": round(t_md_torch_ev / t_md_tri_ev, 3),
        },
        "decode_tpot_graph": {
            "torch_ms": round(t_md_torch_gr, 4),
            "triton_fp16_ms": round(t_md_tri_gr, 4),
            "speedup": round(t_md_torch_gr / t_md_tri_gr, 3),
        },
    }
    if cpp_launcher.is_available():
        cm_cpp = m_mla.make_cache(1, device="cuda", dtype=torch.float16)
        with torch.no_grad():
            m_mla(p_m, kv_cache=cm_cpp, pos=0, backend="triton")
        dec_mla_cpp = prepare_mla_lm_decode_cpp(m_mla, cm_cpp)
        out_mcpp0 = dec_mla_cpp(toks_m[0], pos=prompt_len)
        t_mcpp_ev = _time_cuda_event(
            lambda: [dec_mla_cpp(tok, pos=prompt_len + i) for i, tok in enumerate(toks_m)],
            warmup=1, samples=10, repeats=1,
        ) / decode_steps
        t_mcpp_gr = _time_cuda_graph(
            lambda: dec_mla_cpp(toks_m[0], pos=prompt_len),
            warmup=3, samples=15, repeats=3,
        )
        mla_entry["cpp_sequence_fp16"] = {
            "kernel_count": dec_mla_cpp.kernel_count,
            "decode_max_abs_vs_torch": round(float((out_mcpp0 - md_ref).abs().max().item()), 6),
            "tpot_event_ms": round(t_mcpp_ev, 4),
            "speedup_event_vs_torch": round(t_md_torch_ev / t_mcpp_ev, 3),
            "tpot_graph_ms": round(t_mcpp_gr, 4),
            "speedup_graph_vs_torch": round(t_md_torch_gr / t_mcpp_gr, 3),
        }
    if hasattr(torch, "float8_e4m3fn"):
        m_mla.enable_fp8_w8a16()
        try:
            t_md_w8_ev = _time_cuda_event(
                lambda: [m_mla(tok, kv_cache=cm_tri, pos=prompt_len + i, backend="triton") for i, tok in enumerate(toks_m)],
                warmup=1, samples=5, repeats=1,
            ) / decode_steps
            t_md_w8_gr = _time_cuda_graph(
                lambda: m_mla(toks_m[0], kv_cache=cm_tri, pos=prompt_len, backend="triton"),
                warmup=3, samples=15, repeats=3,
            )
            mla_entry["decode_w8a16_fp8"] = {
                "tpot_event_ms": round(t_md_w8_ev, 4),
                "speedup_event_vs_torch": round(t_md_torch_ev / t_md_w8_ev, 3),
                "tpot_graph_ms": round(t_md_w8_gr, 4),
                "speedup_graph_vs_torch": round(t_md_torch_gr / t_md_w8_gr, 3),
            }
        finally:
            m_mla.disable_fp8_w8a16()
    results["deepseek_mla_lite"] = mla_entry
    results["fast_cubin_cache_stats"] = cpp_launcher.fast_cubin_cache_stats()
    return results


def run_sanitizers(path: Path) -> dict:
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
        "240",
        sys.executable,
        "-m",
        "pytest",
        "tests/test_phase7.py",
        "tests/test_phase6.py",
        "-m",
        "gpu",
        "-q",
    ]
    with log_file.open("w") as log:
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return sanitizer_result(proc.returncode, log_file.read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root")
    parser.add_argument("--tag", default="l4-phase7")
    parser.add_argument("--skip-sanitizer", action="store_true")
    args = parser.parse_args()

    ops.require_cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    root = output_root(args.output_root)
    path = new_run(root, f"phase7-sota-{args.tag}")
    capture_root = path / "ir-capture"
    capture_root.mkdir(parents=True, exist_ok=True)
    cuobjdump = find_cuda_tool("cuobjdump")

    print("[1/8] Running triton-lab check --device cuda ...", flush=True)
    smoke = check("cuda")
    if not all(r["passed"] for r in smoke):
        write_json(path / "smoke-failed.json", smoke)
        raise RuntimeError("CUDA smoke correctness gate failed")

    print("[2/8] Track 1 · Universal Serving Attention (Grouped Paged/FP8/Contiguous/Window/Cache) ...", flush=True)
    t1 = run_track1_serving_attention(capture_root)

    print("[3/8] Track 2 · Decode GEMV & Small-M Skinny GEMM (FP16 / W8A16 / SwiGLU) ...", flush=True)
    t2 = run_track2_decode_gemv(capture_root)

    print("[4/8] Track 3 · Persistent FP16 GEMM & Ada sm_89 0-Spill FP8 GEMM ...", flush=True)
    t3 = run_track3_gemm_and_fp8(capture_root)

    print("[5/8] Track 4 · Liger-Level LLM Fused Suite v2 ...", flush=True)
    t4 = run_track4_llm_ops_v2(capture_root)

    print("[6/8] Track 5 · Zero-Spill Backward Autograd ...", flush=True)
    t5 = run_track5_backward(capture_root)

    print("[7/8] Track 6 · Full-Model E2E LLM Inference (Qwen2.5-0.5B + C++ Seq + W8A16 + MLA) ...", flush=True)
    t6 = run_track6_e2e_llm()

    print("[8/8] Auditing PTX/SASS & running compute-sanitizer memcheck ...", flush=True)
    ir_audit = inspect_ir_and_sass(capture_root, cuobjdump)

    if args.skip_sanitizer:
        san = {"status": "skipped"}
    else:
        san = run_sanitizers(path)

    # Hard check on IR/SASS invariants (report cleanly in summary)
    max_spills = max((int(v.get("spills") or 0) for v in ir_audit.values()), default=0)
    total_f64 = sum(int((v.get("ptx") or {}).get("f64_ops") or 0) for v in ir_audit.values())
    total_atomics = sum(int((v.get("ptx") or {}).get("atomic_ops") or 0) for v in ir_audit.values())
    total_dfma = sum(int((v.get("sass") or {}).get("DFMA_DMUL_DADD") or 0) for v in ir_audit.values())

    summary = {
        "phase": "Phase 7 (Universal SOTA Engine)",
        "tag": args.tag,
        "environment": {
            **environment(),
            "triton_version_tuple": list(triton_version_tuple()),
            "has_approx_fdiv": has_approx_fdiv(),
            "cpp_launcher_available": cpp_launcher.is_available(),
        },
        "smoke_passed": len(smoke),
        "ir_gate_totals": {
            "kernels_audited": len(ir_audit),
            "max_spills": max_spills,
            "total_f64_ops": total_f64,
            "total_atomic_ops": total_atomics,
            "total_dfma_dmul_dadd": total_dfma,
        },
        "track1_serving_attention": t1,
        "track2_decode_gemv": t2,
        "track3_gemm_and_fp8": t3,
        "track4_llm_ops_v2": t4,
        "track5_backward": t5,
        "track6_e2e_llm": t6,
        "ir_and_sass_audit": ir_audit,
        "sanitizer": san,
    }
    out_file = path / f"phase7-sota-summary-{args.tag}.json"
    write_json(out_file, summary)
    print(f"PHASE7_SOTA_VERIFY_COMPLETE: {out_file}", flush=True)
    print("PHASE7_SUMMARY_JSON_BEGIN", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("PHASE7_SUMMARY_JSON_END", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
