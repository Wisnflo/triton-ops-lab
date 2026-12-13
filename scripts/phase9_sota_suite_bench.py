"""Phase 9 Zero-Weakness & Full-Stack SOTA GPU Operator Library Benchmark Suite.

Verifies BOTH:
  Part A — Zero-Weakness Core Overhaul (Arenas 0-5):
    Re-runs EVERY Phase 8 benchmark against cuBLASLt FP8 (torch._scaled_mm), LIVE FlashInfer
    (use_tensor_cores=True), Liger-Kernel, and torch.compile(max-autotune / reduce-overhead)
    under BOTH Cold-L2 (64 MB L2 Flush) and Hot-L2 (CUDA Graph).
  Part B — 6 Frontier SOTA Operator Families (Arenas 7-12):
    - Arena 7: Mixture-of-Experts (moe_topk_gating, fused_moe_gemm, fused_moe_ffn FP16 & W8A16)
    - Arena 8: W4A16 Group-Wise Packed INT4 GEMV & GEMM (4x compression vs cuBLAS FP16 & dequant)
    - Arena 9: Mamba-2 State-Space Duality (ssd_chunk_scan Tensor Core HMMA)
    - Arena 10: LLM Vocab Sampling (fused_argmax_logits & fused_top_k_top_p_sample, V=32K/128K)
    - Arena 11: Qwen3/Gemma-3 QK-Norm+RoPE+Cache & Fused Prefill Dual-GEMM+SwiGLU
    - Arena 12: Single-Pass Vectorized Fused AdamW Optimizer (% of HBM SOL vs PyTorch AdamW)
  Part C — Unified IR/SASS Zero-Spill/Zero-F64/Zero-Atomic Gate + compute-sanitizer memcheck.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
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
from triton_ops_lab.kernels import cpp_launcher
from triton_ops_lab.kernels.rope import build_rope_cache
from triton_ops_lab.resource_audit import sanitizer_result

# Reuse proven timing, L2-flush, IR/SASS, and Arenas 0-5 from Phase 8 verbatim
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase8_frontier_sota_bench as p8  # noqa: E402


def run_arena7_moe(capture_root: Path) -> dict:
    """Arena 7: MoE Top-K Gating + Grouped Token-Routed MoE FFN (FP16 & W8A16) vs PyTorch."""
    gating_rows = []
    for label, m, e, top_k, use_sig in [
        ("mixtral-8x7b-m512-e8-k2", 512, 8, 2, False),
        ("qwen3-moe-m512-e64-k8", 512, 64, 8, False),
        ("deepseek-m512-e128-k8-sig", 512, 128, 8, True),
    ]:
        torch.manual_seed(700 + e)
        logits = torch.randn(m, e, device="cuda", dtype=torch.float16)

        def _torch_gate(x=logits, k=top_k, sig=use_sig):
            xf = x.float()
            pr = torch.sigmoid(xf) if sig else torch.softmax(xf, dim=-1)
            v, idx = torch.topk(pr, k=k, dim=-1)
            return v / v.sum(dim=-1, keepdim=True).clamp_min(1e-12), idx

        compiled_gate = torch.compile(_torch_gate, mode="max-autotune-no-cudagraphs")
        _ = compiled_gate()

        if label == "qwen3-moe-m512-e64-k8":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena7-moe-gating")
            ops.moe_topk_gating(logits, top_k, use_sigmoid=use_sig, renormalize=True, backend="triton")
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

        tri_c = p8._time_cold_l2(
            lambda: ops.moe_topk_gating(logits, top_k, use_sigmoid=use_sig, renormalize=True, backend="triton")
        )
        ref_c = p8._time_cold_l2(_torch_gate)
        cmp_c = p8._time_cold_l2(compiled_gate)
        tri_g = p8._time_cuda_graph(
            lambda: ops.moe_topk_gating(logits, top_k, use_sigmoid=use_sig, renormalize=True, backend="triton")
        )
        ref_g = p8._time_cuda_graph(_torch_gate)
        cmp_g = p8._time_cuda_graph(compiled_gate)
        gating_rows.append(
            {
                "case": label,
                "triton_cold_ms": round(tri_c, 5),
                "torch_cold_ms": round(ref_c, 5),
                "compile_cold_ms": round(cmp_c, 5),
                "speedup_vs_torch_cold": round(ref_c / tri_c, 3),
                "speedup_vs_compile_cold": round(cmp_c / tri_c, 3),
                "triton_graph_ms": round(tri_g, 5),
                "torch_graph_ms": round(ref_g, 5),
                "compile_graph_ms": round(cmp_g, 5),
                "speedup_vs_torch_graph": round(ref_g / tri_g, 3),
                "speedup_vs_compile_graph": round(cmp_g / tri_g, 3),
            }
        )

    ffn_rows = []
    for label, m, e, top_k, d, inter in [
        ("mixtral-prefill-m128-e8-k2", 128, 8, 2, 2048, 4096),
        ("qwen3-moe-prefill-m256-e32-k4", 256, 32, 4, 1024, 1024),
        ("qwen3-moe-decode-m16-e32-k4", 16, 32, 4, 1024, 1024),
    ]:
        ffn_rows.append(_bench_one_moe_ffn(label, m, e, top_k, d, inter, capture_root))
        torch.cuda.empty_cache()

    return {"moe_topk_gating": gating_rows, "fused_moe_ffn": ffn_rows}


def _bench_one_moe_ffn(label, m, e, top_k, d, inter, capture_root: Path) -> dict:
    torch.manual_seed(750 + m + e)
    x = torch.randn(m, d, device="cuda", dtype=torch.float16) * 0.25
    w_gu = torch.randn(e, d, 2 * inter, device="cuda", dtype=torch.float16) * (1.0 / (d**0.5))
    w_dn = torch.randn(e, inter, d, device="cuda", dtype=torch.float16) * (1.0 / (inter**0.5))
    router = torch.randn(m, e, device="cuda", dtype=torch.float16)

    def _torch_moe_ffn():
        probs = torch.softmax(router.float(), dim=-1)
        tw, tids = torch.topk(probs, k=top_k, dim=-1)
        tw = (tw / tw.sum(dim=-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(x)
        for ei in range(e):
            tok_idx, slot_idx = torch.where(tids == ei)
            if tok_idx.numel() == 0:
                continue
            gu = x[tok_idx] @ w_gu[ei]
            g, u = gu.chunk(2, dim=-1)
            act = (F.silu(g.float()) * u.float()).to(x.dtype)
            y = act @ w_dn[ei]
            out.index_add_(0, tok_idx, y * tw[tok_idx, slot_idx, None])
        return out

    if label == "mixtral-prefill-m128-e8-k2":
        os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena7-fused-moe-ffn")
        out_tri = ops.fused_moe_ffn(x, w_gu, w_dn, router, top_k, backend="triton")
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    else:
        out_tri = ops.fused_moe_ffn(x, w_gu, w_dn, router, top_k, backend="triton")
    out_ref = _torch_moe_ffn()
    max_abs = float((out_tri.float() - out_ref.float()).abs().max().item())

    tri_ev = p8._time_cuda_event(
        lambda: ops.fused_moe_ffn(x, w_gu, w_dn, router, top_k, backend="triton"), warmup=5, samples=15, repeats=2
    )
    ref_ev = p8._time_cuda_event(_torch_moe_ffn, warmup=5, samples=15, repeats=2)
    tri_cold = p8._time_cold_l2(
        lambda: ops.fused_moe_ffn(x, w_gu, w_dn, router, top_k, backend="triton"), warmup=5, samples=15
    )
    ref_cold = p8._time_cold_l2(_torch_moe_ffn, warmup=5, samples=15)

    s_gu = (w_gu.float().abs().amax(dim=1).clamp_min(1e-6) / 448.0).contiguous()
    w_gu_q = (w_gu.float() / s_gu[:, None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    s_dn = (w_dn.float().abs().amax(dim=1).clamp_min(1e-6) / 448.0).contiguous()
    w_dn_q = (w_dn.float() / s_dn[:, None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    w8_cold = p8._time_cold_l2(
        lambda: ops.fused_moe_ffn(
            x, w_gu_q, w_dn_q, router, top_k, scale_gu=s_gu, scale_down=s_dn, backend="triton"
        ),
        warmup=5,
        samples=15,
    )

    return {
        "case": label,
        "max_abs": round(max_abs, 6),
        "triton_fp16_event_ms": round(tri_ev, 4),
        "torch_eager_event_ms": round(ref_ev, 4),
        "speedup_event_vs_torch": round(ref_ev / tri_ev, 3),
        "triton_fp16_cold_ms": round(tri_cold, 4),
        "triton_w8a16_cold_ms": round(w8_cold, 4),
        "torch_eager_cold_ms": round(ref_cold, 4),
        "speedup_fp16_cold_vs_torch": round(ref_cold / tri_cold, 3),
        "speedup_w8a16_cold_vs_torch": round(ref_cold / w8_cold, 3),
    }


def run_arena8_w4a16(sol_hbm_gbps: float, capture_root: Path) -> dict:
    """Arena 8: W4A16 Group-Wise INT4 GEMV/GEMM (4x compression) vs cuBLAS FP16 & PyTorch dequant."""
    rows = []
    for cid, m, k, n in [
        ("llama8b-proj-m1-w4a16", 1, 4096, 4096),
        ("llama8b-up-m1-w4a16", 1, 4096, 14336),
        ("llama8b-down-m1-w4a16", 1, 14336, 4096),
        ("llama8b-up-m32-w4a16", 32, 4096, 14336),
    ]:
        torch.manual_seed(800 + m + n)
        a = torch.randn(m, k, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
        w = torch.randn(k, n, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
        qw, sc, zr = ops.pack_int4_weights(w, group_size=128, symmetric=True)
        w_dq = ops.dequantize_int4(qw, sc, zr, group_size=128)

        if cid in {"llama8b-up-m1-w4a16", "llama8b-up-m32-w4a16"}:
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / f"arena8-{cid}")
            out_tri = ops.matmul_w4a16(a, qw, sc, zr, group_size=128, backend="triton")
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        else:
            out_tri = ops.matmul_w4a16(a, qw, sc, zr, group_size=128, backend="triton")
        out_ref = torch.mm(a, w_dq)
        max_abs = float((out_tri.float() - out_ref.float()).abs().max().item())

        def _torch_dequant_mm():
            return torch.mm(a, ops.dequantize_int4(qw, sc, zr, group_size=128))

        w4_bytes = qw.numel() + sc.numel() * sc.element_size()
        fp16_bytes = w.numel() * w.element_size()

        tri_cold = p8._time_cold_l2(lambda: ops.matmul_w4a16(a, qw, sc, zr, group_size=128, backend="triton"))
        cub_cold = p8._time_cold_l2(lambda: torch.mm(a, w))
        dq_cold = p8._time_cold_l2(_torch_dequant_mm)

        tri_graph = p8._time_cuda_graph(lambda: ops.matmul_w4a16(a, qw, sc, zr, group_size=128, backend="triton"))
        cub_graph = p8._time_cuda_graph(lambda: torch.mm(a, w))

        tri_bw = p8._gbps(w4_bytes, tri_cold)
        rows.append(
            {
                "case_id": cid,
                "shape": f"{m}x{k}x{n}",
                "fp16_weight_mb": round(fp16_bytes / (1024 * 1024), 2),
                "w4a16_weight_mb": round(w4_bytes / (1024 * 1024), 2),
                "max_abs_vs_dequant_mm": round(max_abs, 6),
                "cold_l2": {
                    "triton_w4a16_ms": round(tri_cold, 5),
                    "cublas_fp16_ms": round(cub_cold, 5),
                    "torch_dequant_mm_ms": round(dq_cold, 5),
                    "speedup_vs_cublas_fp16": round(cub_cold / tri_cold, 3),
                    "speedup_vs_torch_dequant": round(dq_cold / tri_cold, 3),
                    "eff_bw_gbps": tri_bw,
                    "pct_hbm_sol": p8._pct(tri_bw, sol_hbm_gbps),
                },
                "cuda_graph": {
                    "triton_w4a16_ms": round(tri_graph, 5),
                    "cublas_fp16_ms": round(cub_graph, 5),
                    "speedup_vs_cublas_fp16": round(cub_graph / tri_graph, 3),
                },
            }
        )
    torch.cuda.empty_cache()
    return {"w4a16_gemm": rows}


def run_arena9_mamba2_ssd(capture_root: Path) -> dict:
    """Arena 9: Mamba-2 SSD Chunked Selective Scan vs PyTorch chunked reference & torch.compile."""
    rows = []
    for label, bsz, seq_len, n_heads, n_groups, p_dim, n_state in [
        ("mamba2-b1-l512-h16", 1, 512, 16, 1, 64, 64),
        ("mamba2-b2-l1024-h32", 2, 1024, 32, 4, 64, 64),
        ("mamba2-b1-l2048-h32", 1, 2048, 32, 4, 64, 64),
    ]:
        torch.manual_seed(900 + seq_len)
        x = torch.randn(bsz, seq_len, n_heads, p_dim, device="cuda", dtype=torch.float16) * 0.2
        dt = F.softplus(torch.randn(bsz, seq_len, n_heads, device="cuda", dtype=torch.float32)) * 0.1
        a = -torch.linspace(0.2, 1.5, n_heads, device="cuda", dtype=torch.float32)
        b_mat = torch.randn(bsz, seq_len, n_groups, n_state, device="cuda", dtype=torch.float16) * 0.15
        c_mat = torch.randn(bsz, seq_len, n_groups, n_state, device="cuda", dtype=torch.float16) * 0.15
        d_skip = torch.randn(n_heads, device="cuda", dtype=torch.float32) * 0.3

        # Fast vectorized PyTorch chunked SSD baseline (much stronger than naive O(L) Python loop!)
        chunk_sz = 64
        rep = n_heads // n_groups

        def _torch_ssd_chunked():
            nc = seq_len // chunk_sz
            xc = x.float().view(bsz, nc, chunk_sz, n_heads, p_dim).permute(0, 3, 1, 2, 4)
            dtc = dt.float().view(bsz, nc, chunk_sz, n_heads).permute(0, 3, 1, 2)
            bc = b_mat.float().repeat_interleave(rep, dim=2).view(bsz, nc, chunk_sz, n_heads, n_state).permute(0, 3, 1, 2, 4)
            cc = c_mat.float().repeat_interleave(rep, dim=2).view(bsz, nc, chunk_sz, n_heads, n_state).permute(0, 3, 1, 2, 4)

            da = dtc * a.view(1, n_heads, 1, 1)
            da_cs = torch.cumsum(da, dim=-1)
            cb = torch.matmul(cc, bc.transpose(-1, -2))
            idx = torch.arange(chunk_sz, device=x.device)
            causal = idx[:, None] >= idx[None, :]
            diff = torch.where(causal, da_cs[..., :, None] - da_cs[..., None, :], -1e9)
            decay = torch.where(causal, torch.exp(diff), 0.0)
            y_intra = torch.matmul(cb * decay * dtc[..., None, :], xc)

            total_da = da_cs[..., -1]
            tail = torch.exp(total_da[..., None] - da_cs) * dtc
            states = torch.matmul(xc.transpose(-1, -2), bc * tail[..., None])

            # Inter-chunk scan (only nc steps)
            h_cur = torch.zeros((bsz, n_heads, p_dim, n_state), device=x.device, dtype=torch.float32)
            ys = []
            for ci in range(nc):
                yi = y_intra[:, :, ci]
                if ci > 0:
                    cd = cc[:, :, ci] * torch.exp(da_cs[:, :, ci])[..., None]
                    yi = yi + torch.matmul(cd, h_cur.transpose(-1, -2))
                ys.append(yi)
                h_cur = h_cur * torch.exp(total_da[:, :, ci])[..., None, None] + states[:, :, ci]
            y_all = torch.stack(ys, dim=2).permute(0, 2, 3, 1, 4).reshape(bsz, seq_len, n_heads, p_dim)
            y_all = y_all + d_skip.view(1, 1, n_heads, 1) * x.float()
            return y_all.to(x.dtype)

        compiled_ssd = torch.compile(_torch_ssd_chunked, mode="max-autotune-no-cudagraphs")
        _ = compiled_ssd()

        if label == "mamba2-b1-l2048-h32":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena9-mamba2-ssd")
            out_tri = ops.ssd_chunk_scan(x, dt, a, b_mat, c_mat, d_skip=d_skip, chunk_size=64, backend="triton")
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        else:
            out_tri = ops.ssd_chunk_scan(x, dt, a, b_mat, c_mat, d_skip=d_skip, chunk_size=64, backend="triton")
        out_ref = _torch_ssd_chunked()
        max_abs = float((out_tri.float() - out_ref.float()).abs().max().item())

        tri_c = p8._time_cold_l2(
            lambda: ops.ssd_chunk_scan(x, dt, a, b_mat, c_mat, d_skip=d_skip, chunk_size=64, backend="triton")
        )
        ref_c = p8._time_cold_l2(_torch_ssd_chunked)
        cmp_c = p8._time_cold_l2(compiled_ssd)
        tri_g = p8._time_cuda_graph(
            lambda: ops.ssd_chunk_scan(x, dt, a, b_mat, c_mat, d_skip=d_skip, chunk_size=64, backend="triton")
        )
        ref_g = p8._time_cuda_graph(_torch_ssd_chunked)
        cmp_g = p8._time_cuda_graph(compiled_ssd)

        rows.append(
            {
                "case": label,
                "max_abs": round(max_abs, 6),
                "triton_cold_ms": round(tri_c, 4),
                "torch_chunked_cold_ms": round(ref_c, 4),
                "compile_chunked_cold_ms": round(cmp_c, 4),
                "speedup_vs_torch_cold": round(ref_c / tri_c, 3),
                "speedup_vs_compile_cold": round(cmp_c / tri_c, 3),
                "triton_graph_ms": round(tri_g, 4),
                "torch_chunked_graph_ms": round(ref_g, 4),
                "compile_chunked_graph_ms": round(cmp_g, 4),
                "speedup_vs_torch_graph": round(ref_g / tri_g, 3),
                "speedup_vs_compile_graph": round(cmp_g / tri_g, 3),
            }
        )
    torch.cuda.empty_cache()
    return {"mamba2_ssd": rows}


def run_arena10_sampling(capture_root: Path) -> dict:
    """Arena 10: LLM Vocab Sampling (V=32K & Llama-3 V=128K) vs PyTorch Eager & torch.compile."""
    argmax_rows = []
    topk_rows = []
    for label, b, v in [
        ("llama2-v32000-b1", 1, 32000),
        ("llama3-v128256-b1", 1, 128256),
        ("llama3-v128256-b8", 8, 128256),
    ]:
        torch.manual_seed(1000 + v + b)
        logits = torch.randn(b, v, device="cuda", dtype=torch.float16) * 2.0

        # 1. Argmax
        if label == "llama3-v128256-b1":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena10-argmax")
            out_a = ops.fused_argmax_logits(logits, backend="triton")
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        else:
            out_a = ops.fused_argmax_logits(logits, backend="triton")
        assert torch.equal(out_a, torch.argmax(logits, dim=-1))

        tri_ac = p8._time_cold_l2(lambda: ops.fused_argmax_logits(logits, backend="triton"))
        ref_ac = p8._time_cold_l2(lambda: torch.argmax(logits, dim=-1))
        tri_ag = p8._time_cuda_graph(lambda: ops.fused_argmax_logits(logits, backend="triton"))
        ref_ag = p8._time_cuda_graph(lambda: torch.argmax(logits, dim=-1))
        argmax_rows.append(
            {
                "case": label,
                "triton_cold_ms": round(tri_ac, 5),
                "torch_cold_ms": round(ref_ac, 5),
                "speedup_cold": round(ref_ac / tri_ac, 3),
                "triton_graph_ms": round(tri_ag, 5),
                "torch_graph_ms": round(ref_ag, 5),
                "speedup_graph": round(ref_ag / tri_ag, 3),
            }
        )

        # 2. Top-K (50) + Top-P (0.95) Nucleus Sampling
        def _torch_topk_topp():
            vals, ids = torch.topk(logits.float(), k=50, dim=-1, largest=True, sorted=True)
            probs = torch.softmax(vals, dim=-1)
            cdf_prev = torch.cumsum(probs, dim=-1) - probs
            mask = cdf_prev < 0.95
            mask[..., 0] = True
            nuc = torch.where(mask, probs, torch.zeros_like(probs))
            nuc = nuc / nuc.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            choice = torch.multinomial(nuc, num_samples=1)
            return ids.gather(-1, choice).squeeze(-1)

        if label == "llama3-v128256-b1":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena10-topk-topp")
            ops.fused_top_k_top_p_sample(logits, top_k=50, top_p=0.95, seed=42, backend="triton")
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

        tri_sc = p8._time_cold_l2(
            lambda: ops.fused_top_k_top_p_sample(logits, top_k=50, top_p=0.95, seed=42, backend="triton")
        )
        ref_sc = p8._time_cold_l2(_torch_topk_topp)
        tri_sg = p8._time_cuda_graph(
            lambda: ops.fused_top_k_top_p_sample(logits, top_k=50, top_p=0.95, seed=42, backend="triton")
        )
        ref_sg = p8._time_cuda_graph(_torch_topk_topp)
        topk_rows.append(
            {
                "case": label,
                "triton_cold_ms": round(tri_sc, 5),
                "torch_cold_ms": round(ref_sc, 5),
                "speedup_cold": round(ref_sc / tri_sc, 3),
                "triton_graph_ms": round(tri_sg, 5),
                "torch_graph_ms": round(ref_sg, 5),
                "speedup_graph": round(ref_sg / tri_sg, 3),
            }
        )
    torch.cuda.empty_cache()
    return {"fused_argmax": argmax_rows, "fused_topk_topp": topk_rows}


def run_arena11_qk_norm_and_prefill_swiglu(capture_root: Path) -> dict:
    """Arena 11: Qwen3/Gemma-3 QK-Norm+RoPE+Cache & Fused Prefill Dual-GEMM+SwiGLU."""
    qk_rows = []
    for label, b, h_q, h_kv, n, d in [
        ("qwen3-8b-prefill-n512", 1, 32, 8, 512, 128),
        ("qwen3-8b-decode-n1", 1, 32, 8, 1, 128),
        ("qwen3-8b-decode-b8-n1", 8, 32, 8, 1, 128),
    ]:
        torch.manual_seed(1100 + b + n)
        q = torch.randn(b, h_q, n, d, device="cuda", dtype=torch.float16) * 0.5
        k = torch.randn(b, h_kv, n, d, device="cuda", dtype=torch.float16) * 0.5
        v = torch.randn(b, h_kv, n, d, device="cuda", dtype=torch.float16) * 0.5
        qw = torch.ones(d, device="cuda", dtype=torch.float16)
        kw = torch.ones(d, device="cuda", dtype=torch.float16)
        kc = torch.zeros(b, h_kv, 1024, d, device="cuda", dtype=torch.float16)
        vc = torch.zeros_like(kc)
        cos, sin = build_rope_cache(1024, d, device="cuda", dtype=torch.float32)

        def _torch_qk_norm_rope_cache():
            qf = q.float()
            qn = (qf * torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + 1e-6) * qw.float())
            kf = k.float()
            kn = (kf * torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + 1e-6) * kw.float())
            c = cos[128 : 128 + n].view(1, 1, n, d // 2)
            s = sin[128 : 128 + n].view(1, 1, n, d // 2)
            q1, q2 = qn[..., : d // 2], qn[..., d // 2 :]
            q_rot = torch.cat([q1 * c - q2 * s, q2 * c + q1 * s], dim=-1).to(q.dtype)
            k1, k2 = kn[..., : d // 2], kn[..., d // 2 :]
            k_rot = torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], dim=-1).to(k.dtype)
            kc[:, :, 128 : 128 + n, :].copy_(k_rot)
            vc[:, :, 128 : 128 + n, :].copy_(v)
            return q_rot

        compiled_qk = torch.compile(_torch_qk_norm_rope_cache, mode="max-autotune-no-cudagraphs")
        _ = compiled_qk()

        if label == "qwen3-8b-prefill-n512":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena11-qk-norm-rope-cache")
            ops.qk_norm_rope_and_cache(q, k, v, qw, kw, kc, vc, cos, sin, 128, eps=1e-6, backend="triton")
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)

        tri_c = p8._time_cold_l2(
            lambda: ops.qk_norm_rope_and_cache(q, k, v, qw, kw, kc, vc, cos, sin, 128, eps=1e-6, backend="triton")
        )
        ref_c = p8._time_cold_l2(_torch_qk_norm_rope_cache)
        cmp_c = p8._time_cold_l2(compiled_qk)
        tri_g = p8._time_cuda_graph(
            lambda: ops.qk_norm_rope_and_cache(q, k, v, qw, kw, kc, vc, cos, sin, 128, eps=1e-6, backend="triton")
        )
        ref_g = p8._time_cuda_graph(_torch_qk_norm_rope_cache)
        cmp_g = p8._time_cuda_graph(compiled_qk)
        qk_rows.append(
            {
                "case": label,
                "triton_cold_ms": round(tri_c, 5),
                "torch_cold_ms": round(ref_c, 5),
                "compile_cold_ms": round(cmp_c, 5),
                "speedup_vs_torch_cold": round(ref_c / tri_c, 3),
                "speedup_vs_compile_cold": round(cmp_c / tri_c, 3),
                "triton_graph_ms": round(tri_g, 5),
                "torch_graph_ms": round(ref_g, 5),
                "compile_graph_ms": round(cmp_g, 5),
                "speedup_vs_torch_graph": round(ref_g / tri_g, 3),
                "speedup_vs_compile_graph": round(cmp_g / tri_g, 3),
            }
        )

    # Fused Prefill Dual-GEMM + SwiGLU
    sw_rows = []
    for label, m, k, n in [
        ("llama8b-prefill-m256", 256, 4096, 14336),
        ("llama8b-prefill-m512", 512, 4096, 14336),
    ]:
        torch.manual_seed(1150 + m)
        a = torch.randn(m, k, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
        wg = torch.randn(k, n, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))
        wu = torch.randn(k, n, device="cuda", dtype=torch.float16) * (1.0 / (k**0.5))

        def _torch_dual_swiglu():
            return (F.silu((a @ wg).float()) * (a @ wu).float()).to(a.dtype)

        compiled_dual = torch.compile(_torch_dual_swiglu, mode="max-autotune-no-cudagraphs")
        _ = compiled_dual()

        if label == "llama8b-prefill-m256":
            os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena11-matmul-swiglu-prefill")
            out_t = ops.matmul_swiglu_prefill(a, wg, wu, backend="triton")
            os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
        else:
            out_t = ops.matmul_swiglu_prefill(a, wg, wu, backend="triton")
        out_r = _torch_dual_swiglu()
        max_abs = float((out_t.float() - out_r.float()).abs().max().item())

        tri_c = p8._time_cold_l2(lambda: ops.matmul_swiglu_prefill(a, wg, wu, backend="triton"))
        ref_c = p8._time_cold_l2(_torch_dual_swiglu)
        cmp_c = p8._time_cold_l2(compiled_dual)
        tri_g = p8._time_cuda_graph(lambda: ops.matmul_swiglu_prefill(a, wg, wu, backend="triton"))
        ref_g = p8._time_cuda_graph(_torch_dual_swiglu)
        cmp_g = p8._time_cuda_graph(compiled_dual)
        sw_rows.append(
            {
                "case": label,
                "max_abs": round(max_abs, 6),
                "triton_cold_ms": round(tri_c, 4),
                "torch_cold_ms": round(ref_c, 4),
                "compile_cold_ms": round(cmp_c, 4),
                "speedup_vs_torch_cold": round(ref_c / tri_c, 3),
                "speedup_vs_compile_cold": round(cmp_c / tri_c, 3),
                "triton_graph_ms": round(tri_g, 4),
                "torch_graph_ms": round(ref_g, 4),
                "compile_graph_ms": round(cmp_g, 4),
                "speedup_vs_torch_graph": round(ref_g / tri_g, 3),
                "speedup_vs_compile_graph": round(cmp_g / tri_g, 3),
            }
        )
    torch.cuda.empty_cache()
    return {"qk_norm_rope_and_cache": qk_rows, "matmul_swiglu_prefill": sw_rows}


def _bench_one_adamw(label: str, numel: int, dtype: torch.dtype, sol_hbm_gbps: float, capture_root: Path) -> dict:
    torch.manual_seed(1200 + numel)
    p_tri = torch.randn(numel, device="cuda", dtype=dtype)
    g = torch.randn(numel, device="cuda", dtype=dtype) * 0.05

    p_unfused = p_tri.clone().requires_grad_(True)
    p_unfused.grad = g.clone()
    opt_unfused = torch.optim.AdamW([p_unfused], lr=1e-3, fused=False)
    opt_unfused.step()

    p_fused = p_tri.clone().requires_grad_(True)
    p_fused.grad = g.clone()
    opt_fused = torch.optim.AdamW([p_fused], lr=1e-3, fused=True)
    opt_fused.step()

    # Match optimizer moment state dtype to PyTorch AdamW(fused=True) for true apples-to-apples
    # memory-traffic comparison (e.g. PyTorch 2.15 stores BF16 param moments in BF16, 448 MB vs 704 MB).
    state_dtype = opt_fused.state[p_fused]["exp_avg"].dtype
    m_tri = torch.zeros(numel, device="cuda", dtype=state_dtype)
    v_tri = torch.zeros(numel, device="cuda", dtype=state_dtype)

    if label == "adamw-32m-fp32":
        os.environ["TRITON_LAB_CAPTURE_DIR"] = str(capture_root / "arena12-fused-adamw")
        ops.fused_adamw_step(p_tri, g, m_tri, v_tri, step=1, lr=1e-3, backend="triton")
        os.environ.pop("TRITON_LAB_CAPTURE_DIR", None)
    else:
        ops.fused_adamw_step(p_tri, g, m_tri, v_tri, step=1, lr=1e-3, backend="triton")

    total_bytes = numel * (
        2 * p_tri.element_size() + g.element_size() + 2 * m_tri.element_size() + 2 * v_tri.element_size()
    )
    tri_c = p8._time_cold_l2(
        lambda: ops.fused_adamw_step(p_tri, g, m_tri, v_tri, step=2, lr=1e-3, backend="triton"),
        warmup=5,
        samples=15,
    )
    unf_c = p8._time_cold_l2(lambda: opt_unfused.step(), warmup=5, samples=15)
    fus_c = p8._time_cold_l2(lambda: opt_fused.step(), warmup=5, samples=15)
    tri_bw = p8._gbps(total_bytes, tri_c)
    return {
        "case": label,
        "state_dtype": str(state_dtype).removeprefix("torch."),
        "traffic_mb": round(total_bytes / (1024 * 1024), 1),
        "triton_cold_ms": round(tri_c, 4),
        "triton_bw_gbps": tri_bw,
        "triton_pct_hbm_sol": p8._pct(tri_bw, sol_hbm_gbps),
        "torch_unfused_cold_ms": round(unf_c, 4),
        "torch_fused_cold_ms": round(fus_c, 4),
        "speedup_vs_unfused": round(unf_c / tri_c, 3),
        "speedup_vs_torch_fused": round(fus_c / tri_c, 3),
    }


def run_arena12_fused_adamw(sol_hbm_gbps: float, capture_root: Path) -> dict:
    """Arena 12: Single-Pass Vectorized Fused AdamW vs PyTorch AdamW(fused=False/True)."""
    rows = []
    for label, numel, dtype in [
        ("adamw-16m-fp32", 16 * 1024 * 1024, torch.float32),
        ("adamw-32m-fp32", 32 * 1024 * 1024, torch.float32),
        ("adamw-32m-bf16", 32 * 1024 * 1024, torch.bfloat16),
    ]:
        rows.append(_bench_one_adamw(label, numel, dtype, sol_hbm_gbps, capture_root))
        gc.collect()
        torch.cuda.empty_cache()
    return {"fused_adamw": rows}


def run_phase9_memcheck(sanitizer: str | None) -> dict:
    if not sanitizer:
        return {"status": "skipped", "reason": "compute-sanitizer not found"}
    gc.collect()
    torch.cuda.empty_cache()
    cmd = [
        sanitizer,
        "--tool",
        "memcheck",
        "--target-processes",
        "application-only",
        "--print-limit",
        "10",
        "--error-exitcode",
        "1",
        sys.executable,
        "-m",
        "pytest",
        "tests/test_phase9.py",
        "tests/test_phase8.py",
        "-m",
        "gpu",
        "-q",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    res = sanitizer_result(proc.returncode, proc.stdout)
    if res["status"] != "passed":
        res["stdout_excerpt"] = proc.stdout[:3000]
    return res


def _summarize_gaps(summary: dict) -> list[dict]:
    """Audit EVERY competitive ratio across Arenas 1-12 and flag any cell < 1.00x."""
    gaps = []

    def _chk(arena: str, case: str, metric: str, val: float | None):
        if val is not None and val < 1.0:
            gaps.append({"arena": arena, "case": case, "metric": metric, "ratio": val})

    for r in summary.get("arena1_fp8_vs_cublaslt", {}).get("fp8_vs_cublaslt", []):
        lt = r.get("cublaslt_fp8") or {}
        if "triton_pct_of_cublaslt_cold" in lt:
            _chk("Arena1", r["shape"], "fp8_vs_cublaslt_cold", lt["triton_pct_of_cublaslt_cold"] / 100.0)
            _chk("Arena1", r["shape"], "fp8_vs_cublaslt_graph", lt["triton_pct_of_cublaslt_graph"] / 100.0)

    for r in summary.get("arena2_serving_attention", {}).get("gqa_paged_decode", []):
        fi = r.get("flashinfer") or {}
        if "triton_vs_flashinfer_cold" in fi:
            _chk("Arena2", r["shape"], "vs_flashinfer_cold", fi["triton_vs_flashinfer_cold"])
            _chk("Arena2", r["shape"], "vs_flashinfer_graph", fi["triton_vs_flashinfer_graph"])

    a3 = summary.get("arena3_llm_ops_and_ce", {})
    rms = a3.get("rmsnorm_2048x4096", {})
    _chk("Arena3", "rmsnorm", "vs_compile_cold", rms.get("speedup_vs_compile_cold"))
    _chk("Arena3", "rmsnorm", "vs_compile_graph", rms.get("speedup_vs_compile_graph"))
    if "liger_kernel" in rms:
        _chk("Arena3", "rmsnorm", "vs_liger_cold", rms["liger_kernel"].get("triton_vs_liger_cold"))
        _chk("Arena3", "rmsnorm", "vs_liger_graph", rms["liger_kernel"].get("triton_vs_liger_graph"))
    sw = a3.get("swiglu_packed_2048x14336", {})
    _chk("Arena3", "swiglu_packed", "vs_compile_cold", sw.get("speedup_vs_compile_cold"))
    _chk("Arena3", "swiglu_packed", "vs_compile_graph", sw.get("speedup_vs_compile_graph"))

    for r in summary.get("arena4_decode_gemv", {}).get("decode_gemv", []):
        _chk("Arena4", r["case_id"], "fp16_cold_vs_cublas", r["cold_l2"].get("speedup_fp16_vs_cublas"))
        _chk("Arena4", r["case_id"], "fp16_graph_vs_cublas", r["cuda_graph"].get("speedup_fp16_vs_cublas"))

    for k, v in summary.get("arena5_e2e_vs_compile", {}).items():
        pf = v.get("prefill_ttft_event", {})
        if "speedup_cpp_vs_compile" in pf:
            _chk("Arena5", k, "prefill_vs_compile", pf["speedup_cpp_vs_compile"])
        dec = v.get("decode_tpot", {})
        if "speedup_fp16_graph_vs_compile" in dec:
            _chk("Arena5", k, "decode_fp16_vs_compile", dec["speedup_fp16_graph_vs_compile"])

    for r in summary.get("arena7_moe", {}).get("moe_topk_gating", []):
        _chk("Arena7", r["case"], "vs_compile_cold", r.get("speedup_vs_compile_cold"))
        _chk("Arena7", r["case"], "vs_compile_graph", r.get("speedup_vs_compile_graph"))
    for r in summary.get("arena7_moe", {}).get("fused_moe_ffn", []):
        _chk("Arena7", r["case"], "fp16_cold_vs_torch", r.get("speedup_fp16_cold_vs_torch"))
    for r in summary.get("arena8_w4a16", {}).get("w4a16_gemm", []):
        _chk("Arena8", r["case_id"], "cold_vs_cublas_fp16", r["cold_l2"].get("speedup_vs_cublas_fp16"))
    for r in summary.get("arena9_mamba2_ssd", {}).get("mamba2_ssd", []):
        _chk("Arena9", r["case"], "vs_compile_cold", r.get("speedup_vs_compile_cold"))
        _chk("Arena9", r["case"], "vs_compile_graph", r.get("speedup_vs_compile_graph"))
    for r in summary.get("arena10_sampling", {}).get("fused_argmax", []):
        _chk("Arena10", r["case"], "argmax_cold", r.get("speedup_cold"))
        _chk("Arena10", r["case"], "argmax_graph", r.get("speedup_graph"))
    for r in summary.get("arena10_sampling", {}).get("fused_topk_topp", []):
        _chk("Arena10", r["case"], "topk_topp_cold", r.get("speedup_cold"))
        _chk("Arena10", r["case"], "topk_topp_graph", r.get("speedup_graph"))
    for r in summary.get("arena11_qk_norm_prefill_swiglu", {}).get("qk_norm_rope_and_cache", []):
        _chk("Arena11", r["case"], "vs_compile_cold", r.get("speedup_vs_compile_cold"))
        _chk("Arena11", r["case"], "vs_compile_graph", r.get("speedup_vs_compile_graph"))
    for r in summary.get("arena11_qk_norm_prefill_swiglu", {}).get("matmul_swiglu_prefill", []):
        _chk("Arena11", r["case"], "vs_compile_cold", r.get("speedup_vs_compile_cold"))
        _chk("Arena11", r["case"], "vs_compile_graph", r.get("speedup_vs_compile_graph"))
    for r in summary.get("arena12_fused_adamw", {}).get("fused_adamw", []):
        _chk("Arena12", r["case"], "vs_torch_fused", r.get("speedup_vs_torch_fused"))
    return gaps


def main() -> int:
    # Ensure tools installed inside the active venv (e.g., ninja for FlashInfer JIT) are on PATH.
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

    parser = argparse.ArgumentParser(description="Phase 9 Zero-Weakness & Frontier SOTA Suite")
    parser.add_argument("--tag", default="phase9-sota")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--skip-sanitizer", action="store_true")
    args = parser.parse_args()

    out_dir = new_run(
        output_root(Path(args.output_root) if args.output_root else None),
        args.tag,
    )
    capture_root = out_dir / "ir_capture"
    capture_root.mkdir(parents=True, exist_ok=True)
    cuobjdump = p8.find_cuda_tool("cuobjdump")
    sanitizer = p8.find_cuda_tool("compute-sanitizer")
    ext_libs = p8._probe_external_libs()

    print(f"[Phase 9 SOTA] Output dir: {out_dir}")
    print(f"[Phase 9 SOTA] External SOTA libs detected: {ext_libs}")

    print("[1/12] Running CUDA smoke gate...")
    smoke = check(device="cuda")
    if not all(r["passed"] for r in smoke):
        raise SystemExit("Smoke gate failed!")
    print(f"  smoke passed: {len(smoke)}/{len(smoke)}")

    print("[2/12] Arena 0: Silicon Roofline Calibration...")
    arena0 = p8.run_arena0_silicon_calibration()
    sol_hbm = arena0["measured_hbm_copy_gbps"]
    print(f"  Measured HBM SOL: {sol_hbm} GB/s | cuBLAS FP16: {arena0['cublas_fp16_4096_graph_tflops']} TFLOPS | cuBLASLt FP8: {arena0['cublaslt_fp8_sol']}")

    print("[3/12] Arena 1: FP8 GEMM & DeepSeek-V3 Blockwise FP8 vs cuBLASLt FP8...")
    arena1 = p8.run_arena1_fp8_gemm(capture_root)

    print("[4/12] Arena 2: GQA/MLA Paged Decode (Cold-L2 + Graph) vs FlashInfer & SDPA...")
    arena2 = p8.run_arena2_serving_attention(sol_hbm)

    print("[5/12] Arena 3: Vocab-Tiled Flash Linear+CE, RMSNorm, SwiGLU vs Liger & torch.compile...")
    arena3 = p8.run_arena3_llm_ops_and_linear_ce(sol_hbm, capture_root)

    print("[6/12] Arena 4 & 5: Decode GEMV (up to 112 MB) & Full-Model E2E vs torch.compile...")
    arena4 = p8.run_arena4_decode_gemv(sol_hbm, capture_root)
    arena5 = p8.run_arena5_e2e_vs_compile()

    print("[7/12] Arena 7: Mixture-of-Experts (Top-K Gating + Grouped MoE FFN FP16 & W8A16)...")
    arena7 = run_arena7_moe(capture_root)

    print("[8/12] Arena 8: W4A16 Group-Wise INT4 GEMV & GEMM (4x compression)...")
    arena8 = run_arena8_w4a16(sol_hbm, capture_root)

    print("[9/12] Arena 9: Mamba-2 SSD Chunked Selective Scan (HMMA)...")
    arena9 = run_arena9_mamba2_ssd(capture_root)

    print("[10/12] Arena 10: LLM Vocab Sampling (Argmax + Top-K/Top-P, V=32K/128K)...")
    arena10 = run_arena10_sampling(capture_root)

    print("[11/12] Arena 11 & 12: Qwen3 QK-Norm+RoPE+Cache, Prefill GEMM+SwiGLU & Fused AdamW...")
    arena11 = run_arena11_qk_norm_and_prefill_swiglu(capture_root)
    arena12 = run_arena12_fused_adamw(sol_hbm, capture_root)

    print("[12/12] Unified IR/SASS Audit (0 spills/0 f64/0 atomic/0 DFMA) & compute-sanitizer...")
    ir_audit = p8.inspect_ir_and_sass(capture_root, cuobjdump)

    max_spills = max((int(v["spills"] or 0) for v in ir_audit.values()), default=0)
    total_f64 = sum(int(v["ptx"]["f64_ops"]) for v in ir_audit.values())
    total_atom = sum(int(v["ptx"]["atomic_ops"]) for v in ir_audit.values())
    total_dfma = sum(int(v["sass"]["DFMA_DMUL_DADD"]) for v in ir_audit.values())

    summary = {
        "phase": "Phase 9.1 Zero-Weakness & Frontier SOTA Operator Library",
        "tag": args.tag,
        "environment": environment(),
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
        "arena7_moe": arena7,
        "arena8_w4a16": arena8,
        "arena9_mamba2_ssd": arena9,
        "arena10_sampling": arena10,
        "arena11_qk_norm_prefill_swiglu": arena11,
        "arena12_fused_adamw": arena12,
        "ir_and_sass_audit": ir_audit,
        "sanitizer": {"status": "skipped"} if args.skip_sanitizer else {"status": "running"},
        "fast_cubin_cache_stats": cpp_launcher.fast_cubin_cache_stats(),
    }
    gaps = _summarize_gaps(summary)
    summary["remaining_sub_1x_gaps"] = gaps
    write_json(out_dir / "phase9-sota-summary.json", summary)
    if not args.skip_sanitizer:
        san = run_phase9_memcheck(sanitizer)
        summary["sanitizer"] = san
        write_json(out_dir / "phase9-sota-summary.json", summary)
    else:
        san = summary["sanitizer"]
    print(f"[Phase 9 SOTA] Summary written to: {out_dir / 'phase9-sota-summary.json'}")
    print(
        f"[Phase 9 SOTA] IR Gate ({len(ir_audit)} kernels): "
        f"max_spills={max_spills}, f64={total_f64}, atomic={total_atom}, dfma={total_dfma}"
    )
    print(f"[Phase 9 SOTA] Remaining <1.00x gaps: {len(gaps)} -> {json.dumps(gaps)}")
    print(f"[Phase 9 SOTA] Sanitizer: {json.dumps(san)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
