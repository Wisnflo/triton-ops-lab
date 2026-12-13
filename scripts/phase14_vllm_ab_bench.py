#!/usr/bin/env python3
"""Phase 14: 5-Battle A100-SXM4-80GB Head-to-Head Benchmark Suite against Live vLLM.

Battles:
  1. SM80 FP8 KV Cache Unlock: prove upstream vLLM TRITON_ATTN fails on SM80 while
     triton_ops_lab OOT plugin unlocks zero-I2F 2x FP8 KV cache with ~zero accuracy loss.
  2. Wave-Quantized Split-KV vs Upstream Fixed-16 TRITON_ATTN unified_attention
     (plus previewing 32/64-segment adaptive Split-KV inside vLLM unified_attention).
  3. A100 BF16 Sparse MoE (Qwen3-30B-A3B: E=128, K=8, N=768, H=2048):
     vLLM default fused_experts vs tuned A100 config preview vs triton_ops_lab fused_moe_ffn.
  4. Large-Vocab Sampling (V=151,936 / 256,000): vLLM topk_topp_triton vs
     triton_ops_lab fused_top_k_top_p_sample.
  5. Live End-to-End vLLM Serving (subprocess-isolated): Qwen/Qwen3-8B (BF16 + SM80 FP8 KV)
     and Qwen/Qwen3-30B-A3B across FLASH_ATTN / TRITON_ATTN / TRITON_OPS_LAB OOT Plugin.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch


def _bench_cuda(
    fn: Callable[[], Any],
    *,
    warmup: int = 8,
    iters: int = 25,
    flush_l2: bool = True,
    cuda_graph: bool = False,
) -> float:
    """Return median latency in milliseconds (Cold-L2 or CUDA Graph replay)."""
    flush_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="cuda") if (flush_l2 and not cuda_graph) else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    if cuda_graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            g.replay()
            e.record()
            e.synchronize()
            times.append(s.elapsed_time(e))
        return float(statistics.median(times))

    times = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return float(statistics.median(times))


def _git_head(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    except Exception:
        return "unknown"


def _provenance() -> dict[str, Any]:
    import triton

    props = torch.cuda.get_device_properties(0)
    try:
        import vllm

        vllm_ver = getattr(vllm, "__version__", "unknown")
        vllm_path = str(Path(vllm.__file__).resolve().parent)
    except Exception as exc:
        vllm_ver = f"unavailable ({exc})"
        vllm_path = ""
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_name": props.name,
        "capability": [int(props.major), int(props.minor)],
        "sm_count": int(props.multi_processor_count),
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton_version": triton.__version__,
        "vllm_version": vllm_ver,
        "vllm_path": vllm_path,
        "triton_ops_lab_commit": _git_head(Path(__file__).resolve().parents[1]),
    }


# ---------------------------------------------------------------------------
# Battle 1: SM80 FP8 KV Cache Unlock
# ---------------------------------------------------------------------------


def run_battle_1() -> dict[str, Any]:
    from triton_ops_lab.integrations.vllm_plugin import (
        TritonOpsLabV1AttentionImpl,
        TritonOpsLabV1Metadata,
    )
    from triton_ops_lab.kernels.fp8_emul import fp8_e4m3fn_u8_to_bf16

    print("\n=== BATTLE 1: SM80 Zero-I2F FP8 KV Cache Unlock ===")
    res: dict[str, Any] = {"upstream_triton_attn_sm80_fp8_error": None, "shapes": []}

    # 1. Confirm upstream vLLM TRITON_ATTN behavior on SM80 FP8 KV
    try:
        from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

        try:
            TritonAttentionImpl(
                num_heads=32,
                head_size=128,
                scale=1.0 / math.sqrt(128),
                num_kv_heads=8,
                alibi_slopes=None,
                sliding_window=None,
                kv_cache_dtype="fp8",
            )
            res["upstream_triton_attn_sm80_fp8_error"] = "NO_ERROR (unexpectedly accepted)"
        except Exception as exc:
            res["upstream_triton_attn_sm80_fp8_error"] = f"{type(exc).__name__}: {exc}"
            print(f"  Upstream vLLM TRITON_ATTN fp8 on SM80 raised: {res['upstream_triton_attn_sm80_fp8_error']}")
    except Exception as exc:
        res["upstream_triton_attn_sm80_fp8_error"] = f"IMPORT_ERR: {exc}"

    # 2. Verify 256-code bit-exactness of fp8_e4m3fn_u8_to_bf16
    import triton
    import triton.language as tl

    @triton.jit
    def _decode_all_u8(src, dst):
        offs = tl.arange(0, 256)
        u = tl.load(src + offs)
        tl.store(dst + offs, fp8_e4m3fn_u8_to_bf16(u))

    u8_all = torch.arange(256, dtype=torch.uint8, device="cuda")
    bf16_out = torch.empty(256, dtype=torch.bfloat16, device="cuda")
    _decode_all_u8[(1,)](u8_all, bf16_out)
    ref_bf16 = u8_all.view(torch.float8_e4m3fn).to(torch.bfloat16)
    finite_mask = ~torch.isnan(ref_bf16)
    bit_exact_finite = bool(torch.equal(bf16_out[finite_mask].view(torch.uint16), ref_bf16[finite_mask].view(torch.uint16)))
    nan_exact = bool(torch.all(torch.isnan(bf16_out[~finite_mask])))
    res["fp8_u8_to_bf16_256_bit_exact"] = bit_exact_finite and nan_exact
    print(f"  fp8_e4m3fn_u8_to_bf16 256-code exact: {res['fp8_u8_to_bf16_256_bit_exact']}")

    # 3. Benchmark OOT Plugin BF16 vs SM80 FP8 KV across Qwen3-8B & Qwen3-30B-A3B decode shapes
    device = torch.device("cuda")
    block_size = 16
    h_q, d = 32, 128
    scale = 1.0 / math.sqrt(d)

    class _Layer:
        def __init__(self, s: float):
            self._k_scale = torch.tensor([s], dtype=torch.float32, device=device)
            self._v_scale = torch.tensor([s], dtype=torch.float32, device=device)

    configs = [
        ("qwen3_8b_b1_n2048", 8, 1, 2048),
        ("qwen3_8b_b1_n8192", 8, 1, 8192),
        ("qwen3_8b_b16_n2048", 8, 16, 2048),
        ("qwen3_8b_b32_n2048", 8, 32, 2048),
        ("qwen3_30b_a3b_b1_n2048", 4, 1, 2048),
        ("qwen3_30b_a3b_b1_n8192", 4, 1, 8192),
        ("qwen3_30b_a3b_b16_n2048", 4, 16, 2048),
        ("qwen3_30b_a3b_b32_n2048", 4, 32, 2048),
    ]
    for name, h_kv, b, seq_len in configs:
        torch.manual_seed(123)
        blks_per_seq = (seq_len + block_size - 1) // block_size
        num_blocks = b * blks_per_seq
        kv_bf16 = torch.randn((num_blocks, h_kv, block_size, 2 * d), dtype=torch.bfloat16, device=device) * 0.5
        k_max = kv_bf16[..., :d].abs().amax().item()
        v_max = kv_bf16[..., d:].abs().amax().item()
        ks = max(k_max / 448.0, 1e-6)
        vs = max(v_max / 448.0, 1e-6)
        kv_fp8 = torch.empty((num_blocks, h_kv, block_size, 2 * d), dtype=torch.uint8, device=device)
        kv_fp8[..., :d] = (kv_bf16[..., :d].float() / ks).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        kv_fp8[..., d:] = (kv_bf16[..., d:].float() / vs).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)

        q = torch.randn((b, h_q, d), dtype=torch.bfloat16, device=device) * 0.5
        out_bf16 = torch.empty_like(q)
        out_fp8 = torch.empty_like(q)
        bt = torch.arange(num_blocks, dtype=torch.int32, device=device).view(b, blks_per_seq)
        sl = torch.full((b,), seq_len, dtype=torch.int32, device=device)
        cu_q = torch.arange(b + 1, dtype=torch.int32, device=device)
        meta = TritonOpsLabV1Metadata(b, b, 1, seq_len, cu_q, sl, bt, True)

        impl_bf16 = TritonOpsLabV1AttentionImpl(h_q, d, scale, h_kv, kv_cache_dtype="auto")
        impl_fp8 = TritonOpsLabV1AttentionImpl(h_q, d, scale, h_kv, kv_cache_dtype="fp8")
        lay_bf16 = _Layer(1.0)
        lay_fp8 = _Layer(ks)
        lay_fp8._v_scale = torch.tensor([vs], dtype=torch.float32, device=device)

        impl_bf16.forward(lay_bf16, q, None, None, kv_bf16, meta, out_bf16)
        impl_fp8.forward(lay_fp8, q, None, None, kv_fp8, meta, out_fp8)
        cos = torch.nn.functional.cosine_similarity(out_bf16.float().reshape(-1), out_fp8.float().reshape(-1), dim=0).item()

        t_bf16_c = _bench_cuda(lambda: impl_bf16.forward(lay_bf16, q, None, None, kv_bf16, meta, out_bf16), flush_l2=True)
        t_fp8_c = _bench_cuda(lambda: impl_fp8.forward(lay_fp8, q, None, None, kv_fp8, meta, out_fp8), flush_l2=True)
        t_bf16_g = _bench_cuda(lambda: impl_bf16.forward(lay_bf16, q, None, None, kv_bf16, meta, out_bf16), cuda_graph=True)
        t_fp8_g = _bench_cuda(lambda: impl_fp8.forward(lay_fp8, q, None, None, kv_fp8, meta, out_fp8), cuda_graph=True)

        row = {
            "name": name,
            "h_kv": h_kv,
            "B": b,
            "N": seq_len,
            "kv_mb_bf16": round(kv_bf16.nbytes / 1e6, 2),
            "kv_mb_fp8": round(kv_fp8.nbytes / 1e6, 2),
            "cos_fp8_vs_bf16": round(cos, 6),
            "bf16_cold_ms": round(t_bf16_c, 4),
            "fp8_cold_ms": round(t_fp8_c, 4),
            "fp8_speedup_cold": round(t_bf16_c / t_fp8_c, 3),
            "bf16_graph_ms": round(t_bf16_g, 4),
            "fp8_graph_ms": round(t_fp8_g, 4),
            "fp8_speedup_graph": round(t_bf16_g / t_fp8_g, 3),
        }
        res["shapes"].append(row)
        print(
            f"  {name:24s} | KV {row['kv_mb_bf16']:6.1f}->{row['kv_mb_fp8']:5.1f}MB | "
            f"cos={row['cos_fp8_vs_bf16']:.5f} | Cold {t_bf16_c:.4f}->{t_fp8_c:.4f}ms ({row['fp8_speedup_cold']:.2f}x) | "
            f"Graph {t_bf16_g:.4f}->{t_fp8_g:.4f}ms ({row['fp8_speedup_graph']:.2f}x)"
        )
        gc.collect()
        torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
# Battle 2: Wave-Quantized Split-KV vs Upstream Fixed-16 vLLM unified_attention
# ---------------------------------------------------------------------------


def run_battle_2() -> dict[str, Any]:
    from triton_ops_lab.kernels.serving_attention import choose_decode_splits, gqa_paged_decode
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    print("\n=== BATTLE 2: Wave-Quantized Split-KV vs Upstream vLLM unified_attention (16-seg) ===")
    device = torch.device("cuda")
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    block_size = 16
    h_q, d = 32, 128
    scale = 1.0 / math.sqrt(d)
    rows: list[dict[str, Any]] = []

    cases = [
        # (h_kv, B, N)
        (4, 1, 2048),
        (4, 1, 8192),
        (4, 1, 16384),
        (4, 2, 4096),
        (4, 4, 4096),
        (4, 8, 2048),
        (4, 16, 2048),
        (4, 32, 2048),
        (8, 1, 2048),
        (8, 1, 8192),
        (8, 1, 16384),
        (8, 4, 4096),
        (8, 8, 2048),
        (8, 16, 2048),
        (8, 32, 2048),
    ]

    for h_kv, b, seq_len in cases:
        torch.manual_seed(99)
        blks_per_seq = (seq_len + block_size - 1) // block_size
        num_blocks = b * blks_per_seq
        k_cache = torch.randn((num_blocks, block_size, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
        v_cache = torch.randn((num_blocks, block_size, h_kv, d), dtype=torch.bfloat16, device=device) * 0.5
        q = torch.randn((b, h_q, d), dtype=torch.bfloat16, device=device) * 0.5
        bt = torch.arange(num_blocks, dtype=torch.int32, device=device).view(b, blks_per_seq)
        sl = torch.full((b,), seq_len, dtype=torch.int32, device=device)
        cu_q = torch.arange(b + 1, dtype=torch.int32, device=device)
        out_vllm16 = torch.empty_like(q)
        out_vllm64 = torch.empty_like(q)
        out_lab = torch.empty_like(q)

        # vLLM default TRITON_ATTN settings on SM80: seq_threshold_3D = 128 // h_kv, segments = 16
        seq_thresh_default = 128 // h_kv
        seg16_out = torch.empty((b, h_q, 16, d), dtype=torch.float32, device=device)
        seg16_max = torch.empty((b, h_q, 16), dtype=torch.float32, device=device)
        seg16_exp = torch.empty((b, h_q, 16), dtype=torch.float32, device=device)

        # PR #3A preview: adaptive 64/32 segments inside vLLM unified_attention when b * h_kv * 16 < sm_count * 2
        adapt_segs = 64 if (b * h_kv * 16 < sm_count * 2 and seq_len >= 2048) else (32 if b * h_kv * 16 < sm_count * 2 else 16)
        adapt_thresh = max(seq_thresh_default, (2 * sm_count) // h_kv)
        segA_out = torch.empty((b, h_q, adapt_segs, d), dtype=torch.float32, device=device)
        segA_max = torch.empty((b, h_q, adapt_segs), dtype=torch.float32, device=device)
        segA_exp = torch.empty((b, h_q, adapt_segs), dtype=torch.float32, device=device)

        k_descale = torch.ones((b, h_kv), dtype=torch.float32, device=device)
        v_descale = torch.ones((b, h_kv), dtype=torch.float32, device=device)

        def _call_vllm(out_buf, segs, thresh, so, sm, se):
            unified_attention(
                q=q,
                k=k_cache,
                v=v_cache,
                out=out_buf,
                cu_seqlens_q=cu_q,
                max_seqlen_q=1,
                seqused_k=sl,
                max_seqlen_k=seq_len,
                softmax_scale=scale,
                causal=True,
                window_size=(-1, -1),
                block_table=bt,
                softcap=0.0,
                q_descale=None,
                k_descale=k_descale,
                v_descale=v_descale,
                seq_threshold_3D=thresh,
                num_par_softmax_segments=segs,
                softmax_segm_output=so,
                softmax_segm_max=sm,
                softmax_segm_expsum=se,
            )

        _call_vllm(out_vllm16, 16, seq_thresh_default, seg16_out, seg16_max, seg16_exp)
        _call_vllm(out_vllm64, adapt_segs, adapt_thresh, segA_out, segA_max, segA_exp)
        gqa_paged_decode(q, k_cache, v_cache, bt, sl, scale=scale, split_kv="auto", out=out_lab)
        cos = torch.nn.functional.cosine_similarity(out_vllm16.float().reshape(-1), out_lab.float().reshape(-1), dim=0).item()

        t_v16_c = _bench_cuda(lambda: _call_vllm(out_vllm16, 16, seq_thresh_default, seg16_out, seg16_max, seg16_exp), flush_l2=True)
        t_vA_c = _bench_cuda(lambda: _call_vllm(out_vllm64, adapt_segs, adapt_thresh, segA_out, segA_max, segA_exp), flush_l2=True)
        t_lab_c = _bench_cuda(lambda: gqa_paged_decode(q, k_cache, v_cache, bt, sl, scale=scale, split_kv="auto", out=out_lab), flush_l2=True)

        t_v16_g = _bench_cuda(lambda: _call_vllm(out_vllm16, 16, seq_thresh_default, seg16_out, seg16_max, seg16_exp), cuda_graph=True)
        t_vA_g = _bench_cuda(lambda: _call_vllm(out_vllm64, adapt_segs, adapt_thresh, segA_out, segA_max, segA_exp), cuda_graph=True)
        t_lab_g = _bench_cuda(lambda: gqa_paged_decode(q, k_cache, v_cache, bt, sl, scale=scale, split_kv="auto", out=out_lab), cuda_graph=True)

        lab_splits = choose_decode_splits(b, h_kv, seq_len, block_size, sm_count, "auto")
        row = {
            "h_kv": h_kv,
            "B": b,
            "N": seq_len,
            "cos": round(cos, 6),
            "adapt_segs": adapt_segs,
            "lab_splits": lab_splits,
            "vllm16_cold_ms": round(t_v16_c, 4),
            "vllm_adapt_cold_ms": round(t_vA_c, 4),
            "lab_cold_ms": round(t_lab_c, 4),
            "adapt_vs_vllm16_cold": round(t_v16_c / t_vA_c, 3),
            "lab_vs_vllm16_cold": round(t_v16_c / t_lab_c, 3),
            "vllm16_graph_ms": round(t_v16_g, 4),
            "vllm_adapt_graph_ms": round(t_vA_g, 4),
            "lab_graph_ms": round(t_lab_g, 4),
            "adapt_vs_vllm16_graph": round(t_v16_g / t_vA_g, 3),
            "lab_vs_vllm16_graph": round(t_v16_g / t_lab_g, 3),
        }
        rows.append(row)
        print(
            f"  Hkv={h_kv} B={b:2d} N={seq_len:5d} | "
            f"Cold: v16={t_v16_c:.4f} adapt({adapt_segs})={t_vA_c:.4f}({row['adapt_vs_vllm16_cold']:.2f}x) "
            f"lab(s={lab_splits:2d})={t_lab_c:.4f}({row['lab_vs_vllm16_cold']:.2f}x) | "
            f"Graph: v16={t_v16_g:.4f} adapt={t_vA_g:.4f}({row['adapt_vs_vllm16_graph']:.2f}x) "
            f"lab={t_lab_g:.4f}({row['lab_vs_vllm16_graph']:.2f}x)"
        )
        gc.collect()
        torch.cuda.empty_cache()

    low_b_adapt = [r["adapt_vs_vllm16_graph"] for r in rows if r["B"] <= 8]
    low_b_lab = [r["lab_vs_vllm16_graph"] for r in rows if r["B"] <= 8]
    return {
        "cases": rows,
        "geomean_b_le_8_adapt_graph": round(math.prod(low_b_adapt) ** (1.0 / len(low_b_adapt)), 3),
        "geomean_b_le_8_lab_graph": round(math.prod(low_b_lab) ** (1.0 / len(low_b_lab)), 3),
    }


# ---------------------------------------------------------------------------
# Battle 3: A100 BF16 Sparse MoE (Qwen3-30B-A3B: E=128, K=8, N=768, H=2048)
# ---------------------------------------------------------------------------


def run_battle_3() -> dict[str, Any]:
    from triton_ops_lab.kernels.moe import fused_moe_ffn
    from vllm.model_executor.layers.fused_moe import override_config
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        fused_experts,
        has_configured_moe_config,
        try_get_optimal_moe_config,
    )

    print("\n=== BATTLE 3: A100 BF16 Sparse MoE (Qwen3-30B-A3B: E=128, K=8, N=768, H=2048) ===")
    device = torch.device("cuda")
    E, top_k, inter, H = 128, 8, 768, 2048
    torch.manual_seed(7)
    w1 = torch.randn((E, 2 * inter, H), dtype=torch.bfloat16, device=device) * 0.02
    w2 = torch.randn((E, H, inter), dtype=torch.bfloat16, device=device) * 0.02
    w1_lab = w1.transpose(1, 2).contiguous()
    w2_lab = w2.transpose(1, 2).contiguous()
    # Check whether upstream has a tuned A100 config for E=128, N=768
    has_cfg = bool(has_configured_moe_config(w2.shape, None, 1))
    default_cfg_m1 = try_get_optimal_moe_config(w1.shape, w2.shape, top_k, None, 1)
    print(f"  Upstream has tuned A100 config for E=128,N=768: {has_cfg} | default(M=1)={default_cfg_m1}")

    # Candidate configs for quick A100 sweep (previewing PR #1)
    sweep_candidates = [
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 8, "num_stages": 4},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4},
        {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 8, "num_stages": 4},
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4},
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 8, "num_stages": 4},
    ]

    rows: list[dict[str, Any]] = []
    tuned_map: dict[str, dict[str, int]] = {}
    for M in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
        x = torch.randn((M, H), dtype=torch.bfloat16, device=device)
        router_logits = torch.randn((M, E), dtype=torch.float32, device=device)
        probs = torch.softmax(router_logits, dim=-1)
        topk_w, topk_i = torch.topk(probs, top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.float32).contiguous()
        topk_i = topk_i.to(torch.int32).contiguous()

        out_vllm = fused_experts(x, w1, w2, topk_w, topk_i)
        out_lab = fused_moe_ffn(x, w1_lab, w2_lab, router_logits, top_k)
        cos = torch.nn.functional.cosine_similarity(out_vllm.float().reshape(-1), out_lab.float().reshape(-1), dim=0).item()

        t_vllm_c = _bench_cuda(lambda: fused_experts(x, w1, w2, topk_w, topk_i), flush_l2=True)
        t_lab_c = _bench_cuda(lambda: fused_moe_ffn(x, w1_lab, w2_lab, router_logits, top_k), flush_l2=True)
        t_vllm_g = _bench_cuda(lambda: fused_experts(x, w1, w2, topk_w, topk_i), cuda_graph=True)
        t_lab_g = _bench_cuda(lambda: fused_moe_ffn(x, w1_lab, w2_lab, router_logits, top_k), cuda_graph=True)

        # Quick tune preview for PR #1
        best_cfg = None
        best_t_g = float("inf")
        for cand in sweep_candidates:
            if M <= 8 and cand["BLOCK_SIZE_M"] > 16:
                continue
            try:
                with override_config(cand):
                    t_cand = _bench_cuda(lambda: fused_experts(x, w1, w2, topk_w, topk_i), warmup=4, iters=12, cuda_graph=True)
                if t_cand < best_t_g:
                    best_t_g = t_cand
                    best_cfg = cand
            except Exception:
                continue
        if best_cfg is not None:
            tuned_map[str(M)] = best_cfg
            with override_config(best_cfg):
                t_tuned_c = _bench_cuda(lambda: fused_experts(x, w1, w2, topk_w, topk_i), flush_l2=True)
                t_tuned_g = _bench_cuda(lambda: fused_experts(x, w1, w2, topk_w, topk_i), cuda_graph=True)
        else:
            t_tuned_c, t_tuned_g = t_vllm_c, t_vllm_g

        row = {
            "M": M,
            "cos": round(cos, 6),
            "vllm_default_cold_ms": round(t_vllm_c, 4),
            "vllm_tuned_cold_ms": round(t_tuned_c, 4),
            "lab_cold_ms": round(t_lab_c, 4),
            "vllm_default_graph_ms": round(t_vllm_g, 4),
            "vllm_tuned_graph_ms": round(t_tuned_g, 4),
            "lab_graph_ms": round(t_lab_g, 4),
            "tuned_vs_default_graph": round(t_vllm_g / t_tuned_g, 3),
            "lab_vs_default_graph": round(t_vllm_g / t_lab_g, 3),
            "lab_vs_tuned_graph": round(t_tuned_g / t_lab_g, 3),
            "best_cfg": best_cfg,
        }
        rows.append(row)
        print(
            f"  M={M:3d} cos={cos:.5f} | "
            f"Cold: def={t_vllm_c:.4f} tuned={t_tuned_c:.4f} lab={t_lab_c:.4f} | "
            f"Graph: def={t_vllm_g:.4f} tuned={t_tuned_g:.4f}({row['tuned_vs_default_graph']:.2f}x) "
            f"lab={t_lab_g:.4f}({row['lab_vs_default_graph']:.2f}x def / {row['lab_vs_tuned_graph']:.2f}x tuned)"
        )
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "upstream_has_a100_e128_n768_config": has_cfg,
        "upstream_default_cfg_m1": default_cfg_m1,
        "cases": rows,
        "tuned_config_preview": tuned_map,
    }


# ---------------------------------------------------------------------------
# Battle 4: Large-Vocab Sampling (V=151,936 & 256,000)
# ---------------------------------------------------------------------------


def run_battle_4() -> dict[str, Any]:
    from triton_ops_lab.kernels.sampling import fused_top_k_top_p_sample

    print("\n=== BATTLE 4: Large-Vocab Top-K/Top-P Sampling vs vLLM topk_topp_triton ===")
    try:
        from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton
    except Exception as exc:
        print(f"  vllm topk_topp_triton unavailable: {exc}")
        return {"error": str(exc)}

    device = torch.device("cuda")
    rows: list[dict[str, Any]] = []
    for V in [151936, 256000]:
        for B in [1, 4, 8, 32, 128]:
            torch.manual_seed(11)
            logits_bf16 = torch.randn((B, V), dtype=torch.bfloat16, device=device)
            logits_f32_src = logits_bf16.float()
            k_t = torch.full((B,), 20, dtype=torch.int32, device=device)
            p_t = torch.full((B,), 0.95, dtype=torch.float32, device=device)
            out_tok = torch.empty((B,), dtype=torch.int64, device=device)

            def _vllm_mask_only():
                buf = logits_f32_src.clone()
                return apply_top_k_top_p_triton(buf, k_t, p_t)

            def _vllm_full_sample():
                buf = (logits_bf16.float() * (1.0 / 0.6))
                masked = apply_top_k_top_p_triton(buf, k_t, p_t)
                probs = torch.softmax(masked, dim=-1)
                q_exp = torch.empty_like(probs).exponential_(1.0)
                return probs.div_(q_exp).argmax(dim=-1)

            def _lab_full_sample():
                return fused_top_k_top_p_sample(
                    logits_bf16,
                    top_k=20,
                    top_p=0.95,
                    temperature=0.6,
                    seed=42,
                    out=out_tok,
                )

            t_vmask_c = _bench_cuda(_vllm_mask_only, flush_l2=True)
            t_vfull_c = _bench_cuda(_vllm_full_sample, flush_l2=True)
            t_lab_c = _bench_cuda(_lab_full_sample, flush_l2=True)
            # Note: topk_topp_triton uses cooperative launch; test graph safety gracefully
            try:
                t_vfull_g = _bench_cuda(_vllm_full_sample, cuda_graph=True)
            except Exception:
                t_vfull_g = float("nan")
            t_lab_g = _bench_cuda(_lab_full_sample, cuda_graph=True)

            row = {
                "V": V,
                "B": B,
                "vllm_mask_cold_ms": round(t_vmask_c, 4),
                "vllm_full_cold_ms": round(t_vfull_c, 4),
                "lab_full_cold_ms": round(t_lab_c, 4),
                "lab_vs_vllm_full_cold": round(t_vfull_c / t_lab_c, 3),
                "vllm_full_graph_ms": None if math.isnan(t_vfull_g) else round(t_vfull_g, 4),
                "lab_full_graph_ms": round(t_lab_g, 4),
                "lab_vs_vllm_full_graph": None if math.isnan(t_vfull_g) else round(t_vfull_g / t_lab_g, 3),
            }
            rows.append(row)
            print(
                f"  V={V:6d} B={B:3d} | Cold: vllm_mask={t_vmask_c:.4f} vllm_full={t_vfull_c:.4f} "
                f"lab_full={t_lab_c:.4f} ({row['lab_vs_vllm_full_cold']:.2f}x) | "
                f"Graph: vllm={row['vllm_full_graph_ms']} lab={t_lab_g:.4f} ({row['lab_vs_vllm_full_graph']}x)"
            )
            gc.collect()
            torch.cuda.empty_cache()
    return {"cases": rows}


# ---------------------------------------------------------------------------
# Battle 5: Live End-to-End vLLM Serving Subprocess Showdown
# ---------------------------------------------------------------------------

_E2E_WORKER_CODE = r"""
import json, os, sys, time, torch
cfg = json.loads(sys.argv[1])
from vllm import LLM, SamplingParams

t0 = time.perf_counter()
llm_kwargs = dict(
    model=cfg["model"],
    dtype="bfloat16",
    kv_cache_dtype=cfg["kv_cache_dtype"],
    max_model_len=cfg["max_model_len"],
    gpu_memory_utilization=cfg["gpu_mem_util"],
    enforce_eager=cfg.get("enforce_eager", False),
    trust_remote_code=False,
)
if cfg.get("attention_backend"):
    llm_kwargs["attention_backend"] = cfg["attention_backend"]
if cfg.get("block_size"):
    llm_kwargs["block_size"] = cfg["block_size"]

llm = LLM(**llm_kwargs)
init_s = time.perf_counter() - t0

# Warmup
sp_warm = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
llm.generate(["Explain CUDA warp scheduling briefly."], sp_warm, use_tqdm=False)

results = {"init_s": round(init_s, 2), "batches": []}
sp_gen = SamplingParams(temperature=0.0, max_tokens=cfg["gen_tokens"], ignore_eos=True)
base_prompt = (
    "You are an expert GPU systems engineer writing high-performance Triton kernels for "
    "NVIDIA Ampere A100 GPUs. Explain in concrete technical detail how wave quantization, "
    "shared memory bank conflicts, tensor core HMMA pipelines, and PagedAttention KV cache "
    "compression interact during LLM decode: "
)
# Construct deterministic prompt ~prompt_len tokens using tokenizer
tok = llm.get_tokenizer()
ids = tok.encode(base_prompt)
while len(ids) < cfg["prompt_len"]:
    ids = ids + ids
ids = ids[: cfg["prompt_len"]]
prompt_text = tok.decode(ids, skip_special_tokens=True)

for b in cfg["batch_sizes"]:
    prompts = [f"[req {i}] " + prompt_text for i in range(b)]
    torch.cuda.synchronize()
    t_s = time.perf_counter()
    outs = llm.generate(prompts, sp_gen, use_tqdm=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_s
    total_out_toks = sum(len(o.outputs[0].token_ids) for o in outs)
    sample_text = outs[0].outputs[0].text[:140]
    results["batches"].append({
        "B": b,
        "elapsed_s": round(elapsed, 4),
        "out_tokens": total_out_toks,
        "out_tok_per_s": round(total_out_toks / elapsed, 2),
        "ms_per_step_approx": round((elapsed * 1000.0) / max(1, cfg["gen_tokens"]), 3),
        "sample_prefix": sample_text,
    })

results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
print("E2E_JSON:" + json.dumps(results))
"""


def _run_e2e_case(cfg: dict[str, Any]) -> dict[str, Any]:
    env = os.environ.copy()
    env.setdefault("VLLM_USE_V1", "1")
    proc = subprocess.run(
        [sys.executable, "-c", _E2E_WORKER_CODE, json.dumps(cfg)],
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
    )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("E2E_JSON:"):
            data = json.loads(line[len("E2E_JSON:") :])
            data["status"] = "ok"
            return data
    err_tail = (proc.stderr + "\n" + proc.stdout)[-1200:]
    return {"status": "error", "returncode": proc.returncode, "error_tail": err_tail}


def run_battle_5(*, include_30b: bool = True) -> dict[str, Any]:
    print("\n=== BATTLE 5: Live End-to-End vLLM Serving Showdown ===")
    runs = [
        {
            "label": "qwen3_8b_bf16_flash_attn",
            "model": "Qwen/Qwen3-8B",
            "attention_backend": "FLASH_ATTN",
            "kv_cache_dtype": "auto",
            "block_size": 16,
            "max_model_len": 2048,
            "gpu_mem_util": 0.85,
            "prompt_len": 512,
            "gen_tokens": 128,
            "batch_sizes": [1, 8, 32],
        },
        {
            "label": "qwen3_8b_bf16_triton_attn",
            "model": "Qwen/Qwen3-8B",
            "attention_backend": "TRITON_ATTN",
            "kv_cache_dtype": "auto",
            "block_size": 16,
            "max_model_len": 2048,
            "gpu_mem_util": 0.85,
            "prompt_len": 512,
            "gen_tokens": 128,
            "batch_sizes": [1, 8, 32],
        },
        {
            "label": "qwen3_8b_bf16_triton_ops_lab",
            "model": "Qwen/Qwen3-8B",
            "attention_backend": "TRITON_OPS_LAB",
            "kv_cache_dtype": "auto",
            "block_size": 16,
            "max_model_len": 2048,
            "gpu_mem_util": 0.85,
            "prompt_len": 512,
            "gen_tokens": 128,
            "batch_sizes": [1, 8, 32],
        },
        {
            "label": "qwen3_8b_fp8kv_triton_attn_expected_fail",
            "model": "Qwen/Qwen3-8B",
            "attention_backend": "TRITON_ATTN",
            "kv_cache_dtype": "fp8",
            "block_size": 16,
            "max_model_len": 2048,
            "gpu_mem_util": 0.85,
            "prompt_len": 512,
            "gen_tokens": 64,
            "batch_sizes": [1],
        },
        {
            "label": "qwen3_8b_fp8kv_triton_ops_lab",
            "model": "Qwen/Qwen3-8B",
            "attention_backend": "TRITON_OPS_LAB",
            "kv_cache_dtype": "fp8",
            "block_size": 16,
            "max_model_len": 2048,
            "gpu_mem_util": 0.85,
            "prompt_len": 512,
            "gen_tokens": 128,
            "batch_sizes": [1, 8, 32],
        },
    ]
    if include_30b:
        runs.extend(
            [
                {
                    "label": "qwen3_30b_a3b_bf16_triton_attn",
                    "model": "Qwen/Qwen3-30B-A3B",
                    "attention_backend": "TRITON_ATTN",
                    "kv_cache_dtype": "auto",
                    "block_size": 16,
                    "max_model_len": 2048,
                    "gpu_mem_util": 0.90,
                    "prompt_len": 512,
                    "gen_tokens": 128,
                    "batch_sizes": [1, 8, 32],
                },
                {
                    "label": "qwen3_30b_a3b_bf16_triton_ops_lab",
                    "model": "Qwen/Qwen3-30B-A3B",
                    "attention_backend": "TRITON_OPS_LAB",
                    "kv_cache_dtype": "auto",
                    "block_size": 16,
                    "max_model_len": 2048,
                    "gpu_mem_util": 0.90,
                    "prompt_len": 512,
                    "gen_tokens": 128,
                    "batch_sizes": [1, 8, 32],
                },
            ]
        )

    out: dict[str, Any] = {}
    for cfg in runs:
        label = cfg["label"]
        print(f"  Running E2E [{label}] ...")
        res = _run_e2e_case(cfg)
        out[label] = res
        if res["status"] == "ok":
            summary = ", ".join(f"B={b['B']}:{b['out_tok_per_s']}tok/s" for b in res["batches"])
            print(f"    OK (init={res['init_s']}s, vram={res['peak_vram_gb']}GB): {summary}")
        else:
            print(f"    FAILED (rc={res['returncode']}): {res['error_tail'][-260:].strip()}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 14 5-Battle A100 vLLM A/B Benchmark")
    parser.add_argument("--battles", default="1,2,3,4,5", help="Comma-separated battle IDs (1..5)")
    parser.add_argument("--skip-30b", action="store_true", help="Skip Qwen3-30B-A3B in Battle 5")
    parser.add_argument(
        "--out",
        default="local-data/downloads/phase14-a100-vllm-ab-summary.json",
        help="Output JSON path",
    )
    args = parser.parse_args()
    selected = {int(x.strip()) for x in args.battles.split(",") if x.strip()}

    report: dict[str, Any] = {"provenance": _provenance(), "battles": {}}
    print("Provenance:", json.dumps(report["provenance"], indent=2))

    if 1 in selected:
        report["battles"]["battle1_sm80_fp8_kv"] = run_battle_1()
    if 2 in selected:
        report["battles"]["battle2_split_kv"] = run_battle_2()
    if 3 in selected:
        report["battles"]["battle3_moe_a100"] = run_battle_3()
    if 4 in selected:
        report["battles"]["battle4_sampling"] = run_battle_4()
    if 5 in selected:
        report["battles"]["battle5_e2e_serving"] = run_battle_5(include_30b=not args.skip_30b)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved Phase 14 report to {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
