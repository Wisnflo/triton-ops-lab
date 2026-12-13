"""Phase 13 Frontier Real-LLM Integration & Live A100-80GB Benchmark.

Part A (Qwen3-8B, 8.2B dense, 36 layers):
  1. Single-call C++ CubinSequence with 2x Paged FP8 KV Cache (native BF16 + AWQ INT4)
  2. Official pre-calibrated ``Qwen/Qwen3-8B-AWQ`` loaded natively via zero-loss
     AutoAWQ-GEMM -> Marlin W4A16 (proving near-lossless PPL vs Phase 12 RTN INT4
     and Cold-L2 Marlin W4A16 throughput).

Part B (Qwen/Qwen3-30B-A3B, 30.5B total / 3.3B active Sparse MoE, 48 layers, 128 experts, Top-8):
  1. Unmodified HuggingFace ``Qwen3MoeForCausalLM`` Eager BF16 baseline (logits, PPL, text, TTFT, TPOT).
  2. ``TritonMoECausalLMEngine`` Native BF16 with ALL 48 layers captured in ONE ``torch.cuda.CUDAGraph``
     (zero-sort M=1 MoE GEMM, zero D2H sync, zero atomics).
  3. ``TritonMoECausalLMEngine`` W8A16 FP8 + 2x Paged FP8 KV (~29.5 GB VRAM vs 56.9 GB BF16),
     100% CUDA-Graph captured across all 48 layers.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import torch
import torch.nn.functional as F

from triton_ops_lab.artifacts import environment
from triton_ops_lab.integrations import (
    TritonCausalLMEngine,
    TritonMoECausalLMEngine,
    hf_fused_causal_lm_loss,
)
from triton_ops_lab.kernels.launch import device_profile

A100_MEASURED_HBM_SOL_GBS = 1718.98

REAL_PROMPTS: dict[str, str] = {
    "systems": (
        "Explain how FlashAttention reduces HBM memory traffic on an NVIDIA A100 GPU "
        "in three concise bullet points."
    ),
    "coding": (
        "Write a clean Python function that computes the longest increasing subsequence "
        "length in O(n log n) time using bisect."
    ),
    "chinese": (
        "请用三条简洁的要点解释为什么大语言模型在 Decode 阶段主要是显存带宽受限（Memory-Bound），"
        "而在 Prefill 阶段主要是计算受限（Compute-Bound）。"
    ),
}

PPL_CORPUS_PARAGRAPHS: list[str] = [
    (
        "Modern transformer language models spend the vast majority of autoregressive decoding "
        "time moving weight matrices and key-value caches across high-bandwidth memory rather than "
        "performing arithmetic on tensor cores. On an NVIDIA A100-SXM4-80GB graphics processor "
        "with approximately 1.72 terabytes per second of sustained HBM2e bandwidth and 312 "
        "teraflops of dense BF16 matrix throughput, the arithmetic intensity ridge point exceeds "
        "180 floating-point operations per byte. A batch-size-one decoding step processes a single "
        "token per matrix multiplication, achieving an arithmetic intensity near one FLOP per byte "
        "for BF16 weights. Consequently, decoding latency scales linearly with total bytes read "
        "from HBM: shrinking linear weights via W8A16 FP8 or W4A16 INT4 group quantization directly "
        "multiplies achievable token throughput, provided on-the-fly dequantization avoids scalar "
        "conversion bottlenecks and register spills."
    ),
    (
        "During prompt prefill, hundreds or thousands of input tokens are processed in parallel, "
        "raising GEMM arithmetic intensity well above the hardware ridge point and shifting the "
        "bottleneck to tensor core pipeline utilization, shared memory double-buffering, and "
        "attention memory hierarchy efficiency. Grouped-query attention amortizes key and value "
        "loads across multiple query heads within a single warp group, while fused rotary position "
        "embeddings and per-head RMS normalization eliminate intermediate round-trips to global "
        "memory. When evaluating cross-entropy loss over large modern vocabularies such as Qwen3 "
        "with 151,936 tokens or Gemma-3 with 256,000 tokens, naive materialization of float32 "
        "logits across a 2,048-token sequence consumes over 1.24 gigabytes for a single batch "
        "element and over 2.5 gigabytes including softmax intermediates."
    ),
    (
        "Sparse Mixture-of-Experts architectures decouple total parameter capacity from per-token "
        "compute and memory bandwidth by routing each token to only a small subset of specialized "
        "feed-forward experts. In Qwen3-30B-A3B, each of the 48 decoder layers hosts 128 fine-grained "
        "experts while activating only 8 experts per token, reducing active weight reads per step from "
        "over 30 billion parameters to roughly 3.3 billion. Realizing this theoretical speedup in "
        "practice requires eliminating Python per-expert dispatch loops and host-device synchronization "
        "barriers so all 48 sparse MoE layers execute inside a single CUDA Graph replay."
    ),
    (
        "Activation-aware weight quantization calibrates per-channel scaling factors against salient "
        "activation distributions so 4-bit integer group quantization preserves nearly full-precision "
        "perplexity without requiring retraining. Repacking pre-calibrated AutoAWQ checkpoints into "
        "coalesced Marlin layouts enables zero-I2F register unpacking directly into tensor core operands "
        "while cutting dense 8B model memory footprints by more than threefold."
    ),
    (
        "Paged key-value caches eliminate external memory fragmentation in production serving "
        "engines by partitioning each sequence's history into fixed-size physical blocks of 16, 32, "
        "or 64 tokens addressed through a compact indirection table. Pairing paged storage with "
        "per-head FP8 cache compression cuts long-context KV footprint in half even on Ampere sm_80 "
        "GPUs without native FP8 tensor core instructions by decoding uint8-backed FP8 bytes into "
        "BF16 or FP16 registers using branchless bit shifts and masks."
    ),
]


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _clear() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _gb(n: int | float) -> float:
    return round(float(n) / (1024.0**3), 3)


def _mb(n: int | float) -> float:
    return round(float(n) / (1024.0**2), 2)


def _logit_metrics(test_logits: torch.Tensor, ref_logits: torch.Tensor) -> dict[str, Any]:
    t = test_logits.float().reshape(-1)
    r = ref_logits.float().reshape(-1)
    cos = float(F.cosine_similarity(t.unsqueeze(0), r.unsqueeze(0), dim=-1).item())
    diff = (t - r).abs()
    top5_t = set(torch.topk(t, 5).indices.tolist())
    top5_r = set(torch.topk(r, 5).indices.tolist())
    return {
        "cosine_sim": round(cos, 6),
        "max_abs": round(float(diff.max().item()), 5),
        "top1_match": int(t.argmax().item()) == int(r.argmax().item()),
        "top5_overlap": len(top5_t & top5_r),
    }


def _build_token_seq(tokenizer: Any, target_len: int, device: torch.device) -> torch.Tensor:
    text = "\n\n".join(PPL_CORPUS_PARAGRAPHS * 6)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=True).input_ids
    while ids.shape[1] < target_len:
        ids = torch.cat([ids, ids], dim=1)
    return ids[:, :target_len].to(device=device, dtype=torch.long).contiguous()


def _format_prompt(tokenizer: Any, prompt: str) -> torch.Tensor:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": prompt}]
        try:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tokenizer(text, return_tensors="pt").input_ids
    return tokenizer(prompt, return_tensors="pt").input_ids


def _hf_greedy_generate(
    hf_model: Any, input_ids: torch.Tensor, max_new_tokens: int
) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    from transformers import DynamicCache

    cache = DynamicCache()
    gen: list[int] = []
    with torch.no_grad():
        out = hf_model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        pre_logits = out.logits[:, -1, :].detach().clone()
        next_tok = pre_logits.argmax(dim=-1, keepdim=True)
        gen.append(int(next_tok.item()))
        step1_logits = pre_logits
        for step in range(max_new_tokens - 1):
            out = hf_model(input_ids=next_tok, past_key_values=cache, use_cache=True)
            cur = out.logits[:, -1, :]
            if step == 0:
                step1_logits = cur.detach().clone()
            next_tok = cur.argmax(dim=-1, keepdim=True)
            gen.append(int(next_tok.item()))
    del cache
    return gen, pre_logits, step1_logits


def _hf_timing_bench(
    hf_model: Any, prompt_ids: torch.Tensor, decode_steps: int, *, warmup: int = 1, repeats: int = 2
) -> dict[str, Any]:
    from transformers import DynamicCache

    ttfts: list[float] = []
    decs: list[float] = []
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for r in range(warmup + repeats):
            cache = DynamicCache()
            _sync()
            t0 = time.perf_counter()
            out = hf_model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _sync()
            t1 = time.perf_counter()
            t2 = time.perf_counter()
            for _ in range(decode_steps):
                out = hf_model(input_ids=next_tok, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _sync()
            t3 = time.perf_counter()
            if r >= warmup:
                ttfts.append((t1 - t0) * 1e3)
                decs.append((t3 - t2) * 1e3)
            del cache, out
    ttft = statistics.median(ttfts)
    dec = statistics.median(decs)
    tpot = dec / decode_steps
    return {
        "prompt_len": int(prompt_ids.shape[1]),
        "decode_steps": decode_steps,
        "ttft_ms": round(ttft, 3),
        "tpot_ms": round(tpot, 4),
        "decode_tok_s": round(1000.0 / tpot, 2),
        "peak_vram_gb": _gb(torch.cuda.max_memory_allocated()),
    }


def _eval_dense_engine(
    engine: TritonCausalLMEngine,
    *,
    name: str,
    tokenizer: Any,
    ref_prompts: dict[str, dict[str, Any]],
    seq_512: torch.Tensor,
    seq_1024: torch.Tensor,
    seq_2048: torch.Tensor,
    ref_ppl: float,
    decode_steps: int,
    gen_tokens: int,
    repeats: int,
) -> dict[str, Any]:
    print(f"\n--- [Part A: {name}] weights={_gb(engine.model_weight_bytes()):.2f} GB kv={engine.kv_cache_dtype} ---")
    ppl_info = engine.compute_loss_and_ppl(seq_1024, chunk_size=256)
    ppl_res = {
        "loss": round(float(ppl_info["loss"]), 6),
        "ppl": round(float(ppl_info["ppl"]), 4),
        "delta_ppl_vs_bf16": round(float(ppl_info["ppl"]) - ref_ppl, 4),
    }
    print(f"  PPL(1024): {ppl_res['ppl']:.4f} (delta={ppl_res['delta_ppl_vs_bf16']:+.4f})")

    prompt_evals: dict[str, Any] = {}
    for pname, pd in ref_prompts.items():
        ids = pd["input_ids"]
        cache = engine.make_cache(1, max_seq_len=ids.shape[1] + gen_tokens + 16)
        pre_l, cache = engine.prefill(ids, kv_cache=cache, pos=0)
        tok = pre_l[:, -1, :].argmax(dim=-1, keepdim=True)
        s1_l = engine.decode_step(tok, cache, int(ids.shape[1]))
        full_ids, _ = engine.generate(ids, max_new_tokens=gen_tokens, temperature=0.0, stop_on_eos=False)
        gen_ids = full_ids[0, ids.shape[1] :].tolist()
        ref_ids = pd["ref_gen_ids"]
        exact_prefix = 0
        for a, b in zip(gen_ids, ref_ids, strict=False):
            if a == b:
                exact_prefix += 1
            else:
                break
        prompt_evals[pname] = {
            "prefill_logits": _logit_metrics(pre_l[:, -1, :], pd["ref_pre_logits"]),
            "step1_logits": _logit_metrics(s1_l[:, -1, :], pd["ref_step1_logits"]),
            "greedy_exact_prefix": exact_prefix,
            "generated_preview": tokenizer.decode(gen_ids, skip_special_tokens=True)[:220],
        }
    p_sys = prompt_evals["systems"]
    print(
        f"  Parity(systems): pre_cos={p_sys['prefill_logits']['cosine_sim']:.5f} "
        f"step1_cos={p_sys['step1_logits']['cosine_sim']:.5f} "
        f"exact_prefix={p_sys['greedy_exact_prefix']}/{gen_tokens}"
    )

    benches: dict[str, Any] = {}
    for label, seq in (("n512", seq_512), ("n2048", seq_2048)):
        cache = engine.make_cache(1, max_seq_len=int(seq.shape[1]) + decode_steps + 16)
        _, _ = engine.generate(
            seq, max_new_tokens=decode_steps + 1, temperature=0.0, stop_on_eos=False, kv_cache=cache
        )
        _sync()
        torch.cuda.reset_peak_memory_stats()
        ttfts, tpots = [], []
        for _ in range(repeats):
            _, st = engine.generate(
                seq, max_new_tokens=decode_steps + 1, temperature=0.0, stop_on_eos=False, kv_cache=cache
            )
            ttfts.append(float(st["ttft_ms"]))
            tpots.append(float(st["tpot_ms"]))
        ttft_ms = statistics.median(ttfts)
        tpot_ms = statistics.median(tpots)
        tok_s = 1000.0 / max(tpot_ms, 1e-6)
        kv_bytes = engine.cfg.kv_cache_bytes(
            1, int(seq.shape[1]) + decode_steps // 2, dtype_bytes=(1 if engine.kv_cache_dtype == "fp8" else 2)
        )
        active_w = engine.model_weight_bytes() - (
            engine.embed_tokens_w.numel() * engine.embed_tokens_w.element_size()
        )
        eff_bw = ((active_w + kv_bytes) / (tpot_ms * 1e-3)) / 1e9
        benches[label] = {
            "ttft_ms": round(ttft_ms, 3),
            "tpot_ms": round(tpot_ms, 4),
            "decode_tok_s": round(tok_s, 2),
            "eff_hbm_gbs": round(eff_bw, 1),
            "pct_a100_sol": round(100.0 * eff_bw / A100_MEASURED_HBM_SOL_GBS, 1),
            "kv_cache_mb": _mb(cache.memory_bytes()),
            "peak_vram_gb": _gb(torch.cuda.max_memory_allocated()),
        }
        print(
            f"  [{label}] TTFT={ttft_ms:.2f}ms | TPOT={tpot_ms:.3f}ms ({tok_s:.1f} tok/s) | "
            f"BW={eff_bw:.1f} GB/s ({benches[label]['pct_a100_sol']:.1f}% SOL) | KV={benches[label]['kv_cache_mb']:.1f}MB"
        )
        del cache

    return {
        "weight_mode": engine.weight_mode,
        "kv_cache_dtype": engine.kv_cache_dtype,
        "quant_lm_head": engine.quant_lm_head,
        "weight_vram_gb": _gb(engine.model_weight_bytes()),
        "ppl_1024": ppl_res,
        "prompt_parity": prompt_evals,
        "benchmarks": benches,
    }


def _eval_moe_engine(
    engine: TritonMoECausalLMEngine,
    *,
    name: str,
    tokenizer: Any,
    ref_prompts: dict[str, dict[str, Any]],
    seq_512: torch.Tensor,
    seq_1024: torch.Tensor,
    ref_ppl: float,
    hf_eager_512: dict[str, Any],
    decode_steps: int,
    gen_tokens: int,
    repeats: int,
) -> dict[str, Any]:
    print(f"\n--- [Part B MoE: {name}] weights={_gb(engine.model_weight_bytes()):.2f} GB kv={engine.kv_cache_dtype} ---")
    ppl_info = engine.compute_loss_and_ppl(seq_1024, chunk_size=256)
    ppl_res = {
        "loss": round(float(ppl_info["loss"]), 6),
        "ppl": round(float(ppl_info["ppl"]), 4),
        "delta_ppl_vs_bf16": round(float(ppl_info["ppl"]) - ref_ppl, 4),
    }
    print(f"  MoE PPL(1024): {ppl_res['ppl']:.4f} (delta={ppl_res['delta_ppl_vs_bf16']:+.4f})")

    # Reusable cache for parity & CUDA graph capture (saves allocating duplicate 48-layer caches!)
    max_cap = max(int(seq_512.shape[1]) + decode_steps + 16, 1024)
    cache = engine.make_cache(1, max_seq_len=max_cap)

    # Warm up CUDA graph capture once before measuring exact parity & timing!
    print("  Capturing 48-layer full-model CUDA Graph...", flush=True)
    t_cap0 = time.perf_counter()
    _, _ = engine.generate(
        seq_512, max_new_tokens=4, temperature=0.0, stop_on_eos=False, kv_cache=cache, use_cuda_graph=True
    )
    _sync()
    print(f"  48-layer CUDA Graph captured in {time.perf_counter()-t_cap0:.2f}s!", flush=True)

    prompt_evals: dict[str, Any] = {}
    for pname, pd in ref_prompts.items():
        ids = pd["input_ids"]
        pre_l, cache = engine.prefill(ids, kv_cache=cache, pos=0)
        tok = pre_l[:, -1, :].argmax(dim=-1, keepdim=True)
        s1_l = engine.decode_step(tok, cache, int(ids.shape[1]), use_cuda_graph=True).clone()
        full_ids, _ = engine.generate(
            ids, max_new_tokens=gen_tokens, temperature=0.0, stop_on_eos=False, kv_cache=cache, use_cuda_graph=True
        )
        gen_ids = full_ids[0, ids.shape[1] :].tolist()
        ref_ids = pd["ref_gen_ids"]
        exact_prefix = 0
        for a, b in zip(gen_ids, ref_ids, strict=False):
            if a == b:
                exact_prefix += 1
            else:
                break
        prompt_evals[pname] = {
            "prefill_logits": _logit_metrics(pre_l[:, -1, :], pd["ref_pre_logits"]),
            "step1_logits": _logit_metrics(s1_l[:, -1, :], pd["ref_step1_logits"]),
            "greedy_exact_prefix": exact_prefix,
            "generated_preview": tokenizer.decode(gen_ids, skip_special_tokens=True)[:240],
        }
    for pname in ("systems", "coding", "chinese"):
        pe = prompt_evals[pname]
        print(
            f"  MoE Parity({pname:7s}): pre_cos={pe['prefill_logits']['cosine_sim']:.5f} "
            f"step1_cos={pe['step1_logits']['cosine_sim']:.5f} exact={pe['greedy_exact_prefix']}/{gen_tokens}"
        )

    # Benchmark n512 Prefill + 128-step CUDA-Graph Decode!
    torch.cuda.reset_peak_memory_stats()
    ttfts, tpots = [], []
    for _ in range(repeats):
        _, st = engine.generate(
            seq_512,
            max_new_tokens=decode_steps + 1,
            temperature=0.0,
            stop_on_eos=False,
            kv_cache=cache,
            use_cuda_graph=True,
        )
        ttfts.append(float(st["ttft_ms"]))
        tpots.append(float(st["tpot_ms"]))
    ttft_ms = statistics.median(ttfts)
    tpot_ms = statistics.median(tpots)
    tok_s = 1000.0 / max(tpot_ms, 1e-6)
    active_bytes = engine.active_decode_bytes_per_token(int(seq_512.shape[1]) + decode_steps // 2)
    eff_bw = (active_bytes / (tpot_ms * 1e-3)) / 1e9
    bench_512 = {
        "prompt_len": int(seq_512.shape[1]),
        "decode_steps": decode_steps,
        "ttft_ms": round(ttft_ms, 3),
        "tpot_ms": round(tpot_ms, 4),
        "decode_tok_s": round(tok_s, 2),
        "active_decode_gb_per_tok": _gb(active_bytes),
        "eff_hbm_gbs": round(eff_bw, 1),
        "pct_a100_sol": round(100.0 * eff_bw / A100_MEASURED_HBM_SOL_GBS, 1),
        "kv_cache_mb": _mb(cache.memory_bytes()),
        "peak_vram_gb": _gb(torch.cuda.max_memory_allocated()),
        "ttft_speedup_vs_hf_eager": round(hf_eager_512["ttft_ms"] / max(ttft_ms, 1e-6), 3),
        "decode_speedup_vs_hf_eager": round(hf_eager_512["tpot_ms"] / max(tpot_ms, 1e-6), 3),
    }
    print(
        f"  [MoE n512 CUDA Graph] TTFT={ttft_ms:.2f}ms ({bench_512['ttft_speedup_vs_hf_eager']:.2f}x Eager) | "
        f"TPOT={tpot_ms:.3f}ms ({tok_s:.1f} tok/s, {bench_512['decode_speedup_vs_hf_eager']:.2f}x Eager) | "
        f"ActiveBW={eff_bw:.1f} GB/s ({bench_512['pct_a100_sol']:.1f}% SOL) | PeakVRAM={bench_512['peak_vram_gb']:.2f} GB"
    )
    del cache
    return {
        "weight_mode": engine.weight_mode,
        "kv_cache_dtype": engine.kv_cache_dtype,
        "weight_vram_gb": _gb(engine.model_weight_bytes()),
        "ppl_1024": ppl_res,
        "prompt_parity": prompt_evals,
        "n512_cudagraph": bench_512,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 13 Frontier AWQ + Paged-FP8 C++ + Real 30.5B MoE Bench")
    parser.add_argument("--qwen8b-path", default="/content/models/Qwen3-8B")
    parser.add_argument("--qwen8b-awq-path", default="/content/models/Qwen3-8B-AWQ")
    parser.add_argument("--qwen30b-moe-path", default="/content/models/Qwen3-30B-A3B")
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tag", default="a100-phase13-frontier")
    parser.add_argument("--output-dir", default="/content/triton-phase13-frontier-evidence")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.output_dir) / f"{ts}-{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    prof = device_profile(device)

    # ======================================================================
    # PART A: Qwen3-8B C++ Paged FP8 KV + Official Pre-Calibrated Qwen3-8B-AWQ
    # ======================================================================
    print("\n================ PART A: Qwen3-8B Paged-FP8 C++ & Official AWQ ================")
    tok8 = AutoTokenizer.from_pretrained(args.qwen8b_path)
    seq8_512 = _build_token_seq(tok8, 512, device)
    seq8_1024 = _build_token_seq(tok8, 1024, device)
    seq8_2048 = _build_token_seq(tok8, 2048, device)

    hf8 = AutoModelForCausalLM.from_pretrained(
        args.qwen8b_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
    ).eval()
    ref8_prompts: dict[str, dict[str, Any]] = {}
    for pname, ptext in REAL_PROMPTS.items():
        ids = _format_prompt(tok8, ptext).to(device)
        g_ids, pre_l, s1_l = _hf_greedy_generate(hf8, ids, args.gen_tokens)
        ref8_prompts[pname] = {
            "input_ids": ids,
            "ref_gen_ids": g_ids,
            "ref_pre_logits": pre_l,
            "ref_step1_logits": s1_l,
        }
    with torch.no_grad():
        h8_1024 = hf8.model(input_ids=seq8_1024, use_cache=False).last_hidden_state.detach()
        ref8_loss = float(
            hf_fused_causal_lm_loss(h8_1024, hf8.lm_head.weight.detach(), seq8_1024, chunk_size=256).item()
        )
        ref8_ppl = math.exp(min(ref8_loss, 20.0))
    print(f"[Part A Ref] Qwen3-8B BF16 PPL(1024) = {ref8_ppl:.4f}")

    # Move HF 8B to CPU so GPU VRAM readings are 100% isolated
    hf8_cpu = hf8.to("cpu")
    del hf8, h8_1024
    _clear()

    part_a_results: dict[str, Any] = {"ref_bf16_ppl_1024": round(ref8_ppl, 4)}

    # A1: Native BF16 + 36-Layer C++ CubinSequence Paged 2x FP8 KV Cache!
    eng_p8 = TritonCausalLMEngine.from_hf_pretrained(
        hf8_cpu, max_seq_len=2560, weight_mode="native", kv_cache_dtype="fp8", prefill_gemm="cublas",
        device=device, dtype=torch.bfloat16,
    )
    part_a_results["qwen3_8b_native_paged_fp8_cpp"] = _eval_dense_engine(
        eng_p8,
        name="qwen3_8b_native_paged_fp8_cpp",
        tokenizer=tok8,
        ref_prompts=ref8_prompts,
        seq_512=seq8_512,
        seq_1024=seq8_1024,
        seq_2048=seq8_2048,
        ref_ppl=ref8_ppl,
        decode_steps=args.decode_steps,
        gen_tokens=args.gen_tokens,
        repeats=args.repeats,
    )
    del eng_p8, hf8_cpu
    _clear()

    # A2: Official Pre-Calibrated Qwen/Qwen3-8B-AWQ -> Marlin W4A16 (Static KV, Paged FP8 KV, & QLM)!
    for aname, akw in (
        ("qwen3_8b_awq_marlin_static_kv", {"kv_cache_dtype": "auto", "quant_lm_head": False}),
        ("qwen3_8b_awq_marlin_paged_fp8_kv", {"kv_cache_dtype": "fp8", "quant_lm_head": False}),
        ("qwen3_8b_awq_marlin_qlm", {"kv_cache_dtype": "auto", "quant_lm_head": True}),
    ):
        _clear()
        eng_awq = TritonCausalLMEngine.from_awq_pretrained(
            args.qwen8b_awq_path, max_seq_len=2560, device=device, dtype=torch.bfloat16, **akw
        )
        part_a_results[aname] = _eval_dense_engine(
            eng_awq,
            name=aname,
            tokenizer=tok8,
            ref_prompts=ref8_prompts,
            seq_512=seq8_512,
            seq_1024=seq8_1024,
            seq_2048=seq8_2048,
            ref_ppl=ref8_ppl,
            decode_steps=args.decode_steps,
            gen_tokens=args.gen_tokens,
            repeats=args.repeats,
        )
        del eng_awq
        _clear()

    del ref8_prompts, seq8_512, seq8_1024, seq8_2048
    _clear()

    # ======================================================================
    # PART B: Real 30.5B 128-Expert Sparse MoE (Qwen/Qwen3-30B-A3B, 48 layers!)
    # ======================================================================
    print("\n================ PART B: Qwen/Qwen3-30B-A3B (30.5B / 3.3B Active, 48L, 128E Top-8) ================")
    tok30 = AutoTokenizer.from_pretrained(args.qwen30b_moe_path)
    seq30_512 = _build_token_seq(tok30, 512, device)
    seq30_1024 = _build_token_seq(tok30, 1024, device)

    t_l0 = time.perf_counter()
    hf_moe = AutoModelForCausalLM.from_pretrained(
        args.qwen30b_moe_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}
    ).eval()
    _sync()
    moe_param_gb = _gb(sum(p.numel() * p.element_size() for p in hf_moe.parameters()))
    print(f"[Part B] Loaded HF Qwen3-30B-A3B in {time.perf_counter()-t_l0:.1f}s | params={moe_param_gb:.2f} GB")

    ref30_prompts: dict[str, dict[str, Any]] = {}
    ref30_previews: dict[str, str] = {}
    for pname, ptext in REAL_PROMPTS.items():
        ids = _format_prompt(tok30, ptext).to(device)
        g_ids, pre_l, s1_l = _hf_greedy_generate(hf_moe, ids, args.gen_tokens)
        ref30_prompts[pname] = {
            "input_ids": ids,
            "ref_gen_ids": g_ids,
            "ref_pre_logits": pre_l,
            "ref_step1_logits": s1_l,
        }
        ref30_previews[pname] = tokenizer_decode = tok30.decode(g_ids, skip_special_tokens=True)[:240]
        print(f"  [HF 30B-A3B Ref {pname}] {tokenizer_decode[:110]!r}")

    with torch.no_grad():
        h30_1024 = hf_moe.model(input_ids=seq30_1024, use_cache=False).last_hidden_state.detach()
        ref30_loss = float(
            hf_fused_causal_lm_loss(h30_1024, hf_moe.lm_head.weight.detach(), seq30_1024, chunk_size=256).item()
        )
        ref30_ppl = math.exp(min(ref30_loss, 20.0))
    print(f"[Part B Ref] Qwen3-30B-A3B BF16 PPL(1024) = {ref30_ppl:.4f}")

    # Benchmark HF Eager MoE on n512 + 32 decode steps (HF loops 48*8 experts in Python so 32 steps is already ~3-5s!)
    hf30_eager_512 = _hf_timing_bench(hf_moe, seq30_512, decode_steps=32, warmup=1, repeats=2)
    print(
        f"  [HF Eager 30B-A3B n512] TTFT={hf30_eager_512['ttft_ms']:.2f}ms | "
        f"TPOT={hf30_eager_512['tpot_ms']:.3f}ms ({hf30_eager_512['decode_tok_s']:.2f} tok/s) | "
        f"PeakVRAM={hf30_eager_512['peak_vram_gb']:.2f} GB"
    )

    # Free 57 GB HF MoE from GPU completely before loading TritonMoECausalLMEngine!
    del hf_moe, h30_1024
    _clear()

    part_b_results: dict[str, Any] = {
        "model_params_gb": moe_param_gb,
        "ref_bf16_ppl_1024": round(ref30_ppl, 4),
        "hf_ref_text_previews": ref30_previews,
        "hf_eager_n512": hf30_eager_512,
    }

    # M1: Native BF16 TritonMoECausalLMEngine (48L, 128E Top-8, 100% single CUDA Graph!)
    t_s0 = time.perf_counter()
    eng_moe_bf16 = TritonMoECausalLMEngine.from_safetensors_dir(
        args.qwen30b_moe_path,
        max_seq_len=1024,
        weight_mode="native",
        kv_cache_dtype="auto",
        prefill_gemm="cublas",
        device=device,
        dtype=torch.bfloat16,
    )
    print(f"[Part B] Streamed TritonMoE BF16 from safetensors in {time.perf_counter()-t_s0:.1f}s")
    part_b_results["triton_moe_native_bf16_cudagraph"] = _eval_moe_engine(
        eng_moe_bf16,
        name="triton_moe_native_bf16_cudagraph",
        tokenizer=tok30,
        ref_prompts=ref30_prompts,
        seq_512=seq30_512,
        seq_1024=seq30_1024,
        ref_ppl=ref30_ppl,
        hf_eager_512=hf30_eager_512,
        decode_steps=args.decode_steps,
        gen_tokens=args.gen_tokens,
        repeats=args.repeats,
    )
    del eng_moe_bf16
    _clear()

    # M2: W8A16 FP8 + 2x Paged FP8 KV TritonMoECausalLMEngine (~29.5 GB VRAM vs 56.9 GB BF16, 100% CUDA Graph!)
    t_s1 = time.perf_counter()
    eng_moe_w8 = TritonMoECausalLMEngine.from_safetensors_dir(
        args.qwen30b_moe_path,
        max_seq_len=1024,
        weight_mode="w8a16",
        kv_cache_dtype="fp8",
        prefill_gemm="cublas",
        device=device,
        dtype=torch.bfloat16,
    )
    print(f"[Part B] Streamed+quantized TritonMoE W8A16 FP8 in {time.perf_counter()-t_s1:.1f}s")
    part_b_results["triton_moe_w8a16_fp8_cudagraph"] = _eval_moe_engine(
        eng_moe_w8,
        name="triton_moe_w8a16_fp8_cudagraph",
        tokenizer=tok30,
        ref_prompts=ref30_prompts,
        seq_512=seq30_512,
        seq_1024=seq30_1024,
        ref_ppl=ref30_ppl,
        hf_eager_512=hf30_eager_512,
        decode_steps=args.decode_steps,
        gen_tokens=args.gen_tokens,
        repeats=args.repeats,
    )
    del eng_moe_w8
    _clear()

    summary = {
        "phase": "phase13-frontier-awq-pagedfp8-moe",
        "tag": args.tag,
        "environment": environment(),
        "device_profile": {
            "sm_count": prof.sm_count,
            "capability": list(prof.capability),
            "max_smem_optin": prof.max_smem_optin,
            "l2_cache_bytes": prof.l2_cache_bytes,
            "has_large_smem": prof.has_large_smem,
            "is_datacenter_high_bw": prof.is_datacenter_high_bw,
            "supports_native_fp8": prof.supports_native_fp8,
        },
        "part_a_qwen3_8b_awq_and_paged_fp8_cpp": part_a_results,
        "part_b_qwen3_30b_a3b_sparse_moe": part_b_results,
    }
    out_path = out_dir / "phase13-frontier-summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"\n[Phase 13] Complete summary written to: {out_path}")


if __name__ == "__main__":
    main()
