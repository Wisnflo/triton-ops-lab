"""Phase 12 Real Open-Source LLM Integration & Live A100 End-to-End Benchmark.

Evaluates triton_ops_lab on real pretrained HuggingFace CausalLM weights (default:
``Qwen/Qwen3-8B``, 36 layers, 8.2B params, V=151,936, QK-Norm + GQA + SwiGLU):

1. Numerical Logit Parity, Perplexity (PPL) & Real Autoregressive Text Generation
   across HF Eager BF16, Reversible ``patch_hf_model``, Native Triton BF16
   (36-layer C++ ``CubinSequence``), Paged 2x FP8 KV Cache, W8A16 (2x FP8 weights),
   and Marlin W4A16 (4x asymmetric group-128 INT4 weights).
2. Real ``V=151,936`` ``fused_linear_cross_entropy`` vs PyTorch ``F.cross_entropy``
   Peak VRAM & latency comparison (N=1024, N=2048).
3. Real E2E Prefill TTFT (N=512, 2048) & 128-Step Decode Throughput (TPOT, tok/s,
   Effective HBM GB/s, Peak VRAM) vs HF Eager SDPA and HF StaticCache + ``torch.compile``.
4. Real ``Qwen3-8B`` ``V=151,936`` Sampling (``fused_argmax_logits`` &
   ``fused_top_k_top_p_sample`` with Qwen3 default ``top_k=20, top_p=0.95, temp=0.6``).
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
    hf_fused_causal_lm_loss,
    patch_hf_model,
    unpatch_hf_model,
)
from triton_ops_lab.kernels.launch import device_profile
from triton_ops_lab.ops import fused_argmax_logits, fused_top_k_top_p_sample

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

# Self-contained technical/literary English+CS corpus (>2500 tokens when tokenized) for
# reproducible offline perplexity (PPL) and long-prompt prefill evaluation.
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
        "element and over 2.5 gigabytes including softmax intermediates. Chunking the hidden-to-vocab "
        "projection and online log-sum-exp reduction along the token dimension reduces peak "
        "activation memory by an order of magnitude while producing bit-identical loss values."
    ),
    (
        "At the host-device boundary, Python kernel launch overhead poses a secondary bottleneck "
        "for deep architectures containing dozens of transformer layers. A 36-layer decoder executes "
        "hundreds of small normalization, rotary embedding, split-KV reduction, and matrix-vector "
        "kernels per generated token. Dispatching each kernel through the Python interpreter adds "
        "milliseconds of CPU overhead per step unless mitigated by CUDA Graphs or a native C++ "
        "driver launcher that updates dynamic sequence length and position scalar arguments in place "
        "and submits the entire pre-compiled CUBIN sequence in a single native call. Combined with "
        "device-side top-k and top-p vocabulary sampling that avoids host-device synchronization "
        "within the autoregressive loop, the GPU remains continuously saturated across all decoding "
        "steps without pipeline bubbles."
    ),
    (
        "Quantization accuracy on pretrained weights depends strongly on granularity and zero-point "
        "representation. Per-column FP8 E4M3 quantization preserves nearly all floating-point "
        "dynamic range with negligible perplexity degradation while halving weight memory traffic. "
        "For 4-bit integer quantization, group-wise asymmetric scaling with group size 128 adapts "
        "to localized outlier channels within each output column far better than coarse per-channel "
        "symmetric scaling. Using Marlin-style IEEE floating-point bit-manipulation constants "
        "(0x6400 for FP16 and 0x4300 for BF16), packed 4-bit unsigned nibbles unpack directly into "
        "half-precision registers via bitwise logic and subtraction with zero integer-to-float "
        "conversion instructions, allowing tensor cores to run at full speed while keeping register "
        "usage low and spills strictly equal to zero."
    ),
    (
        "Paged key-value caches eliminate external memory fragmentation in production serving "
        "engines by partitioning each sequence's history into fixed-size physical blocks of 16, 32, "
        "or 64 tokens addressed through a compact indirection table. Pairing paged storage with "
        "per-head FP8 cache compression cuts long-context KV footprint in half even on Ampere sm_80 "
        "GPUs without native FP8 tensor core instructions by decoding uint8-backed FP8 bytes into "
        "BF16 or FP16 registers using branchless bit shifts and masks. As context lengths stretch "
        "into tens of thousands of tokens, split-KV parallelization distributes block ranges across "
        "streaming multiprocessors and merges partial attention accumulators via a deterministic "
        "log-sum-exp reduction without atomic contention."
    ),
]


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _gb(n_bytes: int | float) -> float:
    return round(float(n_bytes) / (1024.0**3), 3)


def _mb(n_bytes: int | float) -> float:
    return round(float(n_bytes) / (1024.0**2), 2)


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
        "mean_abs": round(float(diff.mean().item()), 5),
        "top1_match": int(t.argmax().item()) == int(r.argmax().item()),
        "top1_test": int(t.argmax().item()),
        "top1_ref": int(r.argmax().item()),
        "top5_overlap": len(top5_t & top5_r),
    }


def _build_token_sequence(tokenizer: Any, target_len: int, device: torch.device) -> torch.Tensor:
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


def _make_hf_static_cache(hf_model: Any, max_cache_len: int, device: torch.device, dtype: torch.dtype):
    from transformers import StaticCache

    for kwargs in (
        {"config": hf_model.config, "max_cache_len": max_cache_len},
        {
            "config": hf_model.config,
            "max_batch_size": 1,
            "max_cache_len": max_cache_len,
            "device": device,
            "dtype": dtype,
        },
        {
            "config": hf_model.config,
            "batch_size": 1,
            "max_cache_len": max_cache_len,
            "device": device,
            "dtype": dtype,
        },
    ):
        try:
            return StaticCache(**kwargs)
        except TypeError:
            continue
    raise RuntimeError("Unable to instantiate HuggingFace StaticCache with known signatures")


def _hf_prefill_and_decode_bench(
    hf_model: Any,
    prompt_ids: torch.Tensor,
    decode_steps: int,
    *,
    warmup: int = 1,
    repeats: int = 3,
) -> dict[str, Any]:
    """Time HF Eager (DynamicCache) Prefill TTFT and 128-step Decode TPOT cleanly."""
    from transformers import DynamicCache

    prefill_times: list[float] = []
    decode_times: list[float] = []
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for run_idx in range(warmup + repeats):
            cache = DynamicCache()
            _sync_cuda()
            t0 = time.perf_counter()
            out = hf_model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _sync_cuda()
            t1 = time.perf_counter()

            t2 = time.perf_counter()
            for _ in range(decode_steps):
                out = hf_model(input_ids=next_tok, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _sync_cuda()
            t3 = time.perf_counter()

            if run_idx >= warmup:
                prefill_times.append((t1 - t0) * 1e3)
                decode_times.append((t3 - t2) * 1e3)
            del cache, out

    ttft_ms = statistics.median(prefill_times)
    dec_ms = statistics.median(decode_times)
    tpot_ms = dec_ms / decode_steps
    peak_gb = _gb(torch.cuda.max_memory_allocated())
    return {
        "prompt_len": int(prompt_ids.shape[1]),
        "decode_steps": decode_steps,
        "ttft_ms": round(ttft_ms, 3),
        "decode_total_ms": round(dec_ms, 3),
        "tpot_ms": round(tpot_ms, 4),
        "decode_tok_s": round(1000.0 / tpot_ms, 2),
        "peak_vram_gb": peak_gb,
    }


def _hf_static_compile_decode_bench(
    hf_model: Any,
    prompt_ids: torch.Tensor,
    decode_steps: int,
    *,
    repeats: int = 3,
) -> dict[str, Any]:
    """Benchmark HF StaticCache + torch.compile(mode='reduce-overhead') single-token decode."""
    prompt_len = int(prompt_ids.shape[1])
    max_cache_len = prompt_len + decode_steps + 16
    device = prompt_ids.device
    dtype = next(hf_model.parameters()).dtype

    @torch.no_grad()
    def _decode_one(tok: torch.Tensor, cache_position: torch.Tensor, cache: Any) -> torch.Tensor:
        out = hf_model(
            input_ids=tok,
            cache_position=cache_position,
            past_key_values=cache,
            use_cache=True,
        )
        return out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    try:
        compiled_step = torch.compile(_decode_one, mode="reduce-overhead", fullgraph=False)
        decode_times: list[float] = []
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for run_idx in range(1 + repeats):
                cache = _make_hf_static_cache(hf_model, max_cache_len, device, dtype)
                pre_pos = torch.arange(prompt_len, device=device, dtype=torch.long)
                out = hf_model(
                    input_ids=prompt_ids,
                    cache_position=pre_pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                # Warm up graph capture on step 0 during warmup iteration
                _sync_cuda()
                t0 = time.perf_counter()
                pos_t = torch.tensor([prompt_len], device=device, dtype=torch.long)
                for step in range(decode_steps):
                    pos_t[0] = prompt_len + step
                    if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                        torch.compiler.cudagraph_mark_step_begin()
                    next_tok = compiled_step(next_tok, pos_t, cache).clone()
                _sync_cuda()
                t1 = time.perf_counter()
                if run_idx >= 1:
                    decode_times.append((t1 - t0) * 1e3)
                del cache, out
        dec_ms = statistics.median(decode_times)
        tpot_ms = dec_ms / decode_steps
        return {
            "status": "ok",
            "prompt_len": prompt_len,
            "decode_steps": decode_steps,
            "decode_total_ms": round(dec_ms, 3),
            "tpot_ms": round(tpot_ms, 4),
            "decode_tok_s": round(1000.0 / tpot_ms, 2),
            "peak_vram_gb": _gb(torch.cuda.max_memory_allocated()),
        }
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def _hf_greedy_generate(
    hf_model: Any,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    """Return (generated_token_ids, prefill_last_logits, step1_logits) from unmodified HF model."""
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
            cur_logits = out.logits[:, -1, :]
            if step == 0:
                step1_logits = cur_logits.detach().clone()
            next_tok = cur_logits.argmax(dim=-1, keepdim=True)
            gen.append(int(next_tok.item()))
    return gen, pre_logits, step1_logits


def _bench_fused_ce_vs_torch(
    hf_model: Any,
    seq_ids: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Compare PyTorch F.cross_entropy(lm_head(h)) vs triton fused_linear_cross_entropy on real Qwen3-8B."""
    with torch.no_grad():
        hidden = hf_model.model(input_ids=seq_ids, use_cache=False).last_hidden_state.detach().contiguous()
    lm_w = hf_model.lm_head.weight.detach()
    shift_h = hidden[:, :-1, :].reshape(-1, hidden.shape[-1]).contiguous()
    shift_y = seq_ids[:, 1:].reshape(-1).contiguous()

    # Warmup both
    with torch.no_grad():
        _ = F.cross_entropy(F.linear(shift_h, lm_w).float(), shift_y)
        _ = hf_fused_causal_lm_loss(hidden, lm_w, seq_ids, chunk_size=chunk_size, backend="triton")
    _sync_cuda()

    # Time & peak VRAM: PyTorch naive
    torch.cuda.empty_cache()
    base_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _sync_cuda()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits_ref = F.linear(shift_h, lm_w)
        loss_ref = F.cross_entropy(logits_ref.float(), shift_y)
    _sync_cuda()
    torch_ms = (time.perf_counter() - t0) * 1e3
    torch_extra_mb = _mb(torch.cuda.max_memory_allocated() - base_mem)
    ref_val = float(loss_ref.item())
    del logits_ref, loss_ref

    # Time & peak VRAM: Triton fused_linear_cross_entropy
    torch.cuda.empty_cache()
    base_mem2 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _sync_cuda()
    t0 = time.perf_counter()
    with torch.no_grad():
        loss_tri = hf_fused_causal_lm_loss(hidden, lm_w, seq_ids, chunk_size=chunk_size, backend="triton")
    _sync_cuda()
    tri_ms = (time.perf_counter() - t0) * 1e3
    tri_extra_mb = _mb(torch.cuda.max_memory_allocated() - base_mem2)
    tri_val = float(loss_tri.item())

    return {
        "seq_len": int(seq_ids.shape[1]),
        "vocab_size": int(lm_w.shape[0]),
        "torch_loss": round(ref_val, 6),
        "triton_loss": round(tri_val, 6),
        "loss_abs_err": round(abs(tri_val - ref_val), 6),
        "ppl": round(math.exp(min(ref_val, 20.0)), 4),
        "torch_ms": round(torch_ms, 3),
        "triton_ms": round(tri_ms, 3),
        "speedup_vs_torch": round(torch_ms / max(tri_ms, 1e-6), 3),
        "torch_peak_extra_mb": torch_extra_mb,
        "triton_peak_extra_mb": tri_extra_mb,
        "vram_saved_mb": round(torch_extra_mb - tri_extra_mb, 2),
        "vram_reduction_x": round(torch_extra_mb / max(tri_extra_mb, 0.1), 2),
    }


def _bench_real_sampling(real_logits: torch.Tensor) -> dict[str, Any]:
    """Benchmark Phase 11 V=151,936 sampling kernels on real Qwen3-8B logits."""
    results: dict[str, Any] = {}
    for bsz in (1, 8):
        logits = real_logits.expand(bsz, -1).contiguous()
        # Warmup
        for _ in range(5):
            _ = logits.argmax(dim=-1)
            _ = fused_argmax_logits(logits, backend="triton")
            _ = fused_top_k_top_p_sample(logits, top_k=20, top_p=0.95, temperature=0.6, backend="triton")
            _ = fused_top_k_top_p_sample(logits, top_k=20, top_p=0.95, temperature=0.6, backend="reference")
        _sync_cuda()

        iters = 40
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = logits.argmax(dim=-1)
        _sync_cuda()
        torch_arg_us = (time.perf_counter() - t0) * 1e6 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fused_argmax_logits(logits, backend="triton")
        _sync_cuda()
        tri_arg_us = (time.perf_counter() - t0) * 1e6 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fused_top_k_top_p_sample(logits, top_k=20, top_p=0.95, temperature=0.6, backend="reference")
        _sync_cuda()
        torch_samp_us = (time.perf_counter() - t0) * 1e6 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fused_top_k_top_p_sample(logits, top_k=20, top_p=0.95, temperature=0.6, backend="triton")
        _sync_cuda()
        tri_samp_us = (time.perf_counter() - t0) * 1e6 / iters

        results[f"b{bsz}_v{logits.shape[1]}"] = {
            "argmax_torch_us": round(torch_arg_us, 2),
            "argmax_triton_us": round(tri_arg_us, 2),
            "argmax_speedup": round(torch_arg_us / max(tri_arg_us, 1e-6), 2),
            "topkp_torch_us": round(torch_samp_us, 2),
            "topkp_triton_us": round(tri_samp_us, 2),
            "topkp_speedup": round(torch_samp_us / max(tri_samp_us, 1e-6), 2),
        }
    return results


def _bench_triton_engine_mode(
    engine: TritonCausalLMEngine,
    *,
    mode_name: str,
    tokenizer: Any,
    ref_prompts: dict[str, dict[str, Any]],
    seq_512: torch.Tensor,
    seq_1024: torch.Tensor,
    seq_2048: torch.Tensor,
    decode_steps: int,
    gen_tokens: int,
    hf_eager_512: dict[str, Any],
    hf_eager_2048: dict[str, Any],
    hf_compile_512: dict[str, Any],
    ref_ppl_1024: float,
    repeats: int = 3,
) -> dict[str, Any]:
    """Run full parity, PPL, text generation, and TTFT/TPOT timing for one engine configuration."""
    print(f"\n--- [Engine Mode: {mode_name}] weights={_gb(engine.model_weight_bytes()):.2f} GB ---")
    mode_res: dict[str, Any] = {
        "weight_mode": engine.weight_mode,
        "kv_cache_dtype": engine.kv_cache_dtype,
        "quant_lm_head": engine.quant_lm_head,
        "prefill_gemm": engine.prefill_gemm,
        "weight_vram_gb": _gb(engine.model_weight_bytes()),
    }

    # 1. Real Perplexity on N=1024 corpus via fused_linear_cross_entropy
    ppl_info = engine.compute_loss_and_ppl(seq_1024, chunk_size=256)
    mode_res["ppl_1024"] = {
        "loss": round(float(ppl_info["loss"]), 6),
        "ppl": round(float(ppl_info["ppl"]), 4),
        "delta_ppl_vs_bf16": round(float(ppl_info["ppl"]) - ref_ppl_1024, 4),
    }
    print(
        f"  PPL(1024): {mode_res['ppl_1024']['ppl']:.4f} "
        f"(delta={mode_res['ppl_1024']['delta_ppl_vs_bf16']:+.4f})"
    )

    # 2. Logit parity & 64-token real greedy generation on all real prompts
    prompt_evals: dict[str, Any] = {}
    for pname, pdata in ref_prompts.items():
        ids = pdata["input_ids"]
        cache = engine.make_cache(1, max_seq_len=ids.shape[1] + gen_tokens + 16)
        pre_logits, cache = engine.prefill(ids, kv_cache=cache, pos=0)
        next_tok = pre_logits[:, -1, :].argmax(dim=-1, keepdim=True)
        step1_logits = engine.decode_step(next_tok, cache, int(ids.shape[1]))

        # Full greedy generation
        full_ids, _ = engine.generate(
            ids,
            max_new_tokens=gen_tokens,
            temperature=0.0,
            stop_on_eos=False,
        )
        gen_ids = full_ids[0, ids.shape[1] :].tolist()
        ref_ids = pdata["ref_gen_ids"]
        exact_prefix = 0
        for a, b in zip(gen_ids, ref_ids, strict=False):
            if a == b:
                exact_prefix += 1
            else:
                break
        token_match_rate = sum(a == b for a, b in zip(gen_ids, ref_ids, strict=False)) / max(
            len(ref_ids), 1
        )
        text_preview = tokenizer.decode(gen_ids, skip_special_tokens=True)
        prompt_evals[pname] = {
            "prefill_logits": _logit_metrics(pre_logits[:, -1, :], pdata["ref_pre_logits"]),
            "step1_logits": _logit_metrics(step1_logits[:, -1, :], pdata["ref_step1_logits"]),
            "greedy_exact_prefix": exact_prefix,
            "greedy_token_match_rate": round(token_match_rate, 4),
            "generated_preview": text_preview[:260],
        }
    mode_res["prompt_parity"] = prompt_evals
    sys_p = prompt_evals["systems"]
    print(
        f"  Parity(systems): prefill_cos={sys_p['prefill_logits']['cosine_sim']:.5f} "
        f"top1={sys_p['prefill_logits']['top1_match']} | "
        f"step1_cos={sys_p['step1_logits']['cosine_sim']:.5f} | "
        f"greedy_prefix={sys_p['greedy_exact_prefix']}/{gen_tokens}"
    )

    # 3. E2E Prefill + 128-step Decode timing at N=512 and N=2048
    bench_by_len: dict[str, Any] = {}
    for label, seq, hf_base in (
        ("n512", seq_512, hf_eager_512),
        ("n2048", seq_2048, hf_eager_2048),
    ):
        max_len = int(seq.shape[1]) + decode_steps + 16
        cache = engine.make_cache(1, max_seq_len=max_len)
        # Warmup (compiles CubinSequence & warms Triton cache!)
        _, _ = engine.generate(
            seq, max_new_tokens=decode_steps + 1, temperature=0.0, stop_on_eos=False, kv_cache=cache
        )
        _sync_cuda()
        torch.cuda.reset_peak_memory_stats()

        ttfts: list[float] = []
        tpots: list[float] = []
        for _ in range(repeats):
            _, st = engine.generate(
                seq, max_new_tokens=decode_steps + 1, temperature=0.0, stop_on_eos=False, kv_cache=cache
            )
            ttfts.append(float(st["ttft_ms"]))
            tpots.append(float(st["tpot_ms"]))

        ttft_ms = statistics.median(ttfts)
        tpot_ms = statistics.median(tpots)
        tok_s = 1000.0 / max(tpot_ms, 1e-6)

        # Effective HBM read bytes per decode step: active weights (excluding embed_tokens) + KV cache read.
        kv_bytes_read = engine.cfg.kv_cache_bytes(
            1, int(seq.shape[1]) + decode_steps // 2, dtype_bytes=(1 if engine.kv_cache_dtype == "fp8" else 2)
        )
        active_w_bytes = engine.model_weight_bytes() - (
            engine.embed_tokens_w.numel() * engine.embed_tokens_w.element_size()
        )
        eff_bw_gbs = ((active_w_bytes + kv_bytes_read) / (tpot_ms * 1e-3)) / 1e9
        entry: dict[str, Any] = {
            "prompt_len": int(seq.shape[1]),
            "decode_steps": decode_steps,
            "ttft_ms": round(ttft_ms, 3),
            "tpot_ms": round(tpot_ms, 4),
            "decode_tok_s": round(tok_s, 2),
            "eff_hbm_gbs": round(eff_bw_gbs, 1),
            "pct_a100_sol": round(100.0 * eff_bw_gbs / A100_MEASURED_HBM_SOL_GBS, 1),
            "kv_cache_mb": _mb(cache.memory_bytes()),
            "peak_vram_gb": _gb(torch.cuda.max_memory_allocated()),
            "ttft_speedup_vs_hf_eager": round(hf_base["ttft_ms"] / max(ttft_ms, 1e-6), 3),
            "decode_speedup_vs_hf_eager": round(hf_base["tpot_ms"] / max(tpot_ms, 1e-6), 3),
        }
        if label == "n512" and hf_compile_512.get("status") == "ok":
            entry["decode_speedup_vs_hf_compile"] = round(
                hf_compile_512["tpot_ms"] / max(tpot_ms, 1e-6), 3
            )
        bench_by_len[label] = entry
        print(
            f"  [{label}] TTFT={ttft_ms:.2f}ms ({entry['ttft_speedup_vs_hf_eager']:.2f}x Eager) | "
            f"TPOT={tpot_ms:.3f}ms ({tok_s:.1f} tok/s, {entry['decode_speedup_vs_hf_eager']:.2f}x Eager"
            + (
                f", {entry['decode_speedup_vs_hf_compile']:.2f}x Compile"
                if "decode_speedup_vs_hf_compile" in entry
                else ""
            )
            + f") | BW={eff_bw_gbs:.1f} GB/s ({entry['pct_a100_sol']:.1f}% SOL) | KV={entry['kv_cache_mb']:.1f}MB"
        )
        del cache

    mode_res["benchmarks"] = bench_by_len
    return mode_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 12 Real LLM Integration Benchmark")
    parser.add_argument("--model-path", default="/content/models/Qwen3-8B", help="Local dir or HF repo ID")
    parser.add_argument("--decode-steps", type=int, default=128)
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tag", default="a100-qwen3-8b")
    parser.add_argument("--output-dir", default="/content/triton-phase12-real-llm-evidence")
    parser.add_argument("--skip-compile-baseline", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.output_dir) / f"{ts}-{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    prof = device_profile(device)

    print(f"[Phase 12] Loading tokenizer & model from: {args.model_path}")
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    ).eval()
    _sync_cuda()
    load_s = time.perf_counter() - t_load0
    hf_param_bytes = sum(p.numel() * p.element_size() for p in hf_model.parameters())
    print(
        f"[Phase 12] Loaded {args.model_path} in {load_s:.1f}s | "
        f"params={_gb(hf_param_bytes):.2f} GB | GPU={torch.cuda.get_device_name(0)}"
    )

    seq_512 = _build_token_sequence(tokenizer, 512, device)
    seq_1024 = _build_token_sequence(tokenizer, 1024, device)
    seq_2048 = _build_token_sequence(tokenizer, 2048, device)

    # ------------------------------------------------------------------
    # 1. Reference HuggingFace Eager BF16 baselines + real text outputs
    # ------------------------------------------------------------------
    print("\n=== [1/5] HuggingFace Eager BF16 Baselines & Reference Generations ===")
    ref_prompts: dict[str, dict[str, Any]] = {}
    ref_text_previews: dict[str, str] = {}
    for pname, ptext in REAL_PROMPTS.items():
        ids = _format_prompt(tokenizer, ptext).to(device)
        gen_ids, pre_logits, step1_logits = _hf_greedy_generate(hf_model, ids, args.gen_tokens)
        ref_prompts[pname] = {
            "input_ids": ids,
            "ref_gen_ids": gen_ids,
            "ref_pre_logits": pre_logits,
            "ref_step1_logits": step1_logits,
        }
        ref_text_previews[pname] = tokenizer.decode(gen_ids, skip_special_tokens=True)[:260]
        print(f"  [HF Ref {pname}] prompt_toks={ids.shape[1]} -> {ref_text_previews[pname][:120]!r}")

    hf_eager_512 = _hf_prefill_and_decode_bench(
        hf_model, seq_512, args.decode_steps, warmup=1, repeats=args.repeats
    )
    hf_eager_2048 = _hf_prefill_and_decode_bench(
        hf_model, seq_2048, args.decode_steps, warmup=1, repeats=args.repeats
    )
    print(
        f"  HF Eager n512 : TTFT={hf_eager_512['ttft_ms']:.2f}ms | "
        f"TPOT={hf_eager_512['tpot_ms']:.3f}ms ({hf_eager_512['decode_tok_s']:.1f} tok/s)"
    )
    print(
        f"  HF Eager n2048: TTFT={hf_eager_2048['ttft_ms']:.2f}ms | "
        f"TPOT={hf_eager_2048['tpot_ms']:.3f}ms ({hf_eager_2048['decode_tok_s']:.1f} tok/s)"
    )

    # ------------------------------------------------------------------
    # 2. Real V=151,936 Fused Linear+CE vs PyTorch F.cross_entropy & Sampling
    # ------------------------------------------------------------------
    print("\n=== [2/5] Real Qwen3-8B Fused Linear+CE (V=151,936) & Vocab Sampling ===")
    ce_1024 = _bench_fused_ce_vs_torch(hf_model, seq_1024, chunk_size=256)
    ce_2048 = _bench_fused_ce_vs_torch(hf_model, seq_2048, chunk_size=256)
    print(
        f"  CE(1024): ppl={ce_1024['ppl']:.4f}, err={ce_1024['loss_abs_err']:.6f}, "
        f"speedup={ce_1024['speedup_vs_torch']:.2f}x, VRAM saved={ce_1024['vram_saved_mb']:.1f} MB "
        f"({ce_1024['vram_reduction_x']:.2f}x)"
    )
    print(
        f"  CE(2048): ppl={ce_2048['ppl']:.4f}, err={ce_2048['loss_abs_err']:.6f}, "
        f"speedup={ce_2048['speedup_vs_torch']:.2f}x, VRAM saved={ce_2048['vram_saved_mb']:.1f} MB "
        f"({ce_2048['vram_reduction_x']:.2f}x)"
    )
    sampling_bench = _bench_real_sampling(ref_prompts["systems"]["ref_pre_logits"])
    print(f"  Sampling(V=151,936): {json.dumps(sampling_bench)}")

    # ------------------------------------------------------------------
    # 3. Reversible 1-line In-Place HuggingFace Patch (patch_hf_model)
    # ------------------------------------------------------------------
    print("\n=== [3/5] Reversible In-Place patch_hf_model(hf_model) ===")
    patch_info = patch_hf_model(hf_model, backend="triton")
    pat_gen_ids, pat_pre_logits, pat_step1_logits = _hf_greedy_generate(
        hf_model, ref_prompts["systems"]["input_ids"], args.gen_tokens
    )
    pat_exact = sum(
        a == b for a, b in zip(pat_gen_ids, ref_prompts["systems"]["ref_gen_ids"], strict=False)
    ) / max(args.gen_tokens, 1)
    hf_patched_512 = _hf_prefill_and_decode_bench(
        hf_model, seq_512, args.decode_steps, warmup=1, repeats=args.repeats
    )
    unpatch_info = unpatch_hf_model(hf_model)
    patch_summary = {
        "patched_count": patch_info["patched_count"],
        "patched_norms": len(patch_info["patched_norms"]),
        "patched_mlps": len(patch_info["patched_mlps"]),
        "patched_attentions": len(patch_info["patched_attentions"]),
        "restored_count": unpatch_info["restored_count"],
        "prefill_logits": _logit_metrics(pat_pre_logits, ref_prompts["systems"]["ref_pre_logits"]),
        "step1_logits": _logit_metrics(pat_step1_logits, ref_prompts["systems"]["ref_step1_logits"]),
        "greedy_token_match_rate": round(pat_exact, 4),
        "n512": hf_patched_512,
        "ttft_speedup_vs_hf_eager": round(
            hf_eager_512["ttft_ms"] / max(hf_patched_512["ttft_ms"], 1e-6), 3
        ),
        "decode_speedup_vs_hf_eager": round(
            hf_eager_512["tpot_ms"] / max(hf_patched_512["tpot_ms"], 1e-6), 3
        ),
    }
    print(
        f"  Patched {patch_summary['patched_count']} modules "
        f"(norms={patch_summary['patched_norms']}, mlps={patch_summary['patched_mlps']}, "
        f"attns={patch_summary['patched_attentions']}) | "
        f"cos={patch_summary['prefill_logits']['cosine_sim']:.6f} | "
        f"greedy_match={pat_exact:.3f} | n512 TTFT={hf_patched_512['ttft_ms']:.2f}ms "
        f"({patch_summary['ttft_speedup_vs_hf_eager']:.2f}x) "
        f"TPOT={hf_patched_512['tpot_ms']:.3f}ms ({patch_summary['decode_speedup_vs_hf_eager']:.2f}x)"
    )

    # ------------------------------------------------------------------
    # 4. HF StaticCache + torch.compile(mode="reduce-overhead") Baseline
    # ------------------------------------------------------------------
    print("\n=== [4/5] HF StaticCache + torch.compile(mode='reduce-overhead') ===")
    if args.skip_compile_baseline:
        hf_compile_512: dict[str, Any] = {"status": "skipped"}
    else:
        hf_compile_512 = _hf_static_compile_decode_bench(
            hf_model, seq_512, args.decode_steps, repeats=args.repeats
        )
    print(f"  HF StaticCache+compile n512: {json.dumps(hf_compile_512)}")

    # Move HF reference model to CPU to give each Triton engine clean, isolated GPU VRAM readings!
    hf_model_cpu = hf_model.to("cpu")
    del hf_model
    _clear_cuda()

    # ------------------------------------------------------------------
    # 5. Full-Stack Native TritonCausalLMEngine Modes (All Real Qwen3-8B Weights!)
    # ------------------------------------------------------------------
    print("\n=== [5/5] Full-Stack TritonCausalLMEngine Modes (36-Layer C++ CubinSequence) ===")
    engine_modes: dict[str, Any] = {}
    mode_specs = [
        ("triton_native_bf16", {"weight_mode": "native", "kv_cache_dtype": "auto", "prefill_gemm": "triton"}),
        ("triton_native_bf16_cublas_prefill", {"weight_mode": "native", "kv_cache_dtype": "auto", "prefill_gemm": "cublas"}),
        ("triton_native_paged_fp8_kv", {"weight_mode": "native", "kv_cache_dtype": "fp8", "prefill_gemm": "cublas"}),
        ("triton_w8a16_fp8", {"weight_mode": "w8a16", "quant_lm_head": False, "kv_cache_dtype": "auto", "prefill_gemm": "cublas"}),
        ("triton_w4a16_marlin", {"weight_mode": "w4a16", "quant_lm_head": False, "group_size": 128, "symmetric_w4": False, "kv_cache_dtype": "auto", "prefill_gemm": "triton"}),
        ("triton_w4a16_marlin_qlm", {"weight_mode": "w4a16", "quant_lm_head": True, "group_size": 128, "symmetric_w4": False, "kv_cache_dtype": "auto", "prefill_gemm": "triton"}),
        ("triton_w4a16_marlin_g64_qlm", {"weight_mode": "w4a16", "quant_lm_head": True, "group_size": 64, "symmetric_w4": False, "kv_cache_dtype": "auto", "prefill_gemm": "triton"}),
    ]
    for mname, mkwargs in mode_specs:
        _clear_cuda()
        eng = TritonCausalLMEngine.from_hf_pretrained(
            hf_model_cpu,
            max_seq_len=2560,
            device=device,
            dtype=torch.bfloat16,
            **mkwargs,
        )
        engine_modes[mname] = _bench_triton_engine_mode(
            eng,
            mode_name=mname,
            tokenizer=tokenizer,
            ref_prompts=ref_prompts,
            seq_512=seq_512,
            seq_1024=seq_1024,
            seq_2048=seq_2048,
            decode_steps=args.decode_steps,
            gen_tokens=args.gen_tokens,
            hf_eager_512=hf_eager_512,
            hf_eager_2048=hf_eager_2048,
            hf_compile_512=hf_compile_512,
            ref_ppl_1024=float(ce_1024["ppl"]),
            repeats=args.repeats,
        )
        del eng
        _clear_cuda()

    summary = {
        "phase": "phase12-real-llm-integration",
        "tag": args.tag,
        "model_path": args.model_path,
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
        "hf_model_params_gb": _gb(hf_param_bytes),
        "hf_ref_text_previews": ref_text_previews,
        "hf_eager_n512": hf_eager_512,
        "hf_eager_n2048": hf_eager_2048,
        "hf_static_compile_n512": hf_compile_512,
        "hf_in_place_patch": patch_summary,
        "fused_linear_ce_v151936": {"n1024": ce_1024, "n2048": ce_2048},
        "real_vocab_sampling_v151936": sampling_bench,
        "triton_engine_modes": engine_modes,
    }

    out_path = out_dir / "phase12-real-llm-summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"\n[Phase 12] Complete summary written to: {out_path}")


if __name__ == "__main__":
    main()
