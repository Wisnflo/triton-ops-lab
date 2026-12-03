"""Phase 5 End-to-End LLM Prefill TTFT, Decode TPOT & Peak VRAM Ablation Benchmark.

Supports single-GPU NVIDIA L4 / A10 benchmarking of real LLM architectures:
- GQA presets: ``qwen2.5-0.5b``, ``llama3-1b``, ``qwen2.5-1.5b``, ``llama3-3b``, ``tiny-gqa-smoke``
- DeepSeek-MLA presets: ``deepseek-mla-lite``, ``tiny-mla-smoke``

Always verifies numerical parity against the PyTorch baseline before timing,
separates CUDA Event and CUDA Graph Decode TPOT protocols cleanly, reports
Prefill TTFT, Decode TPOT (ms/token), KV-cache footprint, peak allocated VRAM,
and optionally benchmarks C++ CUBIN Launcher decode attention on Linux CUDA.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import time
from typing import Any


def _preset_specs() -> dict[str, dict[str, Any]]:
    """Pure-Python preset metadata for --dry-run without importing torch."""
    return {
        "tiny-gqa-smoke": dict(
            kind="gqa",
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            intermediate_size=256,
            num_hidden_layers=2,
        ),
        "qwen2.5-0.5b": dict(
            kind="gqa",
            hidden_size=896,
            num_attention_heads=14,
            num_key_value_heads=2,
            head_dim=64,
            intermediate_size=4864,
            num_hidden_layers=24,
        ),
        "llama3-1b": dict(
            kind="gqa",
            hidden_size=2048,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=64,
            intermediate_size=8192,
            num_hidden_layers=16,
        ),
        "qwen2.5-1.5b": dict(
            kind="gqa",
            hidden_size=1536,
            num_attention_heads=12,
            num_key_value_heads=2,
            head_dim=128,
            intermediate_size=8960,
            num_hidden_layers=28,
        ),
        "llama3-3b": dict(
            kind="gqa",
            hidden_size=3072,
            num_attention_heads=24,
            num_key_value_heads=8,
            head_dim=128,
            intermediate_size=8192,
            num_hidden_layers=28,
        ),
        "tiny-mla-smoke": dict(
            kind="mla",
            hidden_size=128,
            num_attention_heads=4,
            kv_lora_rank=64,
            qk_rope_head_dim=32,
            intermediate_size=256,
            num_hidden_layers=2,
        ),
        "deepseek-mla-lite": dict(
            kind="mla",
            hidden_size=1024,
            num_attention_heads=16,
            kv_lora_rank=128,
            qk_rope_head_dim=64,
            intermediate_size=2816,
            num_hidden_layers=12,
        ),
    }


def build_dry_run_plan(
    preset: str,
    *,
    batch_size: int,
    prompt_len: int,
    decode_steps: int,
    dtype: str,
    layers: int | None = None,
) -> dict[str, Any]:
    specs = _preset_specs()
    if preset not in specs:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(specs)}")
    spec = dict(specs[preset])
    if layers is not None:
        spec["num_hidden_layers"] = int(layers)
    total_seq = prompt_len + decode_steps
    dtype_bytes = 2 if dtype in {"float16", "bfloat16"} else 4
    if spec["kind"] == "gqa":
        kv_bytes = (
            2
            * spec["num_hidden_layers"]
            * batch_size
            * spec["num_key_value_heads"]
            * total_seq
            * spec["head_dim"]
            * dtype_bytes
        )
        mha_kv_bytes = (
            2
            * spec["num_hidden_layers"]
            * batch_size
            * spec["num_attention_heads"]
            * total_seq
            * spec["head_dim"]
            * dtype_bytes
        )
    else:
        kv_bytes = (
            spec["num_hidden_layers"]
            * batch_size
            * total_seq
            * (spec["kv_lora_rank"] + spec["qk_rope_head_dim"])
            * dtype_bytes
        )
        head_dim = spec["hidden_size"] // spec["num_attention_heads"]
        mha_kv_bytes = (
            2
            * spec["num_hidden_layers"]
            * batch_size
            * spec["num_attention_heads"]
            * total_seq
            * head_dim
            * dtype_bytes
        )

    return {
        "phase": "Phase 5 E2E",
        "dry_run": True,
        "preset": preset,
        "architecture": spec,
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "dtype": dtype,
        "kv_cache_mb": round(kv_bytes / (1024**2), 3),
        "equivalent_mha_kv_cache_mb": round(mha_kv_bytes / (1024**2), 3),
        "kv_compression_ratio": round(mha_kv_bytes / kv_bytes, 2) if kv_bytes > 0 else 1.0,
    }


def _time_cuda_event(fn, *, warmup: int, repeats: int) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return float(statistics.median(samples))


def _time_cuda_graph(fn, *, warmup: int, repeats: int) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return float(statistics.median(samples))


def _time_cpu_wall(fn, *, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def _bench_cpp_decode_attn(cfg, *, batch_size: int, seq_kv: int, dtype) -> dict[str, Any]:
    """Optional single-layer GQA decode attention A/B: C++ CUBIN Launcher vs Python CompiledKernel."""
    import torch

    from triton_ops_lab.integrations import prepare_gqa_decode_cpp
    from triton_ops_lab.kernels.cpp_launcher import CppLauncherUnavailable, is_available
    from triton_ops_lab.ops import prepare_gqa_attention

    if not is_available():
        return {"available": False}
    q = torch.randn((batch_size, cfg.num_attention_heads, 1, cfg.head_dim), device="cuda", dtype=dtype)
    k = torch.randn((batch_size, cfg.num_key_value_heads, seq_kv, cfg.head_dim), device="cuda", dtype=dtype)
    v = torch.randn((batch_size, cfg.num_key_value_heads, seq_kv, cfg.head_dim), device="cuda", dtype=dtype)
    try:
        py_fn = prepare_gqa_attention(q, k, v, causal=False)
        cpp_fn = prepare_gqa_decode_cpp(q, k, v, causal=False)
    except CppLauncherUnavailable as exc:
        return {"available": False, "reason": str(exc)}
    max_abs = float((cpp_fn() - py_fn()).abs().max().item())
    py_us = _time_cuda_event(py_fn, warmup=5, repeats=20) * 1000.0
    cpp_us = _time_cuda_event(cpp_fn, warmup=5, repeats=20) * 1000.0
    return {
        "available": True,
        "python_us": round(py_us, 3),
        "cpp_us": round(cpp_us, 3),
        "speedup_cpp_vs_python": round(py_us / cpp_us, 4) if cpp_us > 0 else None,
        "max_abs": round(max_abs, 6),
    }


def run_preset_benchmark(
    preset: str,
    *,
    device: str,
    dtype_name: str,
    batch_size: int,
    prompt_len: int,
    decode_steps: int,
    layers: int | None,
    warmup: int,
    repeats: int,
    include_cuda_graph: bool,
) -> dict[str, Any]:
    import torch

    from triton_ops_lab.artifacts import environment
    from triton_ops_lab.integrations import (
        DEEPSEEK_MLA_PRESETS,
        GQA_PRESETS,
        DeepSeekMLALM,
        GQALM,
    )

    torch.manual_seed(0)
    dtype = getattr(torch, dtype_name)
    total_seq = prompt_len + decode_steps
    is_cuda = device == "cuda"
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available")

    if preset in GQA_PRESETS:
        cfg = replace(
            GQA_PRESETS[preset],
            max_seq_len=max(total_seq, GQA_PRESETS[preset].max_seq_len),
            num_hidden_layers=layers or GQA_PRESETS[preset].num_hidden_layers,
        )
        model = GQALM(cfg).to(device=device, dtype=dtype).eval()
        kind = "gqa"
    elif preset in DEEPSEEK_MLA_PRESETS:
        cfg = replace(
            DEEPSEEK_MLA_PRESETS[preset],
            max_seq_len=max(total_seq, DEEPSEEK_MLA_PRESETS[preset].max_seq_len),
            num_hidden_layers=layers or DEEPSEEK_MLA_PRESETS[preset].num_hidden_layers,
        )
        model = DeepSeekMLALM(cfg).to(device=device, dtype=dtype).eval()
        kind = "mla"
    else:
        raise ValueError(f"Unknown preset: {preset!r}")

    prompt = torch.randn((batch_size, prompt_len, cfg.hidden_size), device=device, dtype=dtype)
    decode_tokens = [
        torch.randn((batch_size, 1, cfg.hidden_size), device=device, dtype=dtype)
        for _ in range(decode_steps)
    ]

    # 1. Pre-timing numerical parity check (prefill + first decode step).
    alt_backend = "triton" if is_cuda else "reference"
    cache_ref = model.make_cache(batch_size, device=device, dtype=dtype)
    cache_alt = model.make_cache(batch_size, device=device, dtype=dtype)
    with torch.no_grad():
        ref_pre = model(prompt, kv_cache=cache_ref, pos=0, backend="torch")
        alt_pre = model(prompt, kv_cache=cache_alt, pos=0, backend=alt_backend)
        prefill_max_abs = float((alt_pre - ref_pre).abs().max().item())

        ref_dec = model(decode_tokens[0], kv_cache=cache_ref, pos=prompt_len, backend="torch")
        alt_dec = model(decode_tokens[0], kv_cache=cache_alt, pos=prompt_len, backend=alt_backend)
        decode_max_abs = float((alt_dec - ref_dec).abs().max().item())

    event_timer = _time_cuda_event if is_cuda else _time_cpu_wall

    def bench_backend(be: str) -> dict[str, Any]:
        cache = model.make_cache(batch_size, device=device, dtype=dtype)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        def run_prefill():
            model(prompt, kv_cache=cache, pos=0, backend=be)

        ttft_ms = event_timer(run_prefill, warmup=warmup, repeats=repeats)

        def run_decode_loop():
            for step, tok in enumerate(decode_tokens):
                model(tok, kv_cache=cache, pos=prompt_len + step, backend=be)

        decode_total_ms = event_timer(run_decode_loop, warmup=1, repeats=repeats)
        tpot_event_ms = decode_total_ms / max(1, decode_steps)

        tpot_graph_ms = None
        if is_cuda and include_cuda_graph:
            fixed_tok = decode_tokens[0]
            fixed_pos = prompt_len

            def run_single_decode():
                model(fixed_tok, kv_cache=cache, pos=fixed_pos, backend=be)

            tpot_graph_ms = _time_cuda_graph(run_single_decode, warmup=2, repeats=repeats)

        peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if is_cuda else 0.0
        return {
            "ttft_event_ms": round(ttft_ms, 4),
            "tpot_event_ms": round(tpot_event_ms, 4),
            "tpot_graph_ms": round(tpot_graph_ms, 4) if tpot_graph_ms is not None else None,
            "peak_vram_mb": round(peak_mb, 2),
            "kv_cache_mb": round(cache.memory_bytes() / (1024**2), 3),
        }

    torch_res = bench_backend("torch")
    alt_res = bench_backend(alt_backend)

    row: dict[str, Any] = {
        "case_id": f"{preset}-b{batch_size}-p{prompt_len}-d{decode_steps}-{dtype_name}",
        "preset": preset,
        "kind": kind,
        "dtype": dtype_name,
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "layers": cfg.num_hidden_layers,
        "parity": {
            "prefill_max_abs": round(prefill_max_abs, 6),
            "decode_max_abs": round(decode_max_abs, 6),
        },
        "cuda_event": {
            "torch_ttft_ms": torch_res["ttft_event_ms"],
            "triton_ttft_ms": alt_res["ttft_event_ms"],
            "ttft_speedup": round(torch_res["ttft_event_ms"] / alt_res["ttft_event_ms"], 4),
            "torch_tpot_ms": torch_res["tpot_event_ms"],
            "triton_tpot_ms": alt_res["tpot_event_ms"],
            "tpot_speedup": round(torch_res["tpot_event_ms"] / alt_res["tpot_event_ms"], 4),
        },
        "cuda_graph": (
            {
                "torch_tpot_ms": torch_res["tpot_graph_ms"],
                "triton_tpot_ms": alt_res["tpot_graph_ms"],
                "tpot_speedup": round(torch_res["tpot_graph_ms"] / alt_res["tpot_graph_ms"], 4),
            }
            if torch_res["tpot_graph_ms"] is not None and alt_res["tpot_graph_ms"] is not None
            else None
        ),
        "memory": {
            "torch_peak_vram_mb": torch_res["peak_vram_mb"],
            "triton_peak_vram_mb": alt_res["peak_vram_mb"],
            "peak_vram_saved_mb": round(torch_res["peak_vram_mb"] - alt_res["peak_vram_mb"], 2),
            "kv_cache_mb": alt_res["kv_cache_mb"],
        },
    }

    if is_cuda and kind == "gqa":
        row["cpp_decode_attn_ab"] = _bench_cpp_decode_attn(
            cfg, batch_size=batch_size, seq_kv=prompt_len, dtype=dtype
        )

    return {
        "phase": "Phase 5 E2E",
        "environment": environment(),
        "e2e_benchmarks": [row],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(_preset_specs()), default="qwen2.5-0.5b")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--layers", type=int, default=None, help="Override layer count")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-cuda-graph", action="store_true", help="Skip CUDA Graph decode step")
    parser.add_argument("--dry-run", action="store_true", help="Print plan & KV-cache sizing")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    if args.dry_run:
        payload = build_dry_run_plan(
            args.preset,
            batch_size=args.batch_size,
            prompt_len=args.prompt_len,
            decode_steps=args.decode_steps,
            dtype=args.dtype,
            layers=args.layers,
        )
    else:
        payload = run_preset_benchmark(
            args.preset,
            device=args.device,
            dtype_name=args.dtype,
            batch_size=args.batch_size,
            prompt_len=args.prompt_len,
            decode_steps=args.decode_steps,
            layers=args.layers,
            warmup=args.warmup,
            repeats=args.repeats,
            include_cuda_graph=not args.skip_cuda_graph,
        )

    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
