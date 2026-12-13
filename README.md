# Triton Ops Lab

**Verified GPU kernel suite, low-overhead C++17 CUBIN runtime, open-weight LLM/MoE engines, and a vLLM V1 Out-of-Tree Attention Backend (`TRITON_OPS_LAB`)** — benchmarked and verified end-to-end on **NVIDIA A100-SXM4-80GB (`sm_80`)** across **Triton 3.4 / 3.8 / 3.9** (CUDA 12.8–13.2), with hardware-gated multi-architecture support for **Ada (`sm_89`)** and **Ampere (`sm_86`)**.

[Architecture](#architecture) · [Verified Benchmarks](#verified-benchmarks) · [vLLM V1 Plugin & Upstream PRs](#1-live-vllm-0350-serving--upstream-contributions-a100-sxm4-80gb-cuda-graphs-on) · [Quick Start](#quick-start) · [Roofline Report](docs/ROOFLINE_REPORT.md) · [Verification Gate](#strict-verification--audit-gate-a100-sxm4-80gb)

---

## Architecture

![Triton Ops Lab Full-Stack Architecture](docs/assets/architecture-overview.jpg)

### Core Engineering Pillars

- **Serving & Real LLM Layer**:
  - **Live vLLM V1 OOT Plugin (`TRITON_OPS_LAB`)** via `vllm.general_plugins` (`plugins/vllm_triton_ops_lab/`): zero-fork auto-discovery, full CUDA Graph support, Wave-Quantized Split-KV Decode, and **Marlin Zero-Branch Prescaled SM80 FP8 (`e4m3fn`) KV Cache** unlocking **2.00× KV capacity** on A100 where upstream `TRITON_ATTN` raises `ValueError`.
  - **Standalone Open-Weight LLM & Sparse MoE Engines**: `TritonCausalLMEngine` (`Qwen/Qwen3-8B`, `Qwen/Qwen3-8B-AWQ`, Llama-3, Qwen2.5) and `TritonMoECausalLMEngine` (`Qwen/Qwen3-30B-A3B`, 48 layers, 128 experts, Top-8, `<2 GB` host RAM shard loader), plus reversible HuggingFace `patch_hf_model` / `unpatch_hf_model`.
  - **Upstream vLLM Contributions**: Open PRs targeting `vllm-project/vllm` for A100 MoE tuning ([`#73701`](https://github.com/vllm-project/vllm/pull/73701)) and SM80 64-segment Split-KV ([`#73702`](https://github.com/vllm-project/vllm/pull/73702)), plus a verified SM80 Marlin Prescaled FP8 KV implementation.
- **Zero-Overhead Host Dispatch & Runtime**:
  - **C++17 CUBIN v3 Launcher (`_cpp_cubin_launcher.cpp`)**: Pure Python C-API + `dlopen("libcuda.so.1")` (zero PyTorch C++ ABI / `nvcc` coupling), shape-keyed caching, and single-call **`CubinSequence`** executing an entire 36-layer `Qwen3-8B` decode step without Python dispatch bubbles or per-token D2H sync.
  - **Hardware-Gated `DeviceProfile` Router**: Explicit capability/SM routing across `sm_80` (A100), `sm_86` (A10), and `sm_89` (L4), preserving zero cross-architecture regressions.
- **13-Arena Triton Kernel Suite**:
  - **Serving Attention & FP8 KV**: Head-Grouped Tensor Core Paged GQA & DeepSeek-MLA, Wave-Quantized Split-KV, Ragged (`cu_seqlens`) Prefill, and bit-exact zero-`I2F` / zero-branch SM80 `float8_e4m3fn` KV decode (`fp8_emul.py`).
  - **GEMM & Quantization**: Ada `sm_89` native FP8 (`e4m3fn`) & DeepSeek blockwise FP8 GEMM, **Zero-`I2F` Marlin Tensor Core W4A16 / AWQ** (`0x6400`/`0x4300` IEEE-754 bitcast, `I2F=0`), and HMMA Decode GEMV (`gemv.py`).
  - **Sparse MoE & SSM**: 128-Expert Fused MoE (`M=1` direct + grouped GEMM + CUDA-Graph-safe token alignment) and Mamba-2 SSD Chunk Scan (`ssm.py`).
  - **LLM Fused Ops & Training**: Vocab-tiled Flash Linear + CrossEntropy, 2-stage Large-Vocab Top-K/Top-P Sampling (up to `V=524K`), fused `QK-Norm + RoPE + KV Cache`, 0-Spill FlashAttention-2 & GEMM+GELU Autograd Backward, and HBM-saturated Fused AdamW.

---

## Verified Benchmarks

![Triton Ops Lab v3.0 Verified A100-SXM4-80GB Benchmarks](docs/assets/benchmark-highlights.png)

All benchmark numbers in this README come exclusively from reproducible **Phase 10–14** runs on **NVIDIA A100-SXM4-80GB (`sm_80`, `1,719 GB/s` measured HBM2e copy SOL)**, with Cold-L2 (64 MB flush), CUDA Event, and CUDA Graph protocols strictly separated. Historical cross-architecture baselines on NVIDIA L4 (`sm_89`, including native Ada FP8 GEMM vs cuBLASLt) and A10 (`sm_86`) are archived in [`docs/ROOFLINE_REPORT.md`](docs/ROOFLINE_REPORT.md).

### 1. Live `vLLM 0.35.0` Serving & Upstream Contributions (A100-SXM4-80GB, CUDA Graphs ON)

| Model & Serving Configuration | `B=1` Decode | Peak Batch Throughput | GPU KV Cache Capacity | Quality (`PPL@1024`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen/Qwen3-8B`** · Upstream `TRITON_ATTN` (FP8 KV) | *Unsupported* | — | — | — | Raises `ValueError` on SM80 |
| **`Qwen/Qwen3-8B`** · Upstream `TRITON_ATTN` (BF16) | `64.4 tok/s` | `1,687.9 tok/s` (`B=32`) | `364,032 tok` (`1.00×`) | `1.723` | Baseline |
| **`Qwen/Qwen3-8B`** · Upstream `FLASH_ATTN` (BF16) | `88.9 tok/s` | `1,649.5 tok/s` (`B=32`) | `364,032 tok` (`1.00×`) | `1.725` | FlashAttention-2 baseline |
| **`Qwen/Qwen3-8B`** · **`TRITON_OPS_LAB` OOT (BF16)** | **`91.2 tok/s`** | `1,654.0 tok/s` (`B=32`) | `364,032 tok` (`1.00×`) | `1.724` | **`+41.5%`** vs `TRITON_ATTN` |
| **`Qwen/Qwen3-8B`** · **`TRITON_OPS_LAB` OOT (FP8 KV)** | **`89.5 tok/s`** | `1,621.3 tok/s` (`B=32`) | **`727,040 tok` (`2.00×`)** | **`1.715`** (`Δ -0.009`) | Zero-fork SM80 FP8 KV plugin |
| **`Qwen/Qwen3-8B`** · **PR #2 + #3A `TRITON_ATTN` (FP8 KV)** | **`91.0 tok/s`** | **`1,742.3 tok/s`** (`B=32`) | **`732,160 tok` (`2.00×`)** | `1.715` | Marlin prescaled SM80 FP8 + Split-KV |
| **`Qwen/Qwen3-30B-A3B`** · Baseline `TRITON_ATTN` (BF16)* | `126.6 tok/s` | `496.0 tok/s` (`B=8`) | `151,552 tok` (`1.00×`) | `1.451` | Missing A100 `E=128, N=768` MoE config |
| **`Qwen/Qwen3-30B-A3B`** · **PR #1 + #3A (BF16)*** | **`133.0 tok/s`** | **`523.8 tok/s`** (`B=8`) | `151,552 tok` (`1.00×`) | `1.451` | `+5.1%` (`B=1`), `+8.5%` (`B=2`), `+5.6%` (`B=8`) |
| **`Qwen/Qwen3-30B-A3B`** · **PR #1 + #2 + #3A (FP8 KV)*** | **`131.3 tok/s`** | `488.1 tok/s` (`B=8`) | **`303,104 tok` (`2.00×`)** | **`1.446`** (`Δ -0.005`) | 48L 128-Expert MoE with 2× KV capacity |

*\*`Qwen/Qwen3-30B-A3B` steady-state Trial 2 throughput after warmup under live `vLLM 0.35.0`.*

**Upstream vLLM Contributions (`vllm-project/vllm`)**:

| Contribution | Upstream PR | Status | Summary |
| :--- | :---: | :---: | :--- |
| **A100 Tuned MoE Config (`E=128, N=768`)** | [`vllm-project/vllm#73701`](https://github.com/vllm-project/vllm/pull/73701) | Open | Adds tuned A100-SXM4-80GB `fused_moe` config for `Qwen3-30B-A3B` (eliminates default-config warning, `+5%–9%` E2E). |
| **SM80 64-Segment Split-KV Decode** | [`vllm-project/vllm#73702`](https://github.com/vllm-project/vllm/pull/73702) | Open | Enables 64-segment Split-KV on CUDA SM80 for low-batch Triton decode (`+41%` on `Qwen3-8B` `B=1`). |
| **SM80 Marlin Prescaled FP8 KV Cache** | Prepared locally | Ready | 3-op zero-branch `(((u & 0x80) << 8) \| ((u & 0x7F) << 7))` decode with `256.0` folded outside KV loop (up to `1.25×` faster than BF16 at `N=8192`, `2.00×` KV capacity, `0 spills / 0 DFMA`). |

### 2. Real Open-Weight LLMs End-to-End (Standalone Engines on A100-SXM4-80GB, `N=512, B=1`)

| Model & Backend | Peak / Weight VRAM | Decode Throughput | Speedup vs HF Eager | Quality (`PPL@1024`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-8B`** · HuggingFace Eager (BF16) | `15.49 GB` | `18.8 tok/s` | `1.0×` | `9.110` |
| **`Qwen/Qwen3-8B`** · HF Static `torch.compile` | `15.61 GB` | `67.0 tok/s` | `3.6×` | `9.110` |
| **`Qwen/Qwen3-8B`** · **`TritonCausalLMEngine` C++ BF16** | `15.47 GB` | **`93.8 tok/s`** (`1,428 GB/s`, **83.0% SOL**) | **`5.0×`** (`1.40×` vs compile) | `9.110` |
| **`Qwen/Qwen3-8B`** · **Triton C++ Paged 2× FP8 KV** | `15.63 GB` (KV `-49%`) | **`91.4 tok/s`** (`1,388 GB/s`, **80.7% SOL**) | **`4.9×`** (`1.36×` vs compile) | **`9.093`** |
| **`Qwen/Qwen3-8B-AWQ`** · **Marlin W4A16 (`quant_lm_head`)** | **`4.91 GB`** weights | **`129.2 tok/s`** (`7.74 ms/tok`) | **`6.9×`** (`1.93×` vs compile) | `9.594` (official AWQ) |
| **`Qwen/Qwen3-30B-A3B`** (48L MoE) · HF Eager (BF16) | `57.13 GB` | `6.8 tok/s` | `1.0×` | `7.590` |
| **`Qwen/Qwen3-30B-A3B`** · **`TritonMoECausalLMEngine` BF16** | `57.06 GB` | **`159.9 tok/s`** (single CUDA Graph) | **`23.6×`** | **`7.542`** |
| **`Qwen/Qwen3-30B-A3B`** · **Triton MoE W8A16 + 2× FP8 KV** | **`29.27 GB`** (**`-49%`**) | **`114.5 tok/s`** (single CUDA Graph) | **`16.9×`** | **`7.469`** |

### 3. Kernel Microbenchmarks vs Reference Libraries (NVIDIA A100-SXM4-80GB)

| Arena / Kernel | Runtime | Protocol | Reference Baseline | Verified A100 Result |
| :--- | :---: | :---: | :---: | :--- |
| **GQA Paged Split-KV Decode** (5 shapes) | T3.4 | Graph | FlashInfer 0.7.7 TC | **`1.07×–1.44×`** (`8.7–54.2 µs`, up to `1,275 GB/s`) |
| **Flash Linear + CrossEntropy** (`V=128K`) | T3.4 & 3.9 | Fwd+Bwd | Liger-Kernel 0.8.6 | **`4.03×–4.07×`** (`12.3 ms`, saves **`2.69 GB` / `5.73×`**) |
| **Top-K / Top-P Sampling** (`V=152K, 256K`) | T3.8 | Graph | vLLM `topk_topp_triton` | **`2.02×–3.68×`** (`0.121 ms` vs `0.444 ms` at `V=152K, B=1`) |
| **Zero-`I2F` Marlin W4A16 GEMM** (`M=1, 32`) | T3.4 & 3.9 | Graph | cuBLAS FP16 | **`1.11×–1.94×`** (4/4 Graph wins; `I2F=0, HMMA=32, 0 spills`) |
| **Mamba-2 SSD Chunk Scan** (`L=512..2048`) | T3.4 & 3.9 | Graph | `torch.compile` | **`3.10×–6.46×`** (`33–194 µs`, `23×–40×` Cold vs PyTorch) |
| **Fused MoE Top-K & FFN** (`E=8..128`) | T3.4 & 3.9 | Cold / Graph | PyTorch / `compile` | Gating **`3.46×–6.21×`** vs compile · FFN **`17.6×–20.4×`** |
| **Fused `QK-Norm + RoPE + KV Cache`** (`N=1, 512`) | T3.4 & 3.9 | Cold / Graph | `torch.compile` | **`1.89×–2.35×` Graph** / **`1.26×–2.48×` Cold** (`2.97–9.22 µs`) |
| **DeepSeek-MLA Paged Decode** (`N=2K..16K`) | T3.4 & 3.9 | Graph | FP16 / 2× SM80 FP8 KV | **`11.2–18.6 µs`** FP16 (`16.1–29.4 µs` 2× FP8 KV, up to `338 GB/s`) |
| **Fused AdamW** (`16M–32M`, FP32 & BF16) | T3.4 & 3.9 | Cold-L2 | `AdamW(fused=True)` | **`1.19×–1.47×`** (**`1,601 GB/s` = `93.5%` HBM SOL**) |

---

## Quick Start

### 1. Live vLLM V1 Out-of-Tree Attention Backend (`TRITON_OPS_LAB`)

Install `triton_ops_lab` and the lightweight plugin package (auto-discovered via `vllm.general_plugins`):

```sh
pip install --no-deps -e .
pip install --no-deps -e plugins/vllm_triton_ops_lab
```

Run `vLLM` directly with `TRITON_OPS_LAB` (including 2× FP8 KV cache on A100 SM80):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    attention_backend="TRITON_OPS_LAB",
    kv_cache_dtype="fp8",  # Unlocks 2.00x KV capacity on A100 (SM80) & L4/H100 (SM89+)
)
outputs = llm.generate(
    ["Explain FlashAttention online softmax in three bullet points:"],
    SamplingParams(temperature=0.0, max_tokens=128),
)
print(outputs[0].outputs[0].text)
```

### 2. Standalone Open-Weight LLM & Sparse MoE Engines

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from triton_ops_lab.integrations.real_llm import TritonCausalLMEngine
from triton_ops_lab.integrations.real_moe import TritonMoECausalLMEngine

# 1. Qwen3-8B / Llama-3 with C++17 CubinSequence + optional 2x FP8 KV or Marlin W4A16
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
hf_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda")
engine = TritonCausalLMEngine.from_hf_pretrained(
    hf_model,
    weight_mode="native",   # "native" | "w8a16" | "w4a16"
    kv_cache_dtype="fp8",   # "auto" | "fp8" (2x KV compression on SM80 & SM89+)
)

# 2. Qwen3-30B-A3B (48L, 128-Expert MoE) loaded shard-by-shard (<2 GB host RAM)
moe_engine = TritonMoECausalLMEngine.from_safetensors_dir(
    "/path/to/Qwen3-30B-A3B",
    weight_mode="w8a16",    # "native" (57 GB) | "w8a16" (29 GB)
    kv_cache_dtype="fp8",
)
```

### 3. Locked Development Environment, Tests & Privacy Gate

```sh
# Locked baseline environment (Python 3.12 + PyTorch 2.8.0 + Triton 3.4.0)
uv sync --frozen
uv run --frozen triton-lab doctor
uv run --frozen pytest -q -m "not gpu"   # CPU reference, FakeTensor, autograd & plugin tests
uv run --frozen ruff check .

# Full GPU suite on CUDA hosts (A100 / L4 / A10)
uv run --frozen pytest -q

# Isolated Triton 3.7–3.9+ environment (Linux CUDA)
uv venv .venv-triton39 --python 3.12
uv pip install --python .venv-triton39/bin/python -r envs/triton39/requirements-cuda.txt
uv pip install --python .venv-triton39/bin/python --no-deps -e .
.venv-triton39/bin/python -m pytest -q

# Verify clean release snapshot & privacy gate
python3 tools/export_repository.py --output local-data/publish/review-check
```

---

## Strict Verification & Audit Gate (A100-SXM4-80GB)

- **SASS / PTX Instruction Audit**: Across **32/32** Phase 11 kernels + **26/26** Phase 10 Arena kernels (Triton 3.4.0 & 3.9.0) and **6/6** Phase 14 Marlin SM80 FP8 KV kernels — **`max_spills = 0`**, **`f64_ops = 0`**, **`atomic_ops = 0`**, **`DFMA/DMUL/DADD = 0`**, and **`I2F = 0`** on Marlin W4A16 & SM80 FP8 decode/encode paths.
- **NVIDIA `compute-sanitizer`**: Standalone `memcheck` **`0 errors`** on A100 across Phase 10 (`80/80` T3.4, `63/63` T3.9), Phase 11 (`32/32` hardening + backward/GQA/MLA), and Phase 14 (live vLLM OOT plugin + PR #2 kernels).
- **Test Matrix & Immutability**: **622 passed, 4 skipped** (`sm_89+` native FP8 QMMA only) on A100, **9/9** passing on live `vLLM 0.35.0` (`tests/test_phase14_vllm_plugin.py`), and **286 CPU tests** passing locally. Core baseline files (`uv.lock`, `pyproject.toml`, `src/triton_ops_lab/policy.py`, `src/triton_ops_lab/validation.py`) remain **zero-diff** from v2.0.

---

## Repository Structure

| Path | Contents |
| :--- | :--- |
| `src/triton_ops_lab/kernels/` | 13-Arena Triton kernels (Serving Attention, Marlin W4A16, SM80 FP8 Emul, MoE, Mamba-2 SSD, Sampling, GEMV, GEMM, Flash Linear+CE, AdamW, Backward) + C++17 CUBIN v3 Launcher |
| `src/triton_ops_lab/integrations/` | `vllm_plugin.py` (`TRITON_OPS_LAB` OOT backend), `real_llm.py` (`TritonCausalLMEngine`), `real_moe.py` (`TritonMoECausalLMEngine`), `hf_patch.py`, `serving_backend.py` |
| `plugins/vllm_triton_ops_lab/` | Zero-fork installable `vllm.general_plugins` entry-point package for vLLM V1 auto-discovery |
| `src/triton_ops_lab/` | Public API (`ops.py`), `triton_op` registrations (`triton_ops.py`), `validation.py`, `policy.py`, `policy_v2.py` |
| `scripts/` | Phase 1–14 verification, real LLM/MoE benchmarks, live vLLM A/B harnesses & Colab packager |
| `docs/` | `ROOFLINE_REPORT.md` (Phase 1–14 roofline & ablation report) and `docs/assets/` visuals |
| `tests/` | CPU reference, FakeTensor, autograd, vLLM plugin, export gate, and `@pytest.mark.gpu` suites |
| `configs/` & `envs/triton39/` | Frozen policies, shape suites, and isolated Triton 3.7–3.9+ CUDA configuration |
| `tools/` | `export_repository.py` privacy & release snapshot verifier |
