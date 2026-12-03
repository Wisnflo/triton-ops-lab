# Triton Ops Lab

High-performance GPU operator laboratory in Triton & CUDA Driver C-API: **Persistent & Ada FP8 GEMM (+Bias+GELU/Residual)**, **Paged / Split-KV / Ragged / FP8-KV GQA & DeepSeek-MLA**, **Zero-Copy Strided FlashAttention**, **Fused RMSNorm / SwiGLU / RoPE / Linear+CrossEntropy**, **16B-Aligned Conv2D (+ReLU)**, **Autograd Backward**, and a **Zero-Dependency C++ CUBIN v2 Dynamic Launcher** — systematically verified on **NVIDIA A10 (`sm_86`)** and **L4 (`sm_89`)** across **Triton 3.4.0 (CUDA 12.8)** and **Triton 3.9.0 (CUDA 13.2)**.

[Verified Highlights](#verified-performance-highlights) · [Roofline & Evolution Report](docs/ROOFLINE_REPORT.md) · [OSS PR Proposal](docs/OSS_PR_PROPOSAL.md) · [End-to-End LLM Integration](#end-to-end-llm--serving-integration) · [Quick Start](#quick-start)

---

## Core Engineering Capabilities

- **Zero-Overhead Host Dispatch (C++ CUBIN v2)**: Three-tier dispatch — `CompiledKernel` pre-binding (`prepare_*`) → `torch.library.triton_op` + `torch.compile(fullgraph=True)` → native C++17 `dlopen("libcuda.so.1")` **`CubinSequence`** with shape-keyed dynamic caching & in-place pointer updates (zero PyTorch C++ ABI / `nvcc` coupling; 5-kernel `TinyTransformer` at **41.6 µs**, 32-step dynamic GQA Decode at **12.35× / 15.45 µs/step** under CUDA Event).
- **Production Serving Attention & Ada FP8**: **Paged KV Cache (`block_table`)**, **Split-KV Decode** (**3.30×** Graph speedup at `N_kv=2048`), **Ragged (`cu_seqlens`) Prefill**, and **FP8 (`e4m3fn`) KV online-dequant Decode** (**2.0×** KV memory reduction), plus **Ada `sm_89` FP8 GEMM** hitting **129.85 TFLOPS (2.168× vs FP16 cuBLAS at `4096³`)**.
- **Modern LLM Fused Suite & Autograd**: Forward + `register_autograd` Backward for GEMM (+Bias+GELU, **1.018×–1.040× vs torch**) and FlashAttention-2 (zero `atomic_add`, **0.938× vs torch**), plus **Fused RMSNorm**, **Fused SwiGLU**, **Fused RoPE (`1.305×`)**, and **Fused Linear + CrossEntropy** (**-478 MB / 2.20×** peak VRAM reduction at `V=32000`).
- **Inference Engine & LLM Plugin Layer**: Drop-in `GQALM` (`qwen2.5-0.5b`, `llama3-1b`, `qwen2.5-1.5b`, `llama3-3b`), `DeepSeekMLALM` (`deepseek-mla-lite`, **1.031× Graph TPOT & -41.6 MB VRAM** on L4), reversible HuggingFace `patch_hf_model` / `unpatch_hf_model`, and a vLLM v1 / SGLang-compatible `TritonOpsLabAttentionBackend`.
- **Audit-Grade Discipline**: Strict `validation.py` elementwise gates never relaxed; **495/495 pytest** passing on both Triton 3.4.0 and 3.9.0; **4-tool `compute-sanitizer`** (`memcheck`/`racecheck`/`initcheck`/`synccheck`) 0 project-kernel findings; PTX/SASS `f64_ops=0` / `atomic_ops=0` / `DFMA_DMUL_DADD=0`.

---

## Verified Performance Highlights

All numbers below are real-GPU median measurements from archived verification runs (`local-data/downloads/phase*.json`). **CUDA Event** and **CUDA Graph** protocols, **FP16/BF16**, **A10/L4**, and **Triton 3.4.0/3.9.0** are strictly separated.

| Workload / Shape | GPU & Runtime | Protocol | Baseline | Triton Latency | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ada FP8 GEMM (`4096³` / `2048³`)** `e4m3fn` | L4 `sm_89` / T3.4.0 | Graph | FP16 cuBLAS | **`1.212 ms` / `0.132 ms`** | **`2.168×` (113.4 TFLOPS) / `1.749×` (129.9 TFLOPS)** |
| **GQA Paged Split-KV Decode** (`N_kv=2048, BS=32`) | L4 `sm_89` / T3.9.0 | Graph | Single-Split Paged | **`16.0 µs`** (FP8 KV: `18.5 µs`) | **`3.295×`** (FP8 KV: **2.0×** KV VRAM saved) |
| **C++ CUBIN v2 Dynamic 32-Step GQA Decode** | L4 `sm_89` / T3.9.0 | Event | Python `CompiledKernel` | **`0.494 ms` (`15.45 µs/step`)** | **`12.347×`** (`11.849×` on T3.4.0) |
| **Fused Linear + CrossEntropy** (`M=2048, V=32000`) | L4 `sm_89` / T3.4 & 3.9 | Peak VRAM | PyTorch Materialized | **`398.0 MB`** (vs `876.0 MB`) | **`-478.0 MB` (`2.201×` memory reduction)** |
| **`TinyTransformer` (5-kernel C++ CUBIN)** `[1,127,64]` FP16 / BF16 | L4 `sm_89` / T3.4.0 | Event | Python `CompiledKernel` | **`41.61 µs` / `41.75 µs`** | **`2.136×` / `2.149×`** |
| **`TinyTransformer` (5-kernel Prepared)** `[1,127,64]` FP16 / BF16 | L4 `sm_89` / T3.4.0 | Graph | `compile_mm_compat` | `11.47 µs` / `11.47 µs` | **`1.589×` / `1.714×`** *(from `0.908×` baseline)* |
| **`MLA Prefill`** (`N=512`) FP16 / BF16 | L4 `sm_89` / T3.4.0 | Graph | `torch` | `25.91 µs` / `25.40 µs` | **`8.209×` / `8.641×`** |
| **`Attention Long`** `[1,2,2048,128]` FP16 | L4 `sm_89` / T3.4.0 | Event / Graph | `sdpa_flash` | `92.26 µs` / `88.88 µs` | **`1.131×` / `1.071×`** |
| **`GEMM+GELU Backward`** (`256` / `1024`) FP16 / BF16 | L4 `sm_89` / T3.9 & 3.4 | Event | `torch.autograd` | `0.356 ms` / `0.415 ms` | **`1.018×`** (T3.9 FP16) / **`1.040×`** (T3.4 BF16) |
| **`DeepSeek-MLA-Lite` (12L E2E Decode)** FP16 | L4 `sm_89` / T3.4.0 | Graph TPOT | `torch` | **`1.664 ms`** (`324.6 MB`) | **`1.031×`** (`-41.62 MB` Peak VRAM) |
| **`TinyCNN`** `[1,3,31,29]` FP16 / BF16 | A10 `sm_86` / T3.4.0 | Graph | `compile` | `5.73 µs` / `5.73 µs` | **`2.107×` / `2.357×`** |

Full evolution curves, `policy-v2-sm_89.json` results, Triton 3.4.0 vs 3.9.0 comparisons, and four negative-optimization empirical case studies are documented in [`docs/ROOFLINE_REPORT.md`](docs/ROOFLINE_REPORT.md).

---

## End-to-End LLM & Serving Integration

Run single-GPU Prefill TTFT, Decode TPOT (CUDA Event & CUDA Graph separated), KV-cache compression, and Peak VRAM ablations on NVIDIA L4/A10:

```sh
# Dry-run sizing & KV-cache compression check on macOS or Linux (no GPU required)
uv run --frozen python scripts/phase5_e2e_bench.py --preset qwen2.5-0.5b --dry-run
uv run --frozen python scripts/phase5_e2e_bench.py --preset deepseek-mla-lite --dry-run

# Single-GPU L4/A10 real Prefill TTFT + Decode TPOT + Peak VRAM ablation
uv run --frozen python scripts/phase5_e2e_bench.py --preset qwen2.5-0.5b --prompt-len 512 --decode-steps 32 --output /tmp/e2e-qwen.json
uv run --frozen python scripts/phase5_e2e_bench.py --preset deepseek-mla-lite --prompt-len 512 --decode-steps 32 --output /tmp/e2e-mla.json
```

Or patch an existing HuggingFace `LlamaForCausalLM` / `Qwen2ForCausalLM` in-place, or plug into a vLLM v1 / SGLang serving loop:

```python
from triton_ops_lab.integrations import (
    TritonOpsLabAttentionBackend,
    patch_hf_model,
    unpatch_hf_model,
)

# 1. Reversible HuggingFace GQA patch
patch_hf_model(hf_model, backend="triton")
# ... run inference ...
unpatch_hf_model(hf_model)

# 2. vLLM / SGLang-compatible AttentionBackend
impl_cls = TritonOpsLabAttentionBackend.get_impl_cls()
attn_impl = impl_cls(num_heads=14, head_size=64, num_kv_heads=2)
```

---

## Quick Start

### 1. Locked Baseline Environment (Python 3.12 + PyTorch 2.8.0 + Triton 3.4.0)

```sh
uv sync --frozen
uv run --frozen triton-lab doctor
uv run --frozen pytest -q
uv run --frozen ruff check .
uv run --frozen triton-lab check --device cpu --output-root /tmp/triton-results
```

### 2. Isolated Frontier Environment (Triton 3.7–3.9+, Linux CUDA)

```sh
uv venv .venv-triton39 --python 3.12
uv pip install --python .venv-triton39/bin/python -r envs/triton39/requirements-cuda.txt
uv pip install --python .venv-triton39/bin/python --no-deps -e .
.venv-triton39/bin/python -m pytest -q
```

### 3. Release & Privacy Gate Check

```sh
python3 tools/export_repository.py --output local-data/publish/review-check
```

---

## Repository Structure

| Path | Contents |
| :--- | :--- |
| `src/triton_ops_lab/kernels/` | Triton kernels (GEMM, Attention, GQA, MLA, Conv2D, LayerNorm, Backward) + C++ CUBIN Launcher |
| `src/triton_ops_lab/integrations/` | HuggingFace Llama/Qwen & DeepSeek-MLA modules + vLLM/SGLang `AttentionBackend` adapter |
| `src/triton_ops_lab/` | Public API (`ops.py`), `triton_op` registrations (`triton_ops.py`), `validation.py`, `policy.py`, `policy_v2.py` |
| `configs/` | Frozen policies (`policy-v1.json`, `policy-v2-sm_89.json`), study suites, and `llm_shapes.json` |
| `envs/triton39/` | Isolated Triton 3.7–3.9+ CUDA dependency configuration |
| `scripts/` | Phase 1–5 verification & E2E benchmark runners, Colab delivery packager |
| `docs/` | `ROOFLINE_REPORT.md`, `OSS_PR_PROPOSAL.md`, `OPTIMIZATION_PLAN.md`, `ROADMAP.md`, `HANDOFF.md`, `project.md` |
| `tests/` | CPU reference, FakeTensor, autograd, integration, and `@pytest.mark.gpu` suites |
| `tools/` | `export_repository.py` privacy & release snapshot verifier |
