# Cross-Architecture Roofline & Optimization Evolution Report (`54f29c2` → Phase 6)

> **Scope & Grounding Discipline**: Every measured latency, speedup, memory delta, SASS counter, and sanitizer count in this report is taken verbatim from archived real-GPU verification runs (`local-data/downloads/phase*.json` and [`docs/project.md`](project.md) §5). Hardware specifications are separated from measured lab data. **CUDA Event** and **CUDA Graph** protocols, **FP16** and **BF16** dtypes, **A10 (`sm_86`)** and **L4 (`sm_89`)** GPUs, and **Triton 3.4.0** and **Triton 3.9.0** runtimes are never pooled or averaged together.

---

## 1. Hardware Roofline Matrix & Architectural Constraints

| Hardware Spec | NVIDIA L4 (`sm_89`, Ada) | NVIDIA A10 (`sm_86`, Ampere) | NVIDIA A100 (`sm_80`, Ampere) |
| :--- | :---: | :---: | :---: |
| **Role in Lab** | Baseline `54f29c2` (2 sessions) + Phase 3.5 + Phase 4 Dual-Env | Phase 1, 2, 2.1, 3 + Full 4-Tool Sanitizer | Baseline `54f29c2` supplementary session |
| **SM Count / Max Warps per SM** | 58 SM / 48 warps | 72 SM / 48 warps | 108 SM / 64 warps |
| **Max Shared Memory (SM / Block)** | 100 KB / 99 KB | 100 KB / 99 KB | 164 KB / 163 KB |
| **L2 Cache** | 48 MB | 6 MB | 40 MB |
| **Memory Type & Bandwidth** | GDDR6, 300 GB/s nominal (~240 GB/s effective w/ ECC) | GDDR6, 600 GB/s nominal | HBM2e, 1,555–2,039 GB/s |
| **FP16 Tensor Core Peak** | 121 TFLOPS | 125 TFLOPS | 312 TFLOPS |
| **FP16 Effective Ridge Point** | **~504 FLOP/B** | **~208–231 FLOP/B** | **~153–201 FLOP/B** |
| **Triton Policy Hard Constraints** | `num_stages <= 3`, `num_warps=4` default, L2 swizzle (`GROUP_SIZE_M=4..8`) | `num_stages <= 3`, `num_warps=4` default, Split-K/KV for small grids | `num_stages=3..5`, `num_warps in {4, 8}` |

**Roofline Implication**: Because L4 (`sm_89`) has a **~504 FLOP/B** effective ridge point (more than 2.5× higher than A100), almost all small-to-medium Transformer blocks, elementwise/norm layers, and decode attention steps are deeply **memory-bandwidth and host-launch bound** on L4. Consequently, operator fusion (`LN+Matmul`, `Matmul+Residual`, `Conv2D+ReLU`), zero-copy strided layouts, and host dispatch elimination (`CompiledKernel` / C++ `CubinSequence`) deliver far higher end-to-end returns than raw single-kernel Tensor Core micro-tuning.

---

## 2. Complete Optimization Evolution (`54f29c2` → Phase 4)

### 2.1 End-to-End Module & Core Operator Progression

| Milestone | GPU / Runtime | Case (FP16 unless noted) | Protocol | Baseline | Triton Latency | Speedup | Source Archive |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (`54f29c2`)** | L4 `sm_89` / T3.4.0 | `attn-short` `[1,2,65,32]` | Event | `sdpa_flash` | — | `0.858×` / `0.869×` | `docs/project.md` §5 |
| **Baseline (`54f29c2`)** | L4 `sm_89` / T3.4.0 | `TinyCNN` `[1,3,31,29]` | Graph | `compile` | — | `1.453×` / `1.474×` | `docs/project.md` §5 |
| **Baseline (`54f29c2`)** | L4 `sm_89` / T3.4.0 | `TinyTransformer` `[1,127,64]` | Graph | `compile_mm_compat` | — | **`0.908×` / `0.910×`** | `docs/project.md` §5 |
| **Phase 1 (`3cbe8d0`)** | A10 `sm_86` / T3.4.0 | `attn-short` `[1,2,65,32]` | Event | `sdpa_flash` | `20.58 µs` | **`3.249×`** | `phase1-a10-verification-summary.json` |
| **Phase 1 (`3cbe8d0`)** | A10 `sm_86` / T3.4.0 | `attn-med` `[1,2,257,64]` | Event | `sdpa_flash` | `20.99 µs` | **`3.571×`** | `phase1-a10-verification-summary.json` |
| **Phase 1 (`3cbe8d0`)** | A10 `sm_86` / T3.4.0 | `gemm-fused` `[129,193,257]` | Event / Graph | `torch` | `20.89 µs` / `5.73 µs` | **`3.515×` / `2.196×`** | `phase1-a10-verification-summary.json` |
| **Phase 2.1 (`b35ae67`)** | A10 `sm_86` / T3.4.0 | `conv3-relu` `[1,16,32,32,32,3]` | Graph | `torch` | `4.10 µs` (NCHW) | **`3.050×`** | `phase2.1-a10-verification-summary.json` |
| **Phase 2.1 (`b35ae67`)** | A10 `sm_86` / T3.4.0 | `TinyCNN` FP16 / BF16 | Graph | `compile` | `5.73 µs` / `5.73 µs` | **`2.107×` / `2.357×`** | `phase2.1-a10-verification-summary.json` |
| **Phase 3 (`76a567c`)** | A10 `sm_86` / T3.4.0 | `TinyTransformer` (7k) FP16 / BF16 | Event | `compile_mm_compat` | `99.85 µs` / `100.44 µs` | **`3.337×` / `3.327×`** | `phase3-a10-verification-summary.json` |
| **Phase 3 (`76a567c`)** | A10 `sm_86` / T3.4.0 | `TinyTransformer` (7k) FP16 / BF16 | Graph | `compile_mm_compat` | `16.28 µs` / `16.36 µs` | **`1.346×` / `1.444×`** | `phase3-a10-verification-summary.json` |
| **Phase 3.5 (`b194992`)** | L4 `sm_89` / T3.4.0 | `attn-long` `[1,2,2048,128]` FP16 | Event / Graph | `sdpa_flash` | `92.26 µs` / `88.88 µs` | **`1.131×` / `1.071×`** | `phase35-l4-verification-summary.json` |
| **Phase 3.5 (`b194992`)** | L4 `sm_89` / T3.4.0 | `gemm-square 256³` (`policy-v2-sm_89`) | Graph | `torch` | `3.69 µs` (FP16/BF16) | **`1.222×` / `1.499×`** | `phase35-l4-verification-summary.json` |
| **Phase 3.5 (`b194992`)** | L4 `sm_89` / T3.4.0 | `TinyTransformer` (5k) FP16 / BF16 | Event | `compile_mm_compat` | `92.26 µs` / `92.67 µs` | **`5.410×` / `5.368×`** | `phase35-l4-verification-summary.json` |
| **Phase 3.5 (`b194992`)** | L4 `sm_89` / T3.4.0 | `TinyTransformer` (5k) FP16 / BF16 | Graph | `compile_mm_compat` | `11.47 µs` / `11.47 µs` | **`1.589×` / `1.714×`** | `phase35-l4-verification-summary.json` |
| **Phase 4 (`4f5f514`)** | L4 `sm_89` / T3.4.0 | `TinyTransformer` (5k, C++ CUBIN) | Event | Python `CompiledKernel` | **`41.61 µs` (`8.32 µs/k`)** | **`2.136×` (FP16) / `2.149×` (BF16)** | `phase4-l4-triton340-summary.json` |
| **Phase 4 (`6ac6961`)** | L4 `sm_89` / T3.9.0 | `TinyTransformer` (5k, C++ CUBIN) | Event | Python `CompiledKernel` | **`42.94 µs` (`8.59 µs/k`)** | **`2.016×` (FP16) / `1.992×` (BF16)** | `phase4-l4-triton39-summary.json` |

### 2.2 Real LLM-Scale Transformer Block Ablation (Colab L4 `sm_89`, Triton 3.4.0)

Source: `local-data/downloads/phase35-l4-verification-summary.json` (`llm_scale_benchmarks`).

| Shape `[B, N, D]` (`H`) | Dtype | Event `vs compile_mm_compat` | Graph `vs torch` | Graph `vs compile_mm_compat` | Peak Alloc VRAM Saved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `[1, 512, 512]` (`H=8`) | FP16 / BF16 | `3.654×` / `3.595×` | `1.235×` / `1.227×` | **`1.064×` / `1.061×`** | `6.0–10.5 MB` |
| `[1, 1024, 512]` (`H=8`) | FP16 / BF16 | `3.583×` / `3.562×` | `1.172×` / `1.189×` | **`1.042×` / `1.059×`** | `12.5–13.0 MB` |
| `[1, 2048, 1024]` (`H=16`) | FP16 / BF16 | `0.824×` / `0.892×` | **`1.247×` / `1.193×`** | `0.990×` / `0.920×` | **`49.0–52.0 MB`** |

---

## 3. Dual-Environment Same-GPU Isolation: Triton 3.4.0 vs 3.9.0 (NVIDIA L4 `sm_89`)

Same physical L4 (`sm_89`, driver `580.82.07`), comparing locked `uv.lock` (**PyTorch 2.8.0 + Triton 3.4.0 + CUDA 12.8**) against isolated `envs/triton39` (**PyTorch 2.15.0 + Triton 3.9.0 + CUDA 13.2**, `has_approx_fdiv=true`).

Source: `local-data/downloads/phase4-l4-triton340-summary.json` & `phase4-l4-triton39-summary.json`.

| Workload | Protocol | Dtype | Triton 3.4.0 (`ms` / speedup vs torch) | Triton 3.9.0 (`ms` / speedup vs torch) | 3.9.0 vs 3.4.0 Delta |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `gemm-gelu-bwd-256` | Event | FP16 | `0.4344 ms` (`0.715×`) | `0.4022 ms` (`0.859×`) | **-7.4% latency** |
| `attn-bwd-causal-256` | Event | FP16 | `0.3688 ms` (`0.652×`) | `0.3082 ms` (`0.862×`) | **-16.4% latency** |
| `gqa-prefill-512` | Event | FP16 | `0.0271 ms` (`1.978×`) | `0.0277 ms` (`2.059×`) | Parity |
| `gqa-prefill-512` | Graph | FP16 | `0.0194 ms` (`0.772×`) | `0.0169 ms` (`0.879×`) | **-12.7% latency** |
| `gqa-decode-512` | Event / Graph | FP16 | `15.98×` / `1.760×` | **`18.90×` / `1.860×`** | Improved |
| `mla-prefill-512` | Event / Graph | FP16 | `14.82×` / **`8.209×`** (`25.9 µs`) | `18.81×` / `7.200×` (`30.4 µs`) | Graph slight regression (`+4.5 µs`) |
| `mla-prefill-512` | Event / Graph | BF16 | `15.19×` / **`8.641×`** (`25.4 µs`) | `18.36×` / `7.720×` (`29.9 µs`) | Graph slight regression (`+4.5 µs`) |
| `mla-decode-512` | Event / Graph | FP16 | `15.07×` / `1.492×` | **`19.02×` / `1.540×`** | Improved |

---

## 4. Micro-Architecture & Negative-Optimization Empirical Findings

Not every textbook optimization wins on real silicon. Our strict A/B ablation discipline caught **four major negative-optimization traps** and documented their exact SASS/Roofline root causes:

1. **Inline PTX `ex2.approx.ftz.f32` vs `tl.math.exp2` (Phase 1, A10)**:
   - *Result*: On `attn-long-fp16` (`[1,2,2048,128]`), `tl.math.exp2` achieved **`117.25 µs` (Event) / `115.40 µs` (Graph)** vs inline PTX `130.36 µs` / `120.93 µs` — `tl.math.exp2` is **4.6%–10.1% faster** with bit-identical `max_abs = 7.06e-5`.
   - *Root Cause*: `tl.inline_asm_elementwise` acts as a scheduling barrier in LLVM/ptxas, preventing instruction interleaving between SFU `MUFU.EX2` and Tensor Core `HMMA`/`LDGSTS`.
2. **FlashAttention-4 Conditional Rescaling (`tau=8.0`) in Triton 3.4.0 (Phase 2.1, A10)**:
   - *Result*: On `attn-long-fa4-ablation-fp16`, enabling `tau=8.0` degraded latency from `0.0979 ms → 0.1168 ms` (**`0.838×`** Event) and `0.0893 ms → 0.1026 ms` (**`0.870×`** Graph).
   - *Root Cause*: In Triton 3.4.0 without warp-specialized persistent scheduling, computing the tile-level max delta `tl.max(new_m - m)` plus an `scf.if` branch inside the KV loop adds more synchronization and control-flow overhead than the occasional skipped vector multiply saves.
3. **Aggressive Register Capping (`maxnreg=128`) on Large-Tile Attention (Phase 3.5, L4)**:
   - *Result*: On `attn-long` (`[1,2,2048,128]`), `tile-128x64-w8s2` beat `sdpa_flash` at **`0.0923 ms` (`1.131×` Event) / `0.0889 ms` (`1.071×` Graph)** with 255 regs and 8 B local spills. Forcing `maxnreg=128` (`tile-128x64-w8s2-reg128`) collapsed performance to **`0.2093 ms` (`0.499×` Event) / `0.1987 ms` (`0.479×` Graph)** — more than **2.2× slower**.
   - *Root Cause*: A `128×64` tile with `D=128` holds a large FP32 accumulator live across the KV loop; halving the register budget triggers severe local-memory spill traffic inside the inner loop, destroying arithmetic intensity.
4. **Two-Stage Split-K Under CUDA Event vs CUDA Graph (Phase 2.1, A10)**:
   - *Result*: On `gemm-skinny-fp16` (`[16,512,256]`), Split-K won **`+13.9%`** under **CUDA Graph** (`3.69 µs` vs `4.20 µs`), but regressed to **`0.675×`** under **CUDA Event** (`28.67 µs` vs `19.35 µs`).
   - *Root Cause*: Under CUDA Event, launching a second reduction kernel pays an extra ~10–15 µs Python host dispatch tax that swamps the 0.5 µs device speedup. This directly motivated **protocol-aware candidate pruning** in `policy_v2.py` and the **C++ CUBIN Sequence Launcher** in Phase 4.
5. **Cross-Version Compiler Register Allocation Regression on Ada FP8 GEMM (Phase 6, L4)**:
   - *Result*: With the exact same tile config on `sm_89`, Ada FP8 GEMM hit **`0.132 ms` / `129.85 TFLOPS` (`1.749× vs FP16 cuBLAS`)** at `2048³` and **`1.212 ms` / `113.40 TFLOPS` (`2.168×`)** at `4096³` on **Triton 3.4.0** (247 regs, **0 spills**), whereas **Triton 3.9.0** regressed to `1.309 ms` (`0.179×`) / `9.727 ms` (`0.279×`) due to **190 local spills**.
   - *Root Cause*: Register allocation heuristics shifted between Triton 3.4.0 and 3.9.0 on large FP8 tiles, proving why **per-version SASS spill auditing and version-keyed tile policies** are non-negotiable in production Triton libraries.

---

## 5. Phase 6 SOTA Frontier & Phase 5 End-to-End Real-GPU Results (NVIDIA L4 `sm_89`)

Sources: `local-data/downloads/phase6-l4-triton340-summary.json`, `phase6-l4-triton39-summary.json`, `phase5-l4-e2e-qwen25-05b.json`, `phase5-l4-e2e-deepseek-mla.json` (commit `fe85590`).

| Track / Workload | Protocol | Triton 3.4.0 (L4) | Triton 3.9.0 (L4) | Accuracy / Memory Highlight |
| :--- | :---: | :---: | :---: | :--- |
| **GQA Paged Split-KV Decode** (`N_kv=2048, BS=32`) | Graph | `68.5 → 21.0 µs` (**`3.263×`**) | `52.6 → 16.0 µs` (**`3.295×`**) | `max_abs=5.96e-8` |
| **GQA Paged FP8 KV Decode** (`N_kv=2048`) | Graph / Event | `23.0 µs` / `1.09×` Event | `18.5 µs` / `1.13×` Event | **2.0×** KV VRAM saved, `max_abs=1.19e-7` |
| **DeepSeek-MLA Paged Decode** (FP16 / FP8) | Graph | `41.7 µs` / `43.7 µs` | `30.4 µs` / `39.2 µs` | `max_abs=1.91e-6` / `3.81e-6` |
| **`gemm-gelu-bwd-256`** (FP16, fused dGELU+dBias) | Event | `0.404 ms` (`0.788×`) | **`0.356 ms` (`1.018× vs torch`)** | `0 spills`, `MUFU.TANH=16` |
| **`gemm-gelu-bwd-1024`** (FP16 / BF16) | Event | `0.774×` / **`1.040×`** | `0.999×` / `0.959×` | `0 spills` |
| **`attn-bwd-causal-512`** (FP16, large tile) | Event | `0.379 ms` (`0.629×`) | **`0.312 ms` (`0.938× vs torch`)** | `dq` 194 regs / `0 spills` |
| **Persistent FP16 GEMM (`4096³`)** | Event / Graph | `0.977×` / `0.981×` (`2.678 ms`) | **`1.024×` (`2.667 ms`)** / `0.949×` | `0 spills`, `max_abs=0.0` |
| **Ada FP8 GEMM (`2048³` / `4096³`)** | Graph | **`129.85` / `113.40 TFLOPS`** (`1.749×` / **`2.168×`**) | `13.13` / `14.13 TFLOPS` *(190 spills)* | Xavier-normalized `O(1)` inputs pass strict `atol=0.05` |
| **Fused Linear + CrossEntropy** (`M=2048, V=32000`) | Peak VRAM | **`398.0 MB`** (vs `876.0 MB`) | **`398.0 MB`** (vs `876.0 MB`) | **`-478.0 MB` (`2.201×`)**, `loss_max_abs=0.0` |
| **Fused RoPE / RMSNorm / SwiGLU** | Event | `1.126×` / `0.920×` / `0.392×` | **`1.305×`** / **`1.051×`** / `0.401×` | All `0 spills`, `MUFU.RSQ`/`MUFU.EX2` verified |
| **C++ CUBIN v2 Dynamic 32-Step GQA Decode** | Event | `7.070 → 0.597 ms` (**`11.849×`**) | `6.103 → 0.494 ms` (**`12.347×`**) | `15.45 µs/step` (`cache hits=2111, misses=1`) |
| **Phase 5 E2E: `deepseek-mla-lite` (12L, `p=512, d=32`)** | Graph TPOT | **`1.664 ms` vs `1.715 ms` (`1.031×`)** | — | **`-41.62 MB`** Peak VRAM (`366.19 → 324.57 MB`) |
| **Phase 5 E2E: `qwen2.5-0.5b` (24L, `p=512, d=32`)** | Graph TPOT | `3.036 ms` vs `2.893 ms` (`0.953×`) | — | Single-layer C++ CUBIN decode **`1.142×`** (`43.0 µs`, `max_abs=0.0`) |

---

## 6. Safety, Instruction & Methodological Boundaries

- **PTX / SASS Audit**: Across Phases 1–6, all production kernels pass `f64_ops = 0`, `atomic_ops = 0`, and `DFMA_DMUL_DADD = 0`, verify hardware `MUFU.EX2` / `MUFU.TANH` / `MUFU.RSQ` / `LDG.128` / `LDGSTS.128` / `STG.128`, and confirm `div_rem_int = 0` in Conv2D K-loops.
- **Compute Sanitizer**:
  - Phase 3 A10 (`sm_86`, Triton 3.4.0, 187 GPU tests): `memcheck` 0 errors, `synccheck` 0 errors, `initcheck` 0 errors, `racecheck` 0 project-kernel findings (40 warnings attributed line-by-line to NVIDIA cuDNN `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1`).
  - Phase 4 L4 (`sm_89`, Triton 3.9.0, 214 GPU tests) & Phase 6 L4 (`sm_89`, Triton 3.9.0, 14 Phase 6 GPU tests): **0 project-kernel memory errors** (remaining non-fatal `CUDA_ERROR_INVALID_VALUE` API warnings attributed to Triton 3.9.0 `cuda_utils.so:loadBinary` calling `cuFuncSetAttribute` on large-SMEM kernels).
- **Test Coverage**: **495/495 pytest** passing on both locked Triton 3.4.0 (`uv.lock`) and isolated Triton 3.9.0 (`.venv-triton39`) on the same NVIDIA L4 (`sm_89`).
