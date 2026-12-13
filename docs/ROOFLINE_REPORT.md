# Cross-Architecture Roofline & Optimization Evolution Report (`54f29c2` → Phase 10.1 A100)

> **Scope & Grounding Discipline**: Every measured latency, speedup, memory delta, SASS counter, and sanitizer count in this report is taken verbatim from archived real-GPU verification runs. Hardware specifications are separated from measured lab data. **Cold-L2 (64 MB L2 Flush)**, **CUDA Event**, and **CUDA Graph (Hot-L2)** protocols, **FP16/BF16/W8A16/W4A16** precisions, **A100 (`sm_80`)**, **A10 (`sm_86`)**, and **L4 (`sm_89`)** GPUs, and **Triton 3.4.0** and **Triton 3.9.0** runtimes are never pooled or averaged together.

---

## 1. Hardware Roofline Matrix & Architectural Constraints

| Hardware Spec | NVIDIA L4 (`sm_89`, Ada) | NVIDIA A10 (`sm_86`, Ampere) | NVIDIA A100-SXM4-80GB (`sm_80`, Ampere) |
| :--- | :---: | :---: | :---: |
| **Role in Lab** | Baseline `54f29c2` + Phase 3.5 + Phase 4–9.1 Dual-Env Benchmarks | Phase 1, 2, 2.1, 3 + Full 4-Tool Sanitizer | Baseline `54f29c2` + **Phase 10–14 A100 Full-Stack Suite** |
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
| **Baseline (`54f29c2`)** | L4 `sm_89` / T3.4.0 | `attn-short` `[1,2,65,32]` | Event | `sdpa_flash` | — | `0.858×` / `0.869×` | v1.0 baseline archive |
| **Baseline (`54f29c2`)** | L4 `sm_89` / T3.4.0 | `TinyCNN` `[1,3,31,29]` | Graph | `compile` | — | `1.453×` / `1.474×` | v1.0 baseline archive |
| **Baseline (`54f29c2`)** | L4 `sm_89` / T3.4.0 | `TinyTransformer` `[1,127,64]` | Graph | `compile_mm_compat` | — | **`0.908×` / `0.910×`** | v1.0 baseline archive |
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
5. **Cross-Version Compiler Register Allocation Regression on Ada FP8 GEMM (Phase 6 → Resolved in Phase 7.1, L4)**:
   - *Result*: With the exact same `128×128×64, warps=4` tile config on `sm_89`, Ada FP8 GEMM hit **`0.132 ms` / `129.85 TFLOPS` (`1.749× vs FP16 cuBLAS`)** at `2048³` and **`1.212 ms` / `113.40 TFLOPS` (`2.168×`)** at `4096³` on **Triton 3.4.0** (247 regs, **0 spills**), whereas **Triton 3.9.0** regressed to `1.309 ms` (`0.179×`) / `9.727 ms` (`0.279×`) due to **190 local spills**.
   - *Root Cause & Phase 7.1 Resolution*: Register allocation heuristics shifted between Triton 3.4.0 and 3.9.0 on 4-warp large FP8 tiles. Upgrading the default Ada `sm_89` FP8 tile to **`128×128×128, warps=8, stages=3, persistent=True`** eliminated all spills on **both** runtimes (`205 regs / 0 spills` on 3.4.0; `255 regs / 0 spills` on 3.9.0), pushing `4096³` to **`147.82 TFLOPS` (`2.826×` Graph)** on 3.4.0 and recovering Triton 3.9.0 by **6.8×–7.2×** to **`96.63 TFLOPS` (`2.076×` Graph / `98.86 TFLOPS` Event)**.
6. **Unified Tensor Core HMMA vs SIMT FMA for `M=1` Decode GEMV on Ada L4's 48 MB L2 (Phase 7.1, L4)**:
   - *Result*: A textbook scalar/SIMT FP32 FMA GEMV kernel with unconditional `evict_first` on weights (`_gemv_m1_rowmajor_b`) hit an instruction-issue ceiling at `~25.3 µs` on `qwen05b-up-m1` (`1×896×4864`, 8.7 MB weights — fully L2-resident on L4's 48 MB L2!). Unifying `M=1..16` Decode GEMV and `gemv_swiglu` onto 16-row Tensor Core HMMA (`_gemv_smallm_rowmajor_b` & `_gemv_swiglu_tc_rowmajor`, `stages=3`, enabling `EVICT_B` only when weight size exceeds `24 MB`) slashed `qwen05b-up-m1` to **`8.70 µs` (3.4.0) / `8.19 µs` (3.9.0)** (`1.306×–1.388×` vs cuBLAS, >`1,000 GB/s` effective L2 bandwidth) and pushed `llama1b-up-m1` to **`2.047×–2.269×`** vs cuBLAS (`1,532–1,699 GB/s`), while still achieving **`1.881×–1.893×`** W8A16 speedup on HBM-bound `llama8b-up-m1` (`117 MB` weights).
7. **Eliminating Triton 3.9 `loadBinary -> cuFuncSetAttribute` Sanitizer Warnings via `jit_fn.warmup(...)` (Phase 7.1, L4)**:
   - *Result*: In Phase 4 & Phase 6, `compute-sanitizer --tool memcheck` on Triton 3.9.0 passed with 0 project-kernel memory errors but logged non-fatal `CUDA_ERROR_INVALID_VALUE` API warnings inside Triton 3.9's `cuda_utils.so:loadBinary` whenever `bind_compiled_kernel` warmed up via Python `compiled[grid_3]`. Switching `fast_launch_cubin` cache misses to compile directly via `jit_fn.warmup(...)` and load CUBINs through C++ `CubinKernel.fast_dispatch` reduced `compute-sanitizer --tool memcheck` to **`exit_code=0`, `error_summaries=[0]`, 20/20 passed, 0 warnings**.

---

## 5. Phase 6 & Phase 5 End-to-End Real-GPU Results (NVIDIA L4 `sm_89`)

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

## 6. Phase 7 Unified Inference Engine (`215b8e6`, NVIDIA L4 `sm_89`, Dual-Env)

Same physical NVIDIA L4 (`sm_89`, 23.6 GB VRAM, driver `580.82.07`), commit `215b8e6`, comparing locked `uv.lock` (**PyTorch 2.8.0 + Triton 3.4.0 + CUDA 12.8**) against isolated `.venv-triton39` (**PyTorch 2.15.0 + Triton 3.9.0 + CUDA 13.2**). Zero precision tolerances relaxed (`uv.lock`, `pyproject.toml`, `policy.py`, `validation.py` zero-diff vs `v2.0`).

Sources: `local-data/downloads/phase7-l4-triton340-summary.json`, `phase7-l4-triton39-summary.json`, `phase7-l4-e2e-qwen25-05b.json`, `phase7-l4-e2e-deepseek-mla.json`.

### 6.1 Track 1 · Head-Grouped Tensor Core Serving Attention & KV Cache

| Workload / Shape | Protocol | Triton 3.4.0 (L4) | Triton 3.9.0 (L4) | Speedup / Accuracy / BW |
| :--- | :---: | :---: | :---: | :--- |
| **GQA Paged Decode** (`B=1, Hq=14, Hkv=2, N=2048, D=64, BS=32`) | Graph | **`6.35 µs`** (`165.2 GB/s`) | **`5.84 µs`** (`179.7 GB/s`) | **`1.581×` / `1.702×`** vs contig SDPA (`8.50×` / `7.91×` vs 1-split), `max_abs=6.10e-5` |
| **GQA Paged FP8 KV** (`B=1, N=2048`) & **Window `W=256`** | Graph | **`6.14 µs`** / **`5.32 µs`** | **`5.63 µs`** / **`4.92 µs`** | FP8 vs SDPA: **`1.633×` / `1.764×`** (2× KV saved); Window: `1.19×` vs full |
| **GQA Paged Decode** (`B=1, N=8192, BS=32`) | Graph | **`11.26 µs`** (`372.4 GB/s`) | **`10.33 µs`** (`405.9 GB/s`) | **`1.636×` / `1.774×`** vs SDPA (`18.58×` / `17.32×` vs 1-split), `max_abs=3.05e-5` |
| **GQA Paged FP8 KV** (`B=1, N=8192, BS=32`) | Graph | **`10.85 µs`** (`1.698×` SDPA) | **`9.73 µs`** (**`1.884×`** SDPA) | `max_abs=3.05e-5`, **2.0×** KV VRAM reduction |
| **GQA Paged Decode** (`B=8, N=2048, BS=32`) | Graph | **`18.84 µs`** (`445.2 GB/s`) | **`16.49 µs`** (**`508.8 GB/s`**) | **`1.076×` / `1.211×`** vs SDPA (FP8 KV: `1.094×` / `1.175×`) |
| **DeepSeek-MLA Paged Decode** (`B=1, H=16, Dc=128, Dr=64, N=2048 / 8192`) | Graph | **`6.45 µs`** / **`10.14 µs`** (`310.3 GB/s`) | **`6.14 µs`** / **`9.32 µs`** (`337.6 GB/s`) | `max_abs=1.22e-4`; FP8 KV: `6.66 / 10.65 µs` (T3.4), `6.14 / 9.63 µs` (T3.9) |
| **Contiguous GQA** (Prefill-512 / Prefill-2048 / Decode-2048) | Graph | **`1.048×`** / **`1.046×`** / **`1.750×`** (`5.73 µs`) | **`1.026×`** / **`1.064×`** / **`1.963×`** (`5.53 µs`) | Prefill-2048 Event also **`1.165×`** (T3.4) / **`1.003×`** (T3.9) vs SDPA |
| **`reshape_and_cache_paged`** (`T=512, H_kv=8, D=128, BS=32`) | Event | **`31.95 µs`** vs `25.27 ms` (**`791.0×`**) | **`29.90 µs`** vs `24.50 ms` (**`819.5×`**) | `exact_match = true` (bit-exact) |

### 6.2 Track 2 · Unified Tensor Core HMMA Decode GEMV, Small-M & W8A16 FP8

| Case (`M×K×N`) | Protocol | FP16 Triton vs cuBLAS (T3.4 / T3.9) | W8A16 FP8 vs FP16 cuBLAS (T3.4 / T3.9) | Triton Effective BW (FP16 Graph) |
| :--- | :---: | :---: | :---: | :---: |
| `qwen05b-up-m1` (`1×896×4864`) | Graph | **`1.306×`** (`8.70 µs`) / **`1.388×`** (`8.19 µs`) | **`1.018×`** (`11.16 µs`) / **`1.037×`** (`10.96 µs`) | `1,003` / `1,065 GB/s` (L2-resident) |
| `qwen05b-down-m1` (`1×4864×896`) | Graph | **`1.316×`** (`10.04 µs`) / **`1.592×`** (`8.29 µs`) | **`1.112×`** (`11.88 µs`) / **`1.358×`** (`9.73 µs`) | `870` / `1,052 GB/s` (L2-resident) |
| `llama1b-up-m1` (`1×2048×8192`) | Graph | **`2.047×`** (`21.91 µs`) / **`2.269×`** (`19.76 µs`) | **`1.475×`** (`30.41 µs`) / **`1.537×`** (`29.18 µs`) | **`1,532` / `1,699 GB/s`** (L2-resident) |
| `llama8b-proj-m1` (`1×4096×4096`) | Graph | **`1.834×`** (`23.45 µs`) / **`1.941×`** (`22.53 µs`) | **`1.126×`** (`38.20 µs`) / **`1.173×`** (`37.27 µs`) | **`1,432` / `1,490 GB/s`** (L2-resident) |
| `llama8b-up-m1` (`1×4096×14336`, >L2 HBM) | Graph | **`1.065×`** (`486.3 µs`) / **`1.053×`** (`494.1 µs`) | **`1.881×`** (`275.4 µs`) / **`1.893×`** (`274.7 µs`) | `241.6` / `237.8 GB/s` (~100% HBM roof) |
| Small-M `M=4 / 8 / 16` (`qwen05b` / `llama1b` / `llama8b`) | Graph | **`1.310× / 1.498× / 1.368×`** (T3.4) · **`1.378× / 1.681× / 1.471×`** (T3.9) | `1.036× / 1.147× / 0.949×` (T3.4) · `1.127× / 1.226× / 0.978×` (T3.9) | `max_abs = 0.0` (FP16) |
| Fused `gemv_swiglu`: `qwen05b-ffn-m1` | Event / Graph | **`1.523×` / `1.701×`** (T3.4) · **`1.527×` / `1.976×`** (T3.9) | **`1.477×` / `1.412×`** (T3.4) · **`1.456×` / `1.627×`** (T3.9) | `max_abs=1.91e-6` |
| Fused `gemv_swiglu`: `llama1b-ffn-m1` | Event / Graph | **`1.054×` / `1.062×`** (T3.4) · **`1.063×` / `1.077×`** (T3.9) | **`4.866×` / `5.855×`** (T3.4) · **`4.832×` / `5.779×`** (T3.9) | `max_abs=9.54e-7` |

### 6.3 Track 3 · Persistent FP16 & Ada `sm_89` 0-Spill FP8 GEMM (`BK=128, warps=8, stages=3`)

| Shape | Kernel / Precision | Protocol | Triton 3.4.0 (L4) | Triton 3.9.0 (L4) | SASS & Accuracy |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`1024³`** | Persistent FP16 / Ada FP8 (`e4m3fn`) | Graph | `0.870×` / **`1.457×`** (`81.28 TFLOPS`) | **`1.021×`** / **`1.299×`** (`71.33 TFLOPS`) | FP16 `max_abs=0.0`; FP8 `max_abs=0.0117` |
| **`2048³`** | Persistent FP16 / Ada FP8 (`e4m3fn`) | Graph | `0.929×` / **`1.837×` (`140.76 TFLOPS`)** | `0.997×` / **`1.328×` (`95.11 TFLOPS`)** | `0 spills` (both), FP8 Event **`1.491×`** (T3.4) / **`1.180×`** (T3.9) |
| **`4096³`** | Persistent FP16 | Event / Graph | `0.966×` / **`0.996×`** (`2.639 ms`) | **`1.022×` / `1.061×`** (`2.677 / 2.783 ms`) | `0 spills`, `max_abs=0.0` |
| **`4096³`** | **Ada FP8 (`e4m3fn`)** | Event / Graph | **`2.290×` (`120.92`) / `2.826×` (`147.82 TFLOPS`)** *(sweep peak `148.31 TFLOPS`)* | **`1.967×` (`98.86`) / `2.076×` (`96.63 TFLOPS`)** *(sweep peak `98.54 TFLOPS`)* | **`205 / 255 regs, 0 spills, LDG_128=24`** (`max_abs=0.0234`) |

### 6.4 Track 4 · Liger-Level LLM Fused Suite v2 & Track 5 · 0-Spill Backward Autograd

| Workload / Shape | Protocol | Dtype | Triton 3.4.0 (L4) | Triton 3.9.0 (L4) | Highlight |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `rmsnorm` (`2048×1024` / `2048×4096`) | Event / Graph | FP16 | `2.245× / 11.233×` · **`20.91× / 66.93×`** | `2.239× / 9.476×` · **`19.35× / 62.67×`** | `26 / 24 regs, 0 spills, MUFU.RSQ=1` |
| `residual_rmsnorm` (`2048×1024` / `2048×4096`) | Event / Graph | FP16 | `2.018× / 8.221×` · `4.680× / 5.075×` | `2.011× / 7.260×` · `4.670× / 4.915×` | `30 / 29 regs, 0 spills` |
| `swiglu` / `swiglu_packed` (`2048×2816`) | Graph | FP16 | **`2.217×`** / **`4.153×`** (`14.75 µs`) | **`2.204×`** / **`4.336×`** (`15.56 µs`) | `warps=4` unlocked `LDG.128=2`, `MUFU.EX2=8` |
| `swiglu` / `swiglu_packed` (`2048×8192`) | Event / Graph | FP16 | `1.563× / 1.634×` · `1.652× / 1.691×` | `1.606× / 1.548×` · `1.641× / 1.687×` | `30 / 28 regs, 0 spills` |
| `rope_2d` (`1×16×1024×64`) / `rope_and_cache_512` | Event / Graph | FP16 | **`2.728× / 7.297×`** · **`6.122× / 11.387×`** | **`2.495× / 6.778×`** · **`5.515× / 10.624×`** | `38–56 regs, 0 spills, LDG.128=6–10` |
| `fused_linear_ce` (`M=2048, H=1024, V=32000, chunk=256`) | Peak VRAM | FP16 | **`330.63 MB`** vs `876.0 MB` (**`-545.37 MB, 2.65×`**) | **`322.50 MB`** vs `876.0 MB` (**`-553.50 MB, 2.72×`**) | `block_v=4096`, exact autograd gradients |
| **Track 5 · `attn-bwd-causal-256` / `512`** | Event | FP16 | **`1.865×`** (`0.125 ms`) / **`1.854×`** (`0.129 ms`) | **`1.868×`** (`0.141 ms`) / **`1.797×`** (`0.144 ms`) | `dkdv` & `dq` **`0 spills`** on both (`stages=1` on T3.4, `stages=2` on T3.9) |
| **Track 5 · `attn-bwd-causal-256` / `512`** | Event | BF16 | **`1.919×`** (`0.125 ms`) / **`1.798×`** (`0.132 ms`) | **`1.840×`** (`0.142 ms`) / **`1.773×`** (`0.144 ms`) | `HMMA=288/192, MUFU.EX2=96/64, atomic_ops=0` |
| **Track 5 · `gemm-gelu-bwd-256` / `1024`** | Event | FP16 | **`1.817×`** (`0.170 ms`) / **`1.785×`** (`0.178 ms`) | **`1.646×`** (`0.208 ms`) / **`1.648×`** (`0.213 ms`) | `0 spills, MUFU.TANH=32, atomic_ops=0` |
| **Track 5 · `gemm-gelu-bwd-256` / `1024`** | Event | BF16 | **`1.800×`** (`0.170 ms`) / **`1.757×`** (`0.180 ms`) | **`1.670×`** (`0.201 ms`) / **`1.666×`** (`0.209 ms`) | All 8/8 FP16+BF16 backward cases ≥`1.65×` |

### 6.5 Track 6 · End-to-End Full-Model LLM Inference (`prompt=512, decode=32`, C++ `CubinSequence`)

| Model & Mode | Protocol | Precision | Triton 3.4.0 (L4) | Triton 3.9.0 (L4) | Parity / VRAM Note |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`qwen2.5-0.5b`** (24L Standard, 289k `CubinSequence`) | Event TPOT | FP16 | **`2.833 ms`** vs `11.963 ms` (**`4.223×`**; `phase5_e2e`: `4.356×`) | **`2.722 ms`** vs `12.698 ms` (**`4.665×`**) | `decode_max_abs=0.0078` *(Phase 5 was `45.74 ms / 0.27×` → **16.2× faster**)* |
| **`qwen2.5-0.5b`** (24L Standard, 289k `CubinSequence`) | Graph TPOT | FP16 | **`2.622 ms`** vs `2.896 ms` (**`1.104×`**) | **`2.502 ms`** vs `2.898 ms` (**`1.158×`**) | Auto-enabled transparently in `GQALM.forward` |
| **`qwen2.5-0.5b`** (24L Standard, 289k `CubinSequence`) | Event / Graph | W8A16 FP8 | **`1.923 ms` (`6.222×`)** / **`1.712 ms` (`1.692×`)** | **`1.823 ms` (`6.966×`)** / **`1.603 ms` (`1.808×`)** | vs FP16 PyTorch baseline |
| **`qwen2.5-0.5b`** (24L Modern: RMSNorm+RoPE+SwiGLU) | Event TTFT | FP16 | **`17.666 ms`** vs `33.132 ms` (**`1.875×`**) | **`18.477 ms`** vs `34.844 ms` (**`1.886×`**) | `prefill_max_abs=0.0146–0.0156` |
| **`qwen2.5-0.5b`** (24L Modern, 289k `CubinSequence`) | Event / Graph | FP16 | **`3.780 ms` (`8.639×`)** / **`3.576 ms` (`1.416×`)** | **`3.622 ms` (`9.321×`)** / **`3.409 ms` (`1.429×`)** | `decode_max_abs=0.0083–0.0088` |
| **`qwen2.5-0.5b`** (24L Modern, 289k `CubinSequence`) | Event / Graph | W8A16 FP8 | **`2.452 ms` (`13.320×`)** / **`2.243 ms` (`2.258×`)** | **`2.285 ms` (`14.773×`)** / **`2.064 ms` (`2.359×`)** | Single C++ call launches all 289 kernels |
| **`deepseek-mla-lite`** (12L, 181k `CubinSequence`) | Event TTFT | FP16 | **`9.668 ms` (`1.347×`)** (`phase5_e2e`: `9.058 ms / 1.373×`) | **`9.595 ms` (`1.396×`)** | **`-42.44 MB`** Peak VRAM (`444.45 → 402.01 MB`) |
| **`deepseek-mla-lite`** (12L, 181k `CubinSequence`) | Event / Graph | FP16 | **`1.647 ms` (`5.525×`)** / **`1.514 ms` (`1.131×`)** | **`1.537 ms` (`7.004×`)** / **`1.400 ms` (`1.188×`)** | `decode_max_abs=0.0059–0.0068` |
| **`deepseek-mla-lite`** (12L, 181k `CubinSequence`) | Event / Graph | W8A16 FP8 | **`1.199 ms` (`7.587×`)** / **`1.061 ms` (`1.614×`)** | **`1.073 ms` (`10.037×`)** / **`0.934 ms` (`1.782×`)** | Auto-enabled transparently in `DeepSeekMLALM.forward` |

---

## 7. Phase 8 / 8.1b External Reference Library Benchmarks (`f471a73`, NVIDIA L4 `sm_89`, Dual-Env)

Same physical NVIDIA L4 (`sm_89`, 23.6 GB VRAM, 58 SMs, 48 MB L2, 72W TDP), commit `f471a73`, evaluating our pure Triton kernels head-to-head against **external reference libraries** on the exact same GPU under **BOTH Cold-L2 (64 MB L2 flush before every timed iteration)** and **Hot-L2 (CUDA Graph)**:
- **NVIDIA cuBLASLt FP8 (`torch._scaled_mm`)** vs register-lean `_gemm_fp8` and DeepSeek-V3 Blockwise FP8 (`1×128` × `128×128`)
- **FlashInfer 0.7.6.post1 (`BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True)`)** & contiguous SDPA vs wave-quantized Split-KV GQA/MLA Paged Decode
- **Liger-Kernel (`LigerFusedLinearCrossEntropyLoss` & `LigerRMSNorm`)** & **`torch.compile(mode="max-autotune-no-cudagraphs")`** vs single-pass Vocab-Tiled Flash Linear+CE (`V=32000` & Llama-3 `V=128256`), RMSNorm, and SwiGLU
- **`torch.compile(mode="reduce-overhead")`** & PyTorch Eager CUDA Graph vs Full-Model E2E Prefill + Decode (`qwen2.5-0.5b` Standard/Modern, 8B-scale HBM-bound `llama3-8b-4l`, `deepseek-mla-lite`)

Sources: `local-data/downloads/phase8-l4-triton340-summary.json` & `local-data/downloads/phase8-l4-triton39-summary.json`.

### 7.1 Arena 0 · Measured Silicon Roofline Calibration

| Measured Silicon Floor / Ceiling | Triton 3.4.0 (`torch 2.8.0 / cu128`) | Triton 3.9.0 (`torch 2.15.0 / cu132`) |
| :--- | :---: | :---: |
| **Measured HBM Copy SOL** (`256 MB` Cold-L2 `dst.copy_(src)`) | **`229.95 GB/s`** | **`230.46 GB/s`** |
| **cuBLAS FP16 `4096³` SOL** (Cold-L2 / Sustained Graph) | `59.81` / `48.63 TFLOPS` | `70.34` / `46.49 TFLOPS` |
| **cuBLASLt FP8 `4096³` SOL** (`torch._scaled_mm`, Cold / Graph) | `99.64` / `132.89 TFLOPS` | `91.62` / `101.04 TFLOPS` *(72W TDP sustained)* |

### 7.2 Arena 1 · FP8 GEMM vs cuBLASLt FP8 (`torch._scaled_mm`) & DeepSeek-V3 Blockwise FP8

| Shape | Protocol | Triton 3.4.0 (`TFLOPS` / `% of cuBLASLt`) | Triton 3.9.0 (`TFLOPS` / `% of cuBLASLt`) | vs FP16 cuBLAS (T3.4) / `max_abs vs LT` |
| :--- | :---: | :---: | :---: | :---: |
| `1024×1024×1024` *(honest small-shape gap)* | Cold / Graph | `28.34` (`40.5%`) / `82.89` (`81.4%`) | `30.84` (`47.1%`) / `45.00` (`52.1%`) | `0.84× / 1.62×` · `0.000244` |
| **`2048×2048×2048`** | Cold / Graph | **`106.86` (`139.5%`) / `139.11` (`101.9%`)** | **`94.25` (`127.0%`) / `101.62` (`110.0%`)** | **`1.83× / 2.04×`** · `0.000427` |
| **`4096×4096×4096`** | Cold / Graph | **`118.46` (`125.7%`) / `111.79` (`105.9%`)** | **`93.14` (`116.7%`)** / `90.37` (`90.8%`) | **`2.35× / 2.32×`** · `0.000397` (`QMMA=64`, `0 spills`) |
| **`llama8b-prefill` (`512×4096×14336`)** | Cold / Graph | **`101.07` (`124.1%`) / `83.93` (`107.9%`)** | **`85.60` (`113.8%`) / `70.61` (`100.6%`)** | **`2.04× / 1.80×`** · `0.000397` |
| **`llama8b-ffn` (`4096×4096×14336`)** | Cold / Graph | **`94.75` (`101.8%`)** / `94.71` (`93.3%`) | `78.65` (`81.7%`) / `78.10` (`84.9%`) | **`1.67× / 1.72×`** · `0.000427` |
| **DeepSeek-V3 Blockwise FP8 (`2048³`)** | Cold / Graph | `61.01` / **`118.73 TFLOPS`** | `45.96` / `67.51 TFLOPS` | **`23.10×` max_abs (`22.54×` RMSE)** vs per-tensor outliers |
| **DeepSeek-V3 Blockwise FP8 (`4096³`)** | Cold / Graph | **`96.35` / `90.53 TFLOPS`** | **`81.69` / `79.95 TFLOPS`** | **`24.63×` max_abs (`26.01×` RMSE)**, `QMMA=64`, `0 spills` |

### 7.3 Arena 2 · Wave-Quantized Serving Attention vs FlashInfer 0.7.6.post1 (TC) & SDPA

Wave-quantized Split-KV minimizes `ceil((B*Hkv*s)/SMs) * ceil(blocks/s) + penalty` (e.g., `s=7` → `56` CTAs on 58 SMs for `B=1, Hkv=8`, avoiding the `64`-CTA 6-block tail wave; `s=8` → `512` CTAs = `98%` SM util for `B=32, Hkv=2`).

| Shape (`KV FP16 MB`) | Cold-L2 Triton FP16 / FP8 (T3.4) | Cold-L2 vs **FlashInfer TC** | Graph Triton FP16 / FP8 (T3.4 · T3.9) | Graph vs **FlashInfer TC** (T3.4) / vs **SDPA** |
| :--- | :---: | :---: | :---: | :---: |
| `B=1, Hq=14, Hkv=2, N=2048, D=64` (`1 MB`) | `20.48 / 17.41 µs` *(T3.9: `17.41 µs`)* | **`1.000×` FP16** (`20.48 µs`) · **`1.176×` FP8** | **`6.35 / 6.04 µs`** · `6.35 / 5.73 µs` | **`1.113×` FP16 / `1.169×` FP8** (`7.07 µs`) · `max_abs=8e-6` |
| `B=1, Hq=14, Hkv=2, N=8192, D=64` (`4 MB`) | **`36.86 / 32.77 µs`** *(T3.9: `33.79 µs`)* | **`1.028×` FP16** (`37.89 µs`) · **`1.156×` FP8** | `11.26 / 10.85 µs` · **`10.34 / 9.83 µs`** | `0.945× / 0.981×` (`10.65 µs`) · **`1.76×–1.85×` SDPA** |
| `B=1, Hq=32, Hkv=8, N=8192, D=128` (`32 MB`) | **`190.46 / 109.57 µs`** (`76.6%` SOL) | **`1.043×` FP16** (`198.66 µs`) · **`1.813×` FP8** | `44.34 / 40.44 µs` · **`36.45 / 35.84 µs`** | `0.589×` Graph vs FI (`26.11 µs`)* · T3.9 **`1.073×` SDPA** |
| `B=8, Hq=32, Hkv=8, N=2048, D=128` (`64 MB > L2`) | **`377.86 / 199.68 µs`** (`77.2%` SOL) | **`1.003×` FP16** (`378.88 µs`) · **`1.897×` FP8** | **`273.41 / 46.18 µs`** · `272.69 / 49.56 µs` | **`0.993×` FP16 / `5.876×` FP8** (`271.36 µs`) · `max_abs=1.5e-5` |
| `B=32, Hq=14, Hkv=2, N=2048, D=64` (`32 MB`) | `201.73 / 108.54 µs` (`72.3%` SOL) | `0.964×` FP16 (`194.56 µs`) · **`1.793×` FP8** | **`30.31 / 31.54 µs`** · `31.33 / 30.92 µs` | `0.848×` vs FI (`25.70 µs`) · **`1.49×–1.65×` SDPA** (`1,107 GB/s`) |
| **DeepSeek-MLA Paged** (`N=2048 / 8192 / 16384`) | `18.43 / 30.72 / 48.13 µs` *(T3.9: `16.38 / 28.67 / 45.06 µs`)* | `60.6%` HBM SOL at `N=16384` | **`7.37 / 10.75 / 14.34 µs`** · **`7.17 / 9.93 / 13.11 µs`** | **`480.0 GB/s`** at `N=16384` (FP8 KV `13.93 µs`) |

*\*Honest gap*: On L2-resident `D=128` Hot-L2 Graph (`B=1, N=8192`), FlashInfer's hand-written C++/CUDA async-copy kernel (`26.11 µs`) leads our pure Triton kernel (`44.34 µs` T3.4 / `36.45 µs` T3.9), whereas under true Cold-L2 HBM serving our Triton kernel beats FlashInfer (`1.043×` FP16 / `1.813×` FP8).

### 7.4 Arena 3 · Vocab-Tiled Flash Linear+CE, RMSNorm & SwiGLU vs Liger-Kernel & `torch.compile`

| Workload / Shape | Triton (T3.4 · T3.9) | PyTorch Materialized / Eager | **Liger-Kernel** | **`torch.compile(max-autotune)`** | Parity & Memory / SOL |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Flash Linear+CE (`V=32,000`)** | **`13.24 ms` · `13.79 ms`** | `16.75 ms` (`1.265×`) · `16.88 ms` (`1.224×`) | `34.79 ms` (**`2.627×`**) · `34.95 ms` (**`2.534×`**) | — | **`177.0 vs 816.5 MB` (`4.61×`, `-639.5 MB`)**, `loss_err=0.0` |
| **Flash Linear+CE (`V=128,256`, Llama-3)** | **`51.50 ms` · `53.79 ms`** | `70.12 ms` (`1.362×`) · `70.72 ms` (`1.315×`) | `297.82 ms` (**`5.783×`**) · `298.06 ms` (**`5.541×`**) | — | **`553.0 vs 3,260.5 MB` (`5.90×`, `-2.71 GB`)**, `loss_err=0.0, gw_err=0.0` |
| **RMSNorm (`2048×4096`)** Cold / Graph | **`99.3 / 17.6 µs`** · **`95.2 / 18.0 µs`** | `1007.6 / 956.4 µs` | **`1.021× / 1.029×`** · `0.989× /` **`1.011×`** | **`1.433× / 1.517×`** · **`1.441× / 1.165×`** | `0 spills, MUFU.RSQ=1` |
| **SwiGLU Packed (`2048×14336`, 176 MB)** Cold | **`770.1 µs` · `761.9 µs`** | `4.797 ms` (**`6.23×`**) · `4.764 ms` (**`6.25×`**) | — | `766.0 µs` (`0.995×`) · `754.7 µs` (`0.991×`) | **`228.8 / 231.2 GB/s` = `99.5%–100.3%` HBM SOL** |

### 7.5 Arena 4 & Arena 5 · Cold-L2 Decode GEMV & Full-Model E2E vs `torch.compile(reduce-overhead)`

- **Cold-L2 Decode GEMV (`BN=128` 128B FP8/FP16 Coalescing on 8B FFN)**:
  - `qwen05b-qkv-m1` (`2.0 MB`): Single-kernel `BN=16` recovered Graph from `0.733×` → **`1.070×`** (T3.9) / `0.881×` (T3.4), Cold-L2 `0.950×–0.952×`.
  - `llama1b-up-m1` (`32 MB`): Cold-L2 **`1.059× / 1.043×`** FP16 (`76.9%` SOL), **`2.000× / 1.949×`** W8A16; Graph **`1.866× / 2.125×`** FP16.
  - `llama8b-up-m1` (`112 MB > L2`): Cold-L2 **`190.5 / 194.1 GB/s` (`82.8% / 84.2%` of measured HBM SOL)**, W8A16 Cold **`1.707× / 1.693×`** (`342 / 340 µs`), Graph FP16 **`1.117× / 1.135×`**, W8A16 **`2.107× / 2.124×`**.
  - `llama8b-down-m1` (`112 MB > L2`): Cold-L2 **`187.7 / 191.2 GB/s` (`81.6% / 82.9%` SOL)**, W8A16 Cold **`1.773× / 1.752×`**, Graph W8A16 **`1.870× / 1.845×`**.
- **Full-Model E2E (`CubinSequence` Prefill + Decode vs Eager, Graph & `torch.compile(reduce-overhead)`)**:
  - **`qwen2.5-0.5b` (24L Standard, `prompt=512`)**: Prefill TTFT **`6.05 ms` (`2.054×` Eager, `1.228×` compile)** (T3.4) & **`6.81 ms` (`1.894×` Eager, `1.799×` compile)** (T3.9) *(was `0.756×` in Phase 7.2)*; Decode Graph FP16 **`2.58 / 2.43 ms` (`1.138× / 1.207×` vs Torch Graph)**, W8A16 **`1.90 / 1.84 ms` (`1.544× / 1.593×`)**.
  - **`qwen2.5-0.5b` (24L Modern, `prompt=512`)**: Prefill TTFT **`10.45 ms` (`3.171×` Eager, `1.488×` compile)** (T3.4) & **`10.18 ms` (`3.463×` Eager, `0.991×` compile)** (T3.9); Decode Event FP16 **`8.715× / 9.802×`**, W8A16 **`12.431× / 13.955×`**; Decode Graph FP16 **`3.54 / 3.35 ms` (`1.420× / 1.447×`)**, W8A16 **`2.46 / 2.33 ms` (`2.044× / 2.079×`)**.
  - **`llama3-8b-4l` (4L Modern, HBM-Bound 8B, `prompt=256`)**: Prefill TTFT **`13.29 ms` (`1.057×` Eager, `0.978×` compile)** (T3.4) & **`13.69 ms` (`1.051×` Eager, `0.930×` compile)** (T3.9); Decode Graph FP16 **`7.33 / 7.29 ms` (`1.067×` vs Torch Graph, `1.058× / 1.082×` vs compile)**, W8A16 **`4.23 / 4.24 ms` (`1.851× / 1.836×` vs Torch Graph, `1.834× / 1.861×` vs compile)**.
  - **`deepseek-mla-lite` (12L)**: Decode Graph FP16 **`1.50 / 1.39 ms` (`1.152× / 1.213×`)**, W8A16 **`1.05 / 0.95 ms` (`1.634× / 1.774×`)**.
  - *Methodological note*: During Decode, PyTorch Inductor logged `skipping cudagraphs due to mutated inputs` on in-place KV-cache updates under `torch.compile(mode="reduce-overhead")`, making PyTorch Eager CUDA Graph (`torch_eager_graph_ms`) the stricter CUDA-Graph baseline; our Triton engine beats both.

---

## 8. Phase 9 / 9.1 Full-Stack GPU Operator Suite (`c1bbeab`, NVIDIA L4 `sm_89`, Dual-Env)

Same physical NVIDIA L4 (`sm_89`, 23.6 GB VRAM, 58 SMs, 48 MB L2, 72W TDP, Driver `580.82.07`), commit `c1bbeab`, evaluating both **Part A (Core Suite vs cuBLASLt FP8, LIVE FlashInfer 0.7.7 TC, Liger-Kernel & `torch.compile`)** and **Part B (6 Additional Operator Families: MoE, W4A16 INT4, Mamba-2 SSD, LLM Vocab Sampling `V=32K/128K`, Qwen3/Gemma-3 QK-Norm+RoPE+Cache & Fused Prefill `GEMM+SwiGLU`, and Fused AdamW)** across **Triton 3.4.0 (`torch 2.8.0+cu128`)** and **Triton 3.9.0 (`torch 2.15.0+cu132`)**.

Sources: `local-data/downloads/phase9-l4-triton340-summary.json` & `local-data/downloads/phase9-l4-triton39-summary.json`. Measured HBM Copy SOL: **`230.05 GB/s` (T3.4)** / **`230.66 GB/s` (T3.9)**.

### 8.1 Part A · Zero-Weakness Core Upgrades (Arenas 1–5 vs Phase 8.1b)

| Arena / Case | Protocol | Triton 3.4.0 (`c1bbeab`) | Triton 3.9.0 (`c1bbeab`) | Key Improvement vs Phase 8.1b |
| :--- | :---: | :---: | :---: | :--- |
| **A1 · FP8 `1024³` vs cuBLASLt** | Cold / Graph | `49.93` (`69.3%`) / **`103.82 TF` (`100.0%`)** | `47.66` (`70.5%`) / `53.64 TF` (`61.1%`) | Graph jumped `81.4% → 100.0%` (T3.4) via `64×128×128, st=2, non-persistent` |
| **A1 · FP8 `2048³` / `4096³` vs cuBLASLt** | Cold / Graph | **`131.0% / 102.5%`** · **`122.7% / 106.3%`** | **`128.4% / 124.1%`** · **`106.2%`** `/ 87.1%` | Sustained `102%–131%` of cuBLASLt on T3.4 (`0 spills`) |
| **A1 · FP8 `llama8b-ffn` / `prefill`** | Cold / Graph | **`101.6%`** `/ 95.0%` · **`125.7% / 107.3%`** | `85.4% / 81.9%` · **`115.4% / 102.4%`** | `128×256×64` (T3.4) lifted `llama8b-ffn` Graph `93.3% → 95.0%` |
| **A2 · GQA `B=1, N=2048/8192, D=64`** | Cold / Graph vs **FI 0.7.7** | **`1.053× / 1.095×`** · **`1.086× / 1.072×`** | `18.4 / 7.2 µs` · `33.8 / 10.4 µs` | `N=8192` Graph flipped `0.945× → 1.072×` vs FlashInfer 0.7.7 TC |
| **A2 · GQA `B=1, N=8192, D=128` (32 MB)** | Cold / Graph vs **FI 0.7.7** | **`1.026× / 1.081×`** (`193.5 / 24.2 µs`) | `191.5 / 24.5 µs` (`76.0%` SOL) | Multi-CTA wave occupancy flipped Graph **`0.589× → 1.081×`** (+83.5%) |
| **A2 · GQA `B=32, N=2048, D=64` (32 MB)** | Cold / Graph vs **FI 0.7.7** | `0.984×` / **`1.033×`** (`197.6 / 24.5 µs`) | `194.6 / 23.0 µs` (`74.8%` SOL) | `num_warps=2, stages=2` flipped Graph **`0.848× → 1.033×`** vs FlashInfer |
| **A2 · GQA `B=8, N=2048, D=128` (64 MB)** | Cold / Graph vs **FI 0.7.7** | **`1.005×`** / `0.998×` (`376.8 / 271.9 µs`) | `375.8 / 272.0 µs` (`77.4%` SOL) | Cold beats FI, Graph ties FI within 0.2% |
| **A3 · Flash Linear+CE (`V=32K / 128K`)** | Fwd+Bwd vs **Liger** | **`2.862× / 6.016×`** (`12.11 / 49.40 ms`) | **`2.542× / 5.739×`** (`13.67 / 51.86 ms`) | **`-2.71 GB` (`5.90×`)**, `loss_max_abs=0.0, gw_max_abs=0.0` |
| **A3 · RMSNorm & SwiGLU (`176 MB`)** | Cold / Graph vs compile | RMS **`1.388× / 1.494×`** · Swi `0.993× /` **`1.020×`** | RMS **`1.435× / 1.454×`** · Swi `0.999× / 0.992×` | Removing `evict_first` flipped SwiGLU Graph `0.948× → 1.020×` (T3.4) |
| **A4 · Decode GEMV (`up/down/proj`)** | Cold / Graph vs cuBLAS | `qwen-down` **`1.018×/1.320×`**, `proj` **`1.033×/1.687×`** | `qwen-down` **`1.037×/1.376×`**, `proj` **`1.017×/1.523×`** | `qwen05b-down` (`ks=2`) & `llama8b-proj` (`bk=32`) beat cuBLAS in Cold+Graph |
| **A5 · E2E `qwen2.5-0.5b` Modern Prefill** | Event TTFT vs compile | **`9.11 ms` (`3.662×` Eager / `1.655×` compile)** | **`9.25 ms` (`3.776×` Eager / `1.061×` compile)** | Fused `BM=128, BN=64, BK=32` Prefill SwiGLU flipped T3.9 `0.991× → 1.061×` |
| **A5 · E2E `llama3-8b-4l` Modern** | TTFT / Decode Graph | TTFT **`1.007×`** T (`0.937×` c) · Dec **`1.057×` FP16 / `1.834×` W8** | TTFT **`1.023×`** T (`0.932×` c) · Dec **`1.084×` FP16 / `1.851×` W8** | Prefill jumped `+28%` vs Phase 9.0 (`0.73× → 0.937×` vs compile) |

### 8.2 Part B · 6 Additional Operator Families (Arenas 7–12)

| Arena / Operator | Workload / Shape | Triton 3.4.0 (`Cold / Graph`) | Triton 3.9.0 (`Cold / Graph`) | Speedup vs Baseline & Precision |
| :--- | :--- | :---: | :---: | :--- |
| **A7 · `moe_topk_gating`** | Mixtral `E=8,k=2` / Qwen3 `E=64,k=8` / DeepSeek `E=128,k=8` | `6.1 / 2.4 µs` · `12.3 / 8.1 µs` · `12.3 / 7.9 µs` | **`5.1 / 2.25 µs`** · **`9.2 / 6.25 µs`** · **`9.2 / 5.73 µs`** | **`1.75×–3.40×` Cold / `1.96×–5.50×` Graph vs `torch.compile`** (`2.56×–7.32×` vs Eager) |
| **A7 · `fused_moe_ffn`** | Mixtral-8x7B (`M=128, E=8, k=2`) | FP16 `2.46 ms` / W8 **`1.67 ms`** Cold | FP16 `2.48 ms` / W8 **`1.69 ms`** Cold | **`1.22×–1.30×` (FP16)** / **`1.81×–1.92×` (W8A16)** vs PyTorch, `max_abs=1.2e-4` |
| **A7 · `fused_moe_ffn`** | Qwen3-MoE Prefill (`M=256, E=32, k=4`) & Decode (`M=16`) | FP16 `1.36 / 1.25 ms` · W8 **`0.98 / 0.92 ms`** | FP16 `1.37 / 1.25 ms` · W8 **`0.99 / 0.96 ms`** | **`7.64×–8.83×` (FP16)** / **`10.39×–12.18×` (W8A16)** vs PyTorch (`max_abs <= 1.2e-4`) |
| **A8 · `matmul_w4a16`** | `llama8b-proj-m1` (`1×4096×4096`, `8.25 vs 32 MB`) | **`66.6 µs` (`2.86×`) / `41.8 µs` (`1.032×`)** | **`60.4 µs` (`3.08×`) / `29.5 µs` (`1.583×`)** | **`40.0×–44.2×`** vs dequant+mm, `max_abs=3.1e-5` (zero gaps in Cold & Graph!) |
| **A8 · `matmul_w4a16`** | `llama8b-up/down-m1` & `up-m32` (`28.9 vs 112 MB`) | **`188–212 µs` (`2.87×–3.10×`) / `98–183 µs` (`2.50×–4.68×`)** | **`178–198 µs` (`3.02×–3.32×`) / `94–102 µs` (`4.53×–5.26×`)** | **`47.4×–56.1×`** vs dequant+mm, `62.1%–73.7%` HBM SOL, `max_abs=1.5e-5..3.1e-5` |
| **A9 · `ssd_chunk_scan`** | Mamba-2 (`B1 L512 H16`, `B2 L1024 H32`, `B1 L2048 H32`) | **`45.1/29.0 µs`** · **`223/124 µs`** · **`260/154 µs`** | **`42.0/27.5 µs`** · **`195/139 µs`** · **`248/174 µs`** | **`6.98×–12.59×` Cold / `6.25×–15.58×` Graph vs `torch.compile`** (`11×–56×` vs PyTorch) |
| **A10 · `fused_argmax_logits`** | `V=32K (B=1)` · `V=128K (B=1 / B=8)` | **`10.2/3.1 µs`** · **`11.3/3.4 µs`** · **`20.5/5.2 µs`** | **`7.3/2.9 µs`** · **`9.2/3.2 µs`** · **`20.5/4.8 µs`** | **`1.70×–4.11×` Cold / `2.83×–8.07×` Graph** (bit-exact `torch.equal`) |
| **A10 · `fused_top_k_top_p_sample`** | `V=32K (B=1)` · `V=128K (B=1 / B=8)` | **`33.8/27.4 µs`** · **`81.9/76.6 µs`** · **`118.8/113.4 µs`** | **`31.7/26.6 µs`** · **`77.8/72.9 µs`** · **`101.4/95.6 µs`** | **`2.93×–10.97×` Cold / `1.05×–2.95×` Graph** (exact FP32 nucleus set parity) |
| **A11 · `qk_norm_rope_and_cache`** | Qwen3-8B Decode (`B=1 / B=8, N=1`) & Prefill (`N=512`) | Dec **`7.2/2.05 µs`** · **`8.2/2.46 µs`** · Pre `70.7/`**`10.6 µs`** | Dec **`5.1/1.95 µs`** · **`6.1/2.15 µs`** · Pre `60.4/`**`10.6 µs`** | Dec **`44×–68×` T / `1.50×–2.05×` cmp** · Pre **`1.64×–2.20×` G** (`0.61×–0.75×` C)* |
| **A11 · `matmul_swiglu_prefill`** | Llama-3-8B Prefill (`M=256 / M=512`, `K=4096, N=14336`) | **`1.21 / 1.85 ms`** · `2.95 / 2.94 ms` | **`1.20 / 1.83 ms`** · `2.98 / 2.99 ms` | **`1.45×–1.51×` T / `1.30×–1.31×` cmp** (`M=256` C); `1.08×–1.16×` T (`M=512`), `max_abs=1e-6` |
| **A12 · `fused_adamw_step`** | `16M FP32` · `32M FP32` · `32M BF16` | **`233.2`** (`101.4%`) · **`235.6`** (`102.4%`) · **`231.8 GB/s`** (`100.8%`) | **`228.4`** (`99.0%`) · **`235.7`** (`102.2%`) · **`230.0 GB/s`** (`99.7%`) | **`2.78×–2.87×` unfused** · **`1.016×–1.730×` vs `AdamW(fused=True)`** (100% wins!) |

*\*Honest Remaining Micro-Trade-Offs*:
1. **Triton 3.9.0 FP8 Register Allocation (`1024³`, `llama8b-ffn`)**: Under Triton 3.9.0 (`cu132`), LLVM allocates higher register counts on large FP8 tiles (`128×256` spills heavily, so Triton 3.9 routes to 0-spill `128×128×128`), achieving `85.4%–128.4%` of cuBLASLt vs Triton 3.4.0's `100.0%–131.0%` (with `1024³` Cold at `69.3%–70.5%` under 64 MB L2 flush vs `100.0%` Graph on T3.4).
2. **L2-Eviction vs Graph Trade-Off on `112 MB` FP16 Decode GEMV (`llama8b-up/down-m1`)**: Disabling `evict_first` for `<= 128 MB` protects CUDA Graph partial L2 reuse (`llama8b-up-m1` Graph `1.122×–1.146×`, W8A16 `2.11×–2.12×`), at a small Cold-L2 FP16 trade-off (`0.955×–1.000×` vs cuBLAS; `82.8%–85.1%` HBM SOL), whereas W4A16 (`2.86×–3.32×` Cold / `1.03×–5.26×` Graph) and W8A16 (`1.69×–1.77×` Cold / `1.85×–2.12×` Graph) crush cuBLAS FP16 on every 8B shape.
3. **`qk_norm_rope_and_cache` Prefill (`N=512`) Cold-L2 vs `torch.compile`**: Single-kernel balanced fusion wins `5.54×–6.78×` Cold / `22.3×–24.9×` Graph vs PyTorch and **`1.64×–2.20×` Graph** vs `torch.compile`, while `torch.compile`'s split elementwise/copy schedule leads Cold-L2 (`0.61×–0.75×`) on `N=512` (whereas Decode `N=1` wins **`1.50×–2.05×`** in both Cold-L2 and Graph).

---

## 9. Phase 10 / 10.1 Cross-Architecture A100-SXM4-80GB (`sm_80`) Suite (`3762dc1`, Dual-Env)

Same physical **NVIDIA A100-SXM4-80GB** (`sm_80`, 108 SMs, 164 KB SMEM, 40 MB L2, 79.25 GiB HBM2e, Driver `580.82.07`), commit **`3762dc1`** (`git_dirty=false`), comparing locked `uv.lock` (**PyTorch 2.8.0 + Triton 3.4.0 + CUDA 12.8**) against isolated `.venv-triton39` (**PyTorch 2.15.0 + Triton 3.9.0 + CUDA 13.2**), with **LIVE FlashInfer 0.7.7 (`use_tensor_cores=True`)** and **LIVE Liger-Kernel 0.8.6** active in **both** environments. Every A100 optimization is strictly architecture-gated (`num_sms >= 100` / `device_capability < (8, 9)`), preserving zero L4 (`sm_89`) regression.

Sources: `local-data/downloads/phase10-a100-triton340-summary.json`, `phase10-a100-triton39-summary.json`, and `phase10-a100-logs/*`.

### 9.1 A100 Measured Silicon Roofline & Key Architectural Upgrades

- **Measured A100-SXM4-80GB HBM2e Copy SOL**: **`1,718.98 GB/s`** (T3.4.0) / **`1,713.36 GB/s`** (T3.9.0); cuBLAS FP16 `4096³` SOL: `215.09` / `214.06 TFLOPS` (Cold) and **`221.70` / `222.36 TFLOPS`** (Graph). C++ `fast_cubin_cache` hits: `16,426` per suite run.
- **Zero-`I2F` Marlin Tensor Core W4A16 (`kernels/quant_w4a16.py`)**: Replaced SIMT ALU-bound INT4 unpacking on A100 (`200–380 GB/s`) with IEEE-754 magic bitcast (`0x6400` FP16 / `0x4300` BF16 -> **`I2F = 0`**, **`HMMA = 32`**, **`LDGSTS = 24–36`**, `0 spills` in verified `sm_80` SASS) + hoisted group-scale/zero outside `tl.dot`, jumping W4A16 throughput **+4.4×** to beat A100 cuBLAS FP16 across **4/4 Graph shapes (`1.113×–1.935×`)** and **3/4 Cold-L2 shapes (`1.061×–1.309×`)**.
- **Zero-`I2F` Bit-Exact Software `float8_e4m3fn` Codec (`kernels/fp8_emul.py`)**: Eliminates Triton `sm_80` `ValueError("type fp8e4nv not supported")` with `0/254` finite decode error and `0/200,009` RNE bit-mismatches vs PyTorch, unlocking 2×-compressed FP8 KV-Cache GQA/MLA, W8A16 GEMV, and W8A16 MoE on Ampere (`FP8_U8_EMUL=False` constexpr -> 0% overhead on `sm_89+`).
- **A100 40 MB L2 / 164 KB SMEM / Low-Overhead Dispatch**: 32 MiB L2-resident Flash Linear+CE tile budget (`v_tile=8192`), 4-stage `cp.async` HMMA Decode GEMV, 3-stage GQA `B=32, D=64`, `@lru_cache` split selectors, `_SCRATCH_VIEW_CACHE` in `cpp_launcher.py`, and `@torch.no_grad()` removal on Triton fast paths (cutting Python launch bubble from `67–107 µs` down to `26–48 µs` against A100's `39.5 µs` 64 MB L2 flush).

### 9.2 A100 Full-Stack 13-Arena Verbatim Results (`3762dc1`, Dual-Env)

| Arena / Workload | Protocol | Triton 3.4.0 (`cu128`) | Triton 3.9.0 (`cu132`) | vs Reference Baseline & Precision |
| :--- | :---: | :---: | :---: | :--- |
| **A1 · A100 FP16/BF16 GEMM (`llama8b-ffn` FP16 / BF16)** | Cold / Graph | `164.5/192.3` · `187.6/196.7 TF` | **`218.4/209.3`** · **`219.6/215.9 TF`** | T3.9 **`90.2%/88.5%`** (FP16) & **`85.9%/84.0%`** (BF16) of cuBLAS (`max_abs=0.0`) |
| **A1 · A100 FP16 GEMM (`llama8b-prefill` / `4096³`)** | Cold / Graph | `159.1/`**`197.6 TF`** · `160.4/172.2 TF` | `158.7/187.1 TF` · `163.7/178.5 TF` | Prefill **`86.7%/86.3%`** Graph, `4096³` `72.7%–77.5%` of cuBLAS (`max_abs=0.0`) |
| **A2 · GQA Paged (`B=1, N=2048 / 8192, D=64`)** | Cold / Graph vs **FI 0.7.7** | **`1.015×/1.294×`** · `0.969×/`**`1.441×`** | **`1.027×/1.602×`** · `0.959×/`**`1.190×`** | Graph **`8.50–12.08 µs`** (`1.54×–1.90×` SDPA), `max_abs_vs_FI=4e-6..8e-6` |
| **A2 · GQA Paged (`B=1, N=8192, D=128`, 32 MB)** | Cold / Graph vs **FI 0.7.7** | **`1.093× / 1.163×`** (`26.32 µs`, **`1,275 GB/s`**) | **`1.072×`** `/ 0.917×` (`32.05 µs`, `1,047 GB/s`) | **`1.393×` (T3.4) / `1.144×` (T3.9)** vs SDPA Graph, `max_abs_vs_FI=4e-6` |
| **A2 · GQA Paged (`B=8, N=2048, D=128`, 64 MB)** | Cold / Graph vs **FI 0.7.7** | **`1.069× / 1.070×`** (`54.17 µs`, **`1,239 GB/s`**) | **`1.009×`** `/ 0.937×` (`62.16 µs`, `1,080 GB/s`) | T3.4 beats FI & SDPA in both Cold & Graph (`max_abs_vs_FI=1.5e-5`) |
| **A2 · GQA Paged (`B=32, N=2048, D=64`, 32 MB)** | Cold / Graph vs **FI 0.7.7** | **`1.024× / 1.229×`** (`28.16 µs`, **`1,192 GB/s`**) | **`1.111× / 1.033×`** (`31.33 µs`, `1,071 GB/s`) | Dual-env Cold + Graph clean sweep over FlashInfer 0.7.7 TC! |
| **A2 · DeepSeek-MLA Paged (`N=2048 / 8192 / 16384`)** | Graph FP16 / FP8 | **`12.90 / 18.23 / 21.71 µs`** (FP8 `18.0–33.8 µs`) | **`11.16 / 15.67 / 18.64 µs`** (FP8 `16.1–29.4 µs`) | Up to **`337.6 GB/s`** (`N=16384`), 2× software-FP8 KV cache active on `sm_80` |
| **A3 · Flash Linear+CE (`V=32K` / `V=128K`)** | Fwd+Bwd vs **Liger 0.8.6** | **`3.95 ms (2.086×)`** / **`12.30 ms (4.069×)`** | **`3.94 ms (2.074×)`** / **`12.40 ms (4.029×)`** | **`1.145×/1.116×`** vs PyTorch (`V=128K`), saves **`2,691.5 MB` (`5.73×`)**, `loss_err=1e-6` |
| **A3 · RMSNorm (`2048×4096`) & SwiGLU (`176 MB`)** | Cold / Graph vs compile & Liger | RMS **`1.431×/1.102×`** cmp (**`3.031×/1.059×`** Liger) · Swi **`1.153×/1.012×`** cmp | RMS **`1.014×/1.085×`** cmp (**`2.634×`**/`0.857×` Liger) · Swi **`1.020×/1.023×`** cmp | SwiGLU **`1,194.7 GB/s`** Cold (**`5.78×`** Eager); 100% beats `torch.compile` |
| **A4 · Decode GEMV (`qwen05b`, `llama8b-proj/up/dn`)** | Graph FP16 vs A100 cuBLAS | `dn` **`1.034×`**, `up` `0.987×`, `dn8b` `0.922×`, `qkv/up05` `0.91×/0.90×` | **5/7 wins**: `qkv` **`1.019×`**, `up05` **`1.058×`**, `dn05` **`1.163×`**, `proj` **`1.067×`**, `up8b` **`1.021×`** | T3.9 drops regs `128→54` (`0 spills`), reaching `1,414 GB/s` on `112 MB` `llama8b-up-m1` |
| **A5 · E2E `qwen2.5-0.5b` (24L Standard / Modern)** | TTFT / Decode Graph vs compile | Std **`1.510× / 5.800×`** · Mod **`3.109× / 5.477×`** | Std **`2.910× / 12.563×`** · Mod **`1.565× / 6.120×`** | Modern Event Decode **`15.35×` (T3.4) / `18.90×` (T3.9)** vs Eager; Graph **`2.52×–2.66×`** vs Torch Graph |
| **A5 · E2E `llama3-8b-4l` (4L) & `deepseek-mla` (12L)** | TTFT / Decode Graph | 8B `0.869×` (`1.76×` T) / **`1.467×`** cmp · MLA **`1.986×`** | 8B **`1.022×` (`1.95×` T) / `1.520×`** cmp · MLA **`1.811×`** | T3.9 achieves **100% E2E clean sweep** over `torch.compile(reduce-overhead)` on all models! |
| **A7 · `moe_topk_gating` (`E=8..128`, Softmax/Sig)** | Cold / Graph vs compile | **`3.085×–3.400×` C / `3.459×–5.889×` G** (`3.69–7.58 µs`) | **`2.587×–2.806×` C / `3.879×–6.206×` G** (`3.48–6.76 µs`) | 100% zero-gap clean sweep (`4.76×–8.53×` Graph vs PyTorch) |
| **A7 · `fused_moe_ffn` (Mixtral-8x7B / Qwen3-MoE)** | Cold FP16 / W8A16 vs PyTorch | Mix **`4.506× / 3.044×`** · Qwen3 **`17.64×–19.55×`** (`15.9×–16.8×` W8) | Mix **`4.844× / 3.580×`** · Qwen3 **`17.78×–20.35×`** (`16.4×–17.2×` W8) | Event Qwen3 Prefill up to **`21.792×`** (`0.529–0.567 ms`), `max_abs <= 1.2e-4` |
| **A8 · Marlin Zero-`I2F` W4A16 (`llama8b` `M=1, 32`)** | Cold / Graph vs cuBLAS FP16 | `up/dn-m1` **`1.309× / 1.659×–1.763×`** · `up-m32` **`1.062× / 1.208×`** · `proj` `0.776×/`**`1.201×`** | `up/dn-m1` **`1.221×–1.274× / 1.790×–1.935×`** · `up-m32` **`1.061× / 1.277×`** · `proj` `0.697×/`**`1.113×`** | **4/4 Graph wins**, **3/4 Cold wins**, **`15.8×–20.3×`** vs dequant+mm, **`I2F=0, HMMA=32, 0 spills`** |
| **A9 · `ssd_chunk_scan` (`L=512..2048`)** | Cold / Graph vs compile | **`9.033×–9.771×` C / `3.748×–6.457×` G** (`33–194 µs`) | **`4.527×–6.055×` C / `3.104×–5.069×` G** (`38–215 µs`) | 100% clean sweep (**`23.4×–39.7×` Cold** vs PyTorch, `max_abs <= 4.9e-4`) |
| **A10 · `fused_argmax_logits` (`V=32K / 128K`)** | Cold / Graph vs PyTorch | `V=128K` **`1.362×–1.426×` C / `6.35×–7.77×` G** (`V=32K` `0.455× C /` **`2.78×` G**) | `V=128K` **`1.175×–1.185×` C / `6.45×–8.78×` G** (`V=32K` `0.385× C /` **`3.03×` G**) | `V=128K` Graph **`4.71–5.32 µs`** (bit-exact `torch.equal`) |
| **A10 · `fused_top_k_top_p_sample` (`V=32K / 128K`)** | Cold / Graph vs PyTorch | **`2.766×–8.787×` C / `1.193×–3.477×` G** (`38.6–160.1 µs`) | **`3.249×–7.797×` C / `1.242×–2.979×` G** (`44.5–121.2 µs`) | **6/6 clean sweep** across all shapes and both runtimes |
| **A11 · `qk_norm_rope_and_cache` (`N=512`, `N=1`)** | Cold / Graph vs compile | **`2.103×–2.478×` C / `1.886×–2.097×` G** (`3.17–9.01 µs`) | **`1.256×–1.464×` C / `1.941×–2.345×` G** (`2.97–9.22 µs`) | **6/6 clean sweep** (**`18.9×–24.7×` Graph** vs PyTorch) |
| **A11 · `matmul_swiglu_prefill` (`M=256 / 512`)** | Cold / Graph vs compile & Torch | **`1.210× / 1.146×` C** (`0.972× / 0.975×` G) vs compile · **`1.08×–1.31×`** vs Torch | **`1.007×`** / `0.963×` C (`0.852× / 0.849×` G) vs compile · **`1.00×–1.11×`** vs Torch | `max_abs=1e-6`, 0 spills (`stages=4`, 164 KB SMEM) |
| **A12 · `fused_adamw_step` (`16M–32M`, FP32 & BF16)** | Cold-L2 vs `AdamW(fused=True)` | **`1,529–1,581.9 GB/s` (`89.0%–92.0%` SOL)** · **`1.205×–1.466×`** | **`1,539–1,601.2 GB/s` (`89.8%–93.5%` SOL)** · **`1.192×–1.456×`** | **100% clean sweep** (**`2.83×–3.05×`** vs unfused) |

### 9.3 Honest Remaining A100 (`sm_80`) Micro-Trade-Offs & Physical Boundaries

1. **No Native `fp8e4nv` QMMA Hardware on Ampere `sm_80`**: Native FP8 Tensor Cores (`QMMA`) require Ada `sm_89+` or Hopper `sm_90+`. On A100, Arena 1 benchmarks FP16/BF16 Tensor Core GEMM vs NVIDIA's hand-tuned SASS cuBLAS (achieving `72.7%–90.2%` of cuBLAS at `max_abs=0.0`, peaking at `219.6 TFLOPS` on T3.9), while software `fp8_emul.py` provides 2× memory footprint reduction with `0/254` value error (paying bitwise decode ALU cost vs native FP8 QMMA, so FP16 is preferred over software-W8A16 for raw A100 latency unless VRAM-bound — whereas **Marlin W4A16** beats A100 cuBLAS FP16 outright by `1.11×–1.94×`!).
2. **Cold-L2 Python Dispatch Floor on Ultra-Small A100 Kernels (`1–32 MB`)**: Because A100's `1.72 TB/s` HBM2e completes the 64 MB L2 flush in `39.5 µs` (7× faster than L4's `280 µs`), any kernel whose pure device execution is `< 25 µs` (`llama2-v32000-b1` argmax at `3.8 µs` Graph, `1–32 MB` single-call Decode GEMV, `8.25 MB` `llama8b-proj-m1-w4a16`) is bounded under non-graphed Cold-L2 by Python→C++ dispatch (~`25–45 µs`) vs C++ `aten::mm`/`aten::argmax` (`20–28 µs`). Inside CUDA Graphs or C++ `CubinSequence` (where real serving runs), the dispatch bubble vanishes and Triton wins (`2.78×–8.78×` Argmax, `1.11×–1.94×` Marlin W4A16, 5/7 GEMV wins on T3.9, and `1.47×–12.56×` full-model Decode).
3. **Triton 3.9 vs 3.4 Codegen Divergence on `D=128` GQA Graph & `M=256/512` Prefill SwiGLU Graph**: On Triton 3.4.0, A100 GQA Paged Decode wins **5/5 Graph (`1.070×–1.441×`)** vs FlashInfer 0.7.7 TC and Prefill `GEMM+SwiGLU` reaches `0.972×–0.975×` Graph (`1.15×–1.21×` Cold) vs Inductor `max-autotune`; on Triton 3.9.0 (`cu132`), Inductor's autotuned `triton_mm` (`128×128×64, st=3`) speeds up to `0.336/0.588 ms` (`0.85×` vs our fused SwiGLU Graph) and `D=128` GQA Graph shifts slightly (`0.917×–0.937×` vs FI while still winning Cold-L2 `1.009×–1.072×`), whereas T3.9 gains strongly on GEMV (`5/7` wins, `54` regs), `llama8b-ffn` GEMM (`90.2%` cuBLAS), and E2E `llama3-8b-4l` Prefill (`1.022×` vs compile).

---

## 10. Safety, Instruction & Methodological Boundaries

- **PTX / SASS Audit (Dual-Env Cross-Architecture Gate — L4 `sm_89` & A100 `sm_80`)**:
  - **Phase 10.1 A100-SXM4-80GB (`sm_80`, commit `3762dc1`)**: Across **26/26** full-stack kernels on **both** Triton 3.4.0 (`cu128`) and Triton 3.9.0 (`cu132`), **`max_spills = 0`**, **`total_f64_ops = 0`**, **`total_atomic_ops = 0`**, and **`total_dfma_dmul_dadd = 0`**; Marlin `_w4a16_marlin_tc_kernel` SASS independently verified **`I2F = 0, HMMA = 32, LDGSTS = 24–36, LOP3 = 103–253, 0 spills`**.
  - **Phase 7.2, 8.1b & 9.1 L4 (`sm_89`)**: Across **26/26** Phase 9.1 full-stack kernels + **31/31** Phase 7.2 production kernels on **both** Triton 3.4.0 and Triton 3.9.0, **`max_spills = 0`**, **`total_f64_ops = 0`**, **`total_atomic_ops = 0`**, and **`total_dfma_dmul_dadd = 0`**.
- **Compute Sanitizer**:
  - **Phase 10.1 A100-SXM4-80GB (`sm_80`, commit `3762dc1`)**: Standalone `compute-sanitizer --tool memcheck --target-processes application-only --error-exitcode 1` passed with **`exit_code = 0`, `ERROR SUMMARY: 0 errors`** on **both** runtimes — **Triton 3.4.0 (`cu128`)**: `80 passed, 4 skipped` (`tests/test_phase9.py tests/test_phase8.py -m gpu`); **Triton 3.9.0 (`cu132`)**: `63 passed` (`tests/test_phase9.py -m gpu`).
  - **Phase 9.1 L4 (`sm_89`, Triton 3.4.0 / CUDA 12.8 matched to host sanitizer 12.8)**: `compute-sanitizer --tool memcheck --target-processes application-only` across **84/84** combined Phase 8 + Phase 9 GPU tests (`tests/test_phase9.py tests/test_phase8.py`) — **`status = passed`, `exit_code = 0`, `error_summaries = [0]`, `host_shutdown_error = false`**.
  - **Phase 9.1 L4 (`sm_89`, Triton 3.9.0 / CUDA 13.2)**: `compute-sanitizer --tool memcheck --target-processes application-only` across **63/63** Phase 9 GPU tests (`tests/test_phase9.py`) — **`status = passed`, `exit_code = 0`, `error_summaries = [0]`, `host_shutdown_error = false`** *(plus 81/84 combined & individual `prefill_even_mn` shapes verified `0 errors`)*.
  - **Phase 8.1b / 7.2 L4 (`sm_89`, Triton 3.9.0)**: `21/21` Phase 8 & `20/20` Phase 7 GPU tests **`status = passed`, `exit_code = 0`, `error_summaries = [0]`**.
  - **Phase 3 A10 (`sm_86`, Triton 3.4.0, 187 GPU tests)**: Full 4-tool sanitizer — `memcheck` 0 errors, `synccheck` 0 errors, `initcheck` 0 errors, `racecheck` 0 project-kernel findings (40 warnings attributed line-by-line to NVIDIA cuDNN `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1`).
- **Test Coverage & Red-Line Integrity**: **A100 (`sm_80`)**: **589 passed, 4 skipped** (`sm_89+` native FP8 QMMA only) + **28/28 smoke** on Triton 3.4.0, and **94 passed, 4 skipped** + **28/28 smoke** on Triton 3.9.0; **L4 (`sm_89`)**: **593/593 pytest** + **28/28 smoke** on Triton 3.4.0, and **98/98 Phase 7–9 pytest** + **28/28 smoke** on Triton 3.9.0. `uv.lock`, `pyproject.toml`, `src/triton_ops_lab/policy.py`, and `src/triton_ops_lab/validation.py` remain **zero-diff** from `v2.0`.

---

## 11. Phase 11–14: Real Open-Weight LLMs & Live `vLLM 0.35.0` Serving on A100-SXM4-80GB (`sm_80`)

Same physical **NVIDIA A100-SXM4-80GB** (`sm_80`, 108 SMs, 79.25 GiB HBM2e). All end-to-end numbers below are archived from real pretrained open-weight checkpoints (`Qwen/Qwen3-8B`, `Qwen/Qwen3-8B-AWQ`, `Qwen/Qwen3-30B-A3B`) and live `vLLM 0.35.0` (`torch 2.14.0+cu130`, `triton 3.8.0`, CUDA Graphs ON).

### 11.1 Real Open-Weight LLM End-to-End (`TritonCausalLMEngine` & `TritonMoECausalLMEngine`)

| Model & Execution Mode | Peak / Weight VRAM | Prompt `N=512` Decode | Speedup vs HF Eager | Speedup vs `HF+compile` | Quality (`PPL@1024`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-8B`** · HF Eager (BF16) | `15.49 GB` | `18.78 tok/s` | `1.00×` | — | `9.110` (ref) |
| **`Qwen/Qwen3-8B`** · HF Static `torch.compile` | `15.61 GB` | `67.00 tok/s` | `3.57×` | `1.00×` | `9.110` |
| **`Qwen/Qwen3-8B`** · Triton C++ `CubinSequence` BF16 | `15.47 GB` | **`93.78 tok/s`** (`1,427.6 GB/s`, **83.0% SOL**) | **`5.00×`** | **`1.40×`** | `9.110` |
| **`Qwen/Qwen3-8B`** · Triton C++ Paged 2× FP8 KV | `15.63 GB` (KV `-48.8%`) | **`91.43 tok/s`** (`1,387.9 GB/s`, **80.7% SOL**) | **`4.87×`** | **`1.36×`** | **`9.093`** (`Δ -0.017`) |
| **`Qwen/Qwen3-8B-AWQ`** · Marlin W4A16 (`quant_lm_head`) | **`4.91 GB`** weights | **`129.24 tok/s`** (`7.74 ms/tok`) | **`6.88×`** | **`1.93×`** | `9.594` (official AWQ) |
| **`Qwen/Qwen3-30B-A3B`** (48L, 128E MoE) · HF Eager | `57.13 GB` | `6.76 tok/s` | `1.00×` | — | `7.590` (ref) |
| **`Qwen/Qwen3-30B-A3B`** · Triton Single-Graph BF16 | `57.06 GB` | **`159.94 tok/s`** (`6.25 ms/tok`) | **`23.65×`** | — | **`7.542`** (`Δ -0.047`) |
| **`Qwen/Qwen3-30B-A3B`** · Triton W8A16 + 2× FP8 KV | **`29.27 GB`** (**`-48.8%`**) | **`114.46 tok/s`** (`8.74 ms/tok`, KV `-50%`) | **`16.93×`** | — | **`7.469`** (`Δ -0.120`) |

### 11.2 Live `vLLM 0.35.0` Serving (`TRITON_OPS_LAB` OOT Plugin & Upstream Contributions)

- **Marlin Zero-Branch Prescaled SM80 FP8 Decode (`kernels/fp8_emul.py`)**: A 3-instruction ALU sequence `(((u & 0x80) << 8) | ((u & 0x7F) << 7))` bitcast to `FP16` maps every finite `float8_e4m3fn` byte (all 254 normals, subnormals, and `±0.0`) to exact `FP16 / 256.0`, folding `256.0` outside the KV loop into `qk_scale` and output epilogue — delivering up to **`1.25×`** faster long-context decode (`N=8192`) than BF16 on Ampere `sm_80` while doubling KV capacity (**`2.00×`**) and preserving SASS **`0 spills / 0 DFMA / 0 I2F`**.
- **`Qwen/Qwen3-8B` Live `vLLM 0.35.0` (A100, CUDA Graphs ON)**:
  - Upstream `TRITON_ATTN` (`--kv-cache-dtype fp8`) on SM80: raises `ValueError` (unsupported).
  - Upstream `TRITON_ATTN` (BF16): `64.44 / 608.5 / 1,687.9 tok/s` (`B=1 / 8 / 32`), KV capacity `364,032 tokens`.
  - Upstream `FLASH_ATTN` (BF16): `88.93 / 605.3 / 1,649.5 tok/s` (`B=1 / 8 / 32`), KV capacity `364,032 tokens`.
  - **`TRITON_OPS_LAB` OOT Plugin (BF16)**: **`91.19 / 611.4 / 1,654.0 tok/s`** (**`+41.5%`** vs `TRITON_ATTN` at `B=1`, `PPL 1.724`).
  - **`TRITON_OPS_LAB` OOT Plugin (FP8 KV)**: **`89.52 / 601.2 / 1,621.3 tok/s`**, **`727,040 tokens` (`2.00×` KV)**, **`PPL 1.715`** (`Δ -0.009`).
  - **Upstream PR #2 + PR #3A (`TRITON_ATTN`, FP8 KV)**: **`91.0 / 613.7 / 1,742.3 tok/s`** (steady-state Trial 2 peak), **`732,160 tokens` (`2.00×` KV)**.
- **`Qwen/Qwen3-30B-A3B` Live `vLLM 0.35.0` (A100, CUDA Graphs ON, steady-state Trial 2)**:
  - Baseline `TRITON_ATTN` (BF16): `126.6 / 198.2 / 496.0 tok/s` (`B=1 / 2 / 8`), KV capacity `151,552 tokens`.
  - Upstream PR #1 (tuned A100 `E=128, N=768` MoE config) + PR #3A (SM80 64-segment Split-KV): **`133.0 / 215.1 / 523.8 tok/s`** (`+5.1% / +8.5% / +5.6%`).
  - Upstream PR #1 + PR #2 + PR #3A (FP8 KV): **`131.3 / 209.0 / 488.1 tok/s`**, **`303,104 tokens` (`2.00×` KV)**, **`PPL 1.446`** (vs `1.451` BF16).
- **Large-Vocab Top-K/Top-P Sampling (`V=151,936` & `V=256,000`)**: **`2.02×–3.68×`** CUDA Graph speedup over vLLM's `topk_topp_triton.py` (`0.444 -> 0.121 ms` at `V=151,936, B=1`).
- **Verification**: `tests/test_phase14_vllm_plugin.py` `9/9 passed`, `compute-sanitizer --tool memcheck` **`0 errors`** across all OOT plugin & PR #2 kernels, and 6/6 Marlin FP8 KV kernels SASS-audited (`0 spills, 0 DFMA`).

