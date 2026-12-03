# OSS PR Proposal: Zero-Dependency C++ CUBIN Sequence Launcher (`CubinKernel` / `CubinSequence`)

> **Target Upstream Repositories**: [FlagGems](https://github.com/FlagOpen/FlagGems) (primary: `runtime/backend/_nvidia/` fast dispatch layer) or [Triton Runtime](https://github.com/triton-lang/triton) (optional C-API multi-kernel dispatcher).  
> **Status**: Self-contained, verified on NVIDIA L4 (`sm_89`) across **Triton 3.4.0 (CUDA 12.8)** and **Triton 3.9.0 (CUDA 13.2)** with **466/466 pytest** passing and **0 project-kernel `compute-sanitizer memcheck` errors**.

---

## 1. Motivation & Problem Statement

Even after bypassing `JITFunction.run` via pre-bound `CompiledKernel` objects (similar to FlagGems' `LibEntry`), launching short Triton kernels from Python still incurs **17–26 µs per kernel** of host-side dispatch overhead (Python frame setup, argument unpacking, stream lookup, and `triton.backends.nvidia.driver` wrapper overhead). For multi-kernel fused blocks such as a 5-kernel Transformer layer (`LN1+QKV -> Strided Attn -> Proj+Res -> LN2+Up+GELU -> Down+Res`), host dispatch overhead dominates device execution under standard eager/CUDA Event execution—even when CUDA Graphs cannot be used (e.g., dynamic control flow, conditional routing, or per-request buffer recycling).

Existing C++ launcher approaches (e.g., `libtriton_jit` or custom PyTorch C++ extensions) often introduce heavy build dependencies (`nvcc`, PyTorch C++ ABI coupling across PyTorch 2.8 vs 2.15, or hardcoded Triton internal structs that break across Triton 3.4–3.9+).

## 2. Proposed Solution: Zero-Dependency C++ CUBIN Launcher

We propose a lightweight, self-contained C++17 Python C-API extension (~300 LOC) paired with a PTX `.entry` ABI parser:

1. **Zero PyTorch C++ ABI & Zero `nvcc` Coupling**:
   - Uses only `<Python.h>` and `<dlfcn.h>` (`dlopen("libcuda.so.1")` + `dlsym` for `cuModuleLoadData`, `cuModuleGetFunction`, `cuFuncSetAttribute`, `cuLaunchKernel`).
   - Compiles on demand via host `g++`/`clang++` in **<0.5 s** and caches by `(source_sha256, sys.version, cxx, py_inc)`.
   - Gracefully reports `is_available() == False` on non-Linux or non-CUDA hosts.
2. **Version-Agnostic PTX `.visible .entry` ABI Parser (`parse_ptx_entry_params` / `build_arg_spec`)**:
   - Parses `.param .<type>` declarations directly from Triton's generated PTX to pack every runtime argument into exact 8-byte little-endian slots (`<Q`, `<f4x`, `<i4x`, `<I4x`, `<d`).
   - Automatically detects and appends Triton 3.4–3.9+ trailing scratch pointers (`global_scratch` / `profile_scratch`) without hardcoding Triton version-specific tuple layouts.
   - Tested seamlessly across **Triton 3.4.0 (`PyTorch 2.8.0 / CUDA 12.8`)** and **Triton 3.9.0 (`PyTorch 2.15.0 / CUDA 13.2`)** with zero code changes.
3. **Single-Call Multi-Kernel Dispatch (`CubinSequence`)**:
   - `CubinKernel`: single-kernel `launch_fixed(stream)` and `launch_with_out(out_ptr, stream)` (updates only the output pointer slot in-place before `cuLaunchKernel`).
   - `CubinSequence`: chains $K$ pre-bound `CubinKernel` instances and executes `launch_all_with_last_out(out_ptr, stream)` in **one Python-to-C++ call**, eliminating all inter-kernel Python loop overhead while keeping intermediate scratch addresses fixed and final output allocation dynamic.

---

## 3. Verified Real-GPU Benchmarks (NVIDIA L4 `sm_89`, CUDA Event)

Source archives:
- `local-data/downloads/phase4-l4-triton340-summary.json` (PyTorch 2.8.0, Triton 3.4.0, CUDA 12.8, driver `580.82.07`)
- `local-data/downloads/phase4-l4-triton39-summary.json` (PyTorch 2.15.0, Triton 3.9.0, CUDA 13.2, driver `580.82.07`)

| Case | Kernels | Dtype | Triton 3.4.0 Python (`µs`) | Triton 3.4.0 C++ (`µs`) | 3.4.0 Speedup | Triton 3.9.0 Python (`µs`) | Triton 3.9.0 C++ (`µs`) | 3.9.0 Speedup | Max Abs Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `softmax-small` (`[64, 37]`) | 1 | FP16 | 19.76 | 20.65 | 0.957× | 23.07 | 22.80 | 1.012× | `1.53e-5` |
| `softmax-small` (`[64, 37]`) | 1 | BF16 | 19.66 | 20.21 | 0.973× | 23.28 | 23.01 | 1.012× | `0.0` |
| `attn-short` (`[1, 2, 65, 32]`) | 1 | FP16 | 25.84 | 23.52 | **1.099×** | 26.18 | 23.59 | **1.110×** | `9.77e-4` |
| `attn-short` (`[1, 2, 65, 32]`) | 1 | BF16 | 25.09 | 23.14 | **1.084×** | 26.11 | 24.03 | **1.087×** | `7.81e-3` |
| `tinytransformer-5k` (`[1, 127, 64]`) | 5 | FP16 | 88.88 | **41.61** (`8.32 µs/k`) | **2.136×** | 86.56 | **42.94** (`8.59 µs/k`) | **2.016×** | `3.91e-3` |
| `tinytransformer-5k` (`[1, 127, 64]`) | 5 | BF16 | 89.70 | **41.75** (`8.35 µs/k`) | **2.149×** | 86.56 | **43.45** (`8.69 µs/k`) | **1.992×** | `3.13e-2` |

**Key Engineering Takeaway**:
- For a single tiny kernel (`softmax-small`), `torch.empty` output allocation + stream query (~19–20 µs) dominates the Python boundary, so C++ dispatch alone yields ~0.96–1.01×.
- For multi-kernel sequences (`tinytransformer-5k`, 5 kernels), `CubinSequence` amortizes the Python boundary once across all 5 launches, cutting latency from **88.9–89.7 µs → 41.6–41.7 µs (2.14–2.15×)** and driving per-kernel host+device cost down to **8.32–8.69 µs/kernel** without requiring CUDA Graph capture.

---

## 4. Self-Contained Patch Inventory

The patch is fully isolated in 3 files (plus unit tests) and requires zero external dependencies:

| File | Role | Lines |
| :--- | :--- | :---: |
| `src/triton_ops_lab/kernels/_cpp_cubin_launcher.cpp` | Pure Python C-API + `dlopen("libcuda.so.1")` `CubinKernel` & `CubinSequence` | ~280 |
| `src/triton_ops_lab/kernels/cpp_launcher.py` | PTX `.entry` parser (`parse_ptx_entry_params`), 8B slot packer (`build_arg_spec`), on-demand compiler cache, and Python wrapper | ~380 |
| `src/triton_ops_lab/kernels/launch.py` | Dual-ABI metadata extractor (`extract_cubin_metadata`, `runtime_arg_indices`) | ~120 |
| `tests/test_phase4.py` | CPU tests for PTX parameter parsing & slot packing + GPU tests for parity and `CubinSequence` | subset |

### Minimal Usage Example

```python
from triton_ops_lab.kernels.cpp_launcher import prepare_tiny_transformer_cpp
from triton_ops_lab.models import TinyTransformer
import torch

model = TinyTransformer(width=64, heads=2).cuda().half().eval()
x = torch.randn(1, 127, 64, device="cuda", dtype=torch.float16)

# Compiles & binds all 5 fused kernels into one C++ CubinSequence call
run_5k_cpp = prepare_tiny_transformer_cpp(model, x, fused_ln_mm=True)
y = run_5k_cpp()  # Single Python->C++ call launches all 5 CUBIN kernels
```

---

## 5. Upstream PR Checklist

- [x] Zero PyTorch C++ ABI dependency (verified on both PyTorch 2.8.0 and PyTorch 2.15.0).
- [x] Verified across both Triton 3.4.0 (CUDA 12.8) and Triton 3.9.0 (CUDA 13.2) on NVIDIA L4 (`sm_89`).
- [x] Dynamic `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` handled cleanly for kernels with `>48 KB` shared memory.
- [x] `compute-sanitizer memcheck`: 0 project-kernel memory errors across 214 GPU tests.
- [x] Graceful fallback (`CppLauncherUnavailable` / `is_available() == False`) on macOS, Windows, or CPU-only hosts.
- [ ] Upstream-specific hookup (e.g., wiring into FlagGems `LibEntry` / `Pointwise` / fused module registry once maintainer confirms target namespace).
