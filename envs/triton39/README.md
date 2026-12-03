# Isolated Frontier Environment: Triton 3.7–3.9+ (`envs/triton39`)

This directory isolates Phase 4+ frontier compiler dependencies (**Triton 3.7–3.9+**) from the sealed **Triton 3.4.0** baseline locked in the repository root `uv.lock` (commit `40205d8`).

## Rules
1. **Never** run `uv lock` or modify the root `pyproject.toml` / `uv.lock` for Triton 3.7–3.9 upgrades.
2. Always record environment metadata (`torch.__version__`, `triton.__version__`, CUDA driver/toolkit, GPU arch) in every benchmark JSON and never mix `3.4.0` and `3.7–3.9` measurements in the same summary row.

## Setup on a Linux NVIDIA CUDA Host (L4 / A10 / A100)

### Option A: `uv` isolated project venv (recommended)
```bash
uv venv .venv-triton39 --python 3.12
uv pip install --python .venv-triton39/bin/python -r envs/triton39/requirements-cuda.txt
uv pip install --python .venv-triton39/bin/python --no-deps -e .

# Verify versions
.venv-triton39/bin/python -c "import torch, triton; print(torch.__version__, triton.__version__)"

# Run Phase 4 verification suite under Triton 3.7-3.9+
.venv-triton39/bin/python scripts/phase4_verify.py
```

### Option B: Side-by-side Triton 3.4.0 vs 3.7–3.9+ comparison on the same GPU
```bash
# 1. Baseline 3.4.0 (root locked env)
uv run --frozen python scripts/phase4_verify.py --skip-sanitizer --tag triton340

# 2. Frontier 3.7-3.9+ (isolated env)
.venv-triton39/bin/python scripts/phase4_verify.py --tag triton39
```
