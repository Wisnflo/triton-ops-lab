# Isolated Triton 3.7–3.9+ Environment (`envs/triton39`)

This directory isolates newer compiler dependencies (**Triton 3.7–3.9+**) from the locked **Triton 3.4.0** baseline pinned in the repository root `uv.lock`.

## Rules
1. Do not run `uv lock` or modify the root `pyproject.toml` / `uv.lock` when testing Triton 3.7–3.9+ upgrades.
2. Record full runtime metadata (`torch.__version__`, `triton.__version__`, CUDA driver/toolkit, GPU arch) in every benchmark JSON and keep `3.4.0` and `3.7–3.9+` measurements strictly separated.

## Setup on a Linux NVIDIA CUDA Host (A100 / SM80+)

```bash
uv venv .venv-triton39 --python 3.12
uv pip install --python .venv-triton39/bin/python -r envs/triton39/requirements-cuda.txt
uv pip install --python .venv-triton39/bin/python --no-deps -e .

# Verify versions
.venv-triton39/bin/python -c "import torch, triton; print(torch.__version__, triton.__version__)"

# Run tests or verification suite under Triton 3.7–3.9+
.venv-triton39/bin/python -m pytest -q
.venv-triton39/bin/python scripts/phase11_hardening_verify.py --tag triton39
```
