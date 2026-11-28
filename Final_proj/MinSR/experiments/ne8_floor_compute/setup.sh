#!/usr/bin/env bash
# One-time setup: pinned source snapshot + Python environment.
#   bash setup.sh            # GPU environment (JAX 0.9.1 with CUDA 12 wheels; needs NVIDIA driver >= 525)
#   bash setup.sh --cpu      # CPU-only environment (for checking, not for the long jobs)
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=17622b57309bfb50ac7b28914d9c1256deeee1e1

# 1. Source code of the floor-sampling trainer, extracted from the repository history.
if [ "$(cat source/COMMIT 2>/dev/null)" != "$COMMIT" ]; then
  git cat-file -e "$COMMIT^{commit}" 2>/dev/null || git fetch origin main
  git cat-file -e "$COMMIT^{commit}" || { echo "commit $COMMIT not found; run: git fetch origin main"; exit 1; }
  rm -rf source && mkdir source
  git -C "$(git rev-parse --show-toplevel)" archive "$COMMIT" Final_proj | tar -x -C source
  echo "$COMMIT" > source/COMMIT
fi

# 2. Python environment (Python >= 3.11; tested with 3.12).
PY=${PYTHON:-python3}
if [ ! -x .venv/bin/python ]; then "$PY" -m venv .venv; fi
.venv/bin/python -m pip install --quiet --upgrade pip
if [ "${1:-}" = "--cpu" ]; then
  .venv/bin/python -m pip install --quiet -r requirements-cpu.txt
else
  .venv/bin/python -m pip install --quiet -r requirements-gpu.txt
fi
env -u PYTHONPATH .venv/bin/python -c "import jax; print('jax', jax.__version__, jax.devices())"
.venv/bin/python jobs.py
