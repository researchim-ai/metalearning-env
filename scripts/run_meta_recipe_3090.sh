#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python_bin="${WSE_PYTHON:-python}"
if [[ -z "${WSE_PYTHON:-}" && -x .venv/bin/python ]]; then
  python_bin=.venv/bin/python
fi
# One process: controller on GPU0, student on GPU1. Never launch with torchrun.
"$python_bin" -m weight_space_env.meta.recipe "$@"
