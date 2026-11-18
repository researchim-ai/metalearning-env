#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# One process sees BOTH GPUs. cuda:0 = controller, cuda:1 = student.
# Do not torchrun this recipe: DDP would put another controller on the student GPU.
config="${WSE_CONFIG:-configs/qwen35_4b_llm_student_2x3090.json}"
python_bin="${WSE_PYTHON:-python}"
if [[ -z "${WSE_PYTHON:-}" && -x .venv/bin/python ]]; then
  python_bin=.venv/bin/python
fi
"$python_bin" -m weight_space_env.grpo --config "$config" "$@"
