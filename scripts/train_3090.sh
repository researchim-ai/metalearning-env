#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
config="${WSE_CONFIG:-configs/qwen35_4b_interactive_meta_lora_2x3090.json}"
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m weight_space_env.grpo --config "$config" "$@"
