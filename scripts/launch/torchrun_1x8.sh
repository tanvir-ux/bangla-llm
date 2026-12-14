#!/usr/bin/env bash
# Single 8-GPU node. Defaults to the 8B FSDP continued-pretraining config.
set -euo pipefail

CONFIG=${1:-configs/train/cpt_8b.yaml}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}

exec torchrun \
  --standalone \
  --nproc_per_node="${NPROC_PER_NODE}" \
  -m bangla_llm.train \
  --config "${CONFIG}"
