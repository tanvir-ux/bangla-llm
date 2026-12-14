#!/usr/bin/env bash
#SBATCH --job-name=bangla-llm-1x8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out

# One 8-GPU HGX node. Change --partition to the cluster GPU partition
# before submitting. CONFIG selects the training YAML.

set -euo pipefail

CONFIG=${CONFIG:-configs/train/cpt_8b.yaml}
mkdir -p logs

export MASTER_ADDR=127.0.0.1
export MASTER_PORT=${MASTER_PORT:-29500}

srun --ntasks=1 --gpus-per-node=8 \
  torchrun \
  --standalone \
  --nproc_per_node=8 \
  -m bangla_llm.train \
  --config "${CONFIG}"
