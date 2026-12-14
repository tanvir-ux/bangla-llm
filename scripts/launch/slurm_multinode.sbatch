#!/usr/bin/env bash
#SBATCH --job-name=bangla-llm-multinode
#SBATCH --nodes=50
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --output=logs/%x-%j.out

# 50 nodes x 8 GPUs = 400 GPUs. Each Slurm task is one node and launches
# torchrun with a c10d rendezvous on the first host in the allocation.
# Change --partition to the cluster GPU partition before submitting.

set -euo pipefail

CONFIG=${CONFIG:-configs/train/cpt_8b.yaml}
mkdir -p logs

MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
MASTER_PORT=${MASTER_PORT:-29500}
export MASTER_ADDR MASTER_PORT

srun --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 \
  torchrun \
  --nnodes="${SLURM_NNODES}" \
  --nproc_per_node=8 \
  --node_rank="${SLURM_NODEID}" \
  --rdzv_backend=c10d \
  --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  --rdzv_id="bangla-llm-${SLURM_JOB_ID}" \
  -m bangla_llm.train \
  --config "${CONFIG}"
