#!/usr/bin/env bash
# Multi-node torchrun rendezvous.
# 50 nodes x 8 GPUs = 400 GPUs, which is the default NNODES.
#
# Required environment:
#   NODE_RANK     0 .. NNODES-1
#   MASTER_ADDR   reachable address of rank 0
# Optional:
#   NNODES        default 50
#   NPROC_PER_NODE default 8
#   MASTER_PORT   default 29500
#   RDZV_ID       default bangla-llm
set -euo pipefail

CONFIG=${1:-configs/train/cpt_8b.yaml}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NNODES=${NNODES:-50}
NODE_RANK=${NODE_RANK:?set NODE_RANK}
MASTER_ADDR=${MASTER_ADDR:?set MASTER_ADDR}
MASTER_PORT=${MASTER_PORT:-29500}
RDZV_ID=${RDZV_ID:-bangla-llm}

exec torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --rdzv_backend=c10d \
  --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  --rdzv_id="${RDZV_ID}" \
  -m bangla_llm.train \
  --config "${CONFIG}"
