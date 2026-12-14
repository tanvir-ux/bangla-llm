#!/usr/bin/env bash
# Reproduce the CPU smoke measurements committed under results/cpu_smoke/.
# Those files are measurements of this script on the fixture, not GPU evals.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT}"

uv run bangla-data --config configs/data/sample.yaml
uv run bangla-tokenizer train --config configs/tokenizer/sample.yaml
uv run bangla-tokenizer benchmark \
  --config configs/tokenizer/sample.yaml \
  --output results/cpu_smoke/tokenizer_benchmark.json
uv run bangla-train --config configs/train/smoke_cpu.yaml
uv run bangla-eval --config configs/eval/smoke.yaml --output results/cpu_smoke

cp data/out/sample/manifest.json results/cpu_smoke/pipeline_manifest.json
cp runs/smoke/train_log.jsonl results/cpu_smoke/train_log.jsonl
echo "CPU smoke artifacts written to results/cpu_smoke/"
