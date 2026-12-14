# bangla-llm

Training stack for a Bangla (Bengali) decoder: corpus cleaning, a Bengali SentencePiece extension of a base tokenizer, continued pretraining with FSDP or DeepSpeed, and an evaluation report format.

The CPU path runs on a fixture and is what CI executes. GPU configs target an 8-GPU node and, from the same templates, 50 nodes (400 GPUs). Sizing math for 1B, 8B, and 30B-class models is in [`docs/training_plan.md`](docs/training_plan.md).

## Layout

```text
configs/data/        source catalogue, smoke fixture, open mix
configs/tokenizer/   SentencePiece merge (local fixture, or a Hub base model)
configs/train/       CPU smoke, FSDP, DeepSpeed ZeRO-2/3, 1B/8B/30B run configs
configs/eval/tasks/  Belebele, SIB-200, IndicXNLI task files
src/bangla_llm/      pipeline, tokenizer, trainer, eval, planning
scripts/launch/      torchrun (1x8 and multi-node) and Slurm
scripts/push_to_hub.py
docs/training_plan.md
docs/team.md
results/             CPU smoke measurements; gpu/ is empty until a real run
```

```mermaid
flowchart LR
  sources[Local JSONL or Hugging Face] --> clean[Normalize, script filter, quality, dedup]
  clean --> shards[JSONL shards and dataset card]
  shards --> sp[SentencePiece BPE]
  sp --> merge[Merge into the base tokenizer]
  merge --> resize[Mean-init new embedding rows]
  shards --> train[torchrun with FSDP or DeepSpeed]
  resize --> train
  train --> ckpt[Checkpoints]
  ckpt --> eval[Perplexity and task reports]
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). The lockfile installs the CPU wheel of PyTorch so CI and the smoke path do not download a CUDA build.

```bash
uv sync --group dev
uv run pytest
bash scripts/run_cpu_smoke.sh
```

`scripts/run_cpu_smoke.sh` cleans the fixture, trains the sample tokenizer, benchmarks it, trains the tiny model for 8 steps, and writes `results/cpu_smoke/`. What those files mean is in [`results/cpu_smoke/NOTES.md`](results/cpu_smoke/NOTES.md).

## Corpus pipeline

[`docs/data_sources.md`](docs/data_sources.md) lists each Hub source and the licence on its dataset card. The default open mix is Wikipedia Bengali, IndicCorpV2 Bengali, and Sangraha verified Bengali. OSCAR and CulturaX are catalogued and refused until a config sets `acknowledge_license: true`, because their text is Common Crawl rather than a permissive grant.

Normalization is Unicode NFC, not NFKC. ZWJ and ZWNJ stay only when both neighbors are Bengali letters or marks, which keeps real conjuncts and explicit breaks. Other zero-width characters are removed. Digits can be preserved, folded to ASCII, or folded to Bengali digits. Language ID is the share of letters in the Bengali block. Quality filters cover length, URLs, digit ratio, Unicode punctuation, repeated n-grams, and unique-word ratio. Exact duplicates are SHA-256 of the whitespace-collapsed text. Near-duplicates are character n-gram MinHash; below the pairwise limit every pair is scored, above it LSH proposes candidates and the MinHash estimate confirms them.

```bash
uv run bangla-data --config configs/data/sample.yaml
# full open mix, capped at 2000 documents per source in the checked-in config:
uv run bangla-data --config configs/data/open_bn.yaml
```

Output is `manifest.json`, `dataset_card.md` from [`templates/dataset_card.md`](templates/dataset_card.md), and `shards/shard-*.jsonl`.

## Tokenizer

Training learns a SentencePiece BPE on the corpus, then appends pieces that are not already in the base vocabulary. Base token ids do not move. New ids start at the old vocabulary size. Bengali spans are segmented with the SentencePiece model; other spans use the base tokenizer. `add_tokens` grows the Hugging Face vocabulary so an embedding resize matches, but Bangla encode/decode goes through `BengaliExtendedTokenizer`, because a stock BPE model does not apply the new pieces as subword merges by itself.

New embedding rows are the mean of the pretrained rows. Existing rows are copied back from a snapshot so the mean step cannot change them. Tied input and output embeddings are detected by storage identity.

```bash
uv run bangla-tokenizer train --config configs/tokenizer/sample.yaml
uv run bangla-tokenizer benchmark \
  --config configs/tokenizer/sample.yaml \
  --output results/cpu_smoke/tokenizer_benchmark.json
```

`configs/tokenizer/extend_qwen.yaml` points `base_model` at `Qwen/Qwen2.5-0.5B`. Change that id to the Llama or Qwen checkpoint you are continuing from (`meta-llama/Llama-3.2-1B`, `meta-llama/Llama-3.1-8B`, `Qwen/Qwen2.5-32B`). The sample config does not download a base model; it trains a byte-level BPE on a local English fixture so CI stays offline.

On the four held-out fixture lines, that sample extension used 3.26 tokens per word against 16.9 for the byte-level base. See the notes under `results/cpu_smoke/` before comparing the number to anything else.

## Training

`bangla-train` reads a YAML config.

- `configs/train/smoke_cpu.yaml` — tiny model, 8 steps, CPU. This is the CI smoke.
- `configs/train/fsdp_full_shard.yaml` — FSDP `FULL_SHARD` (ZeRO-3 style), bf16 params, fp32 reductions.
- `configs/train/fsdp_shard_grad_op.yaml` — FSDP `SHARD_GRAD_OP` (ZeRO-2 style).
- `configs/train/ds_zero2.json`, `configs/train/ds_zero3.json` — DeepSpeed. Batch fields are filled from the YAML at launch.
- `configs/train/cpt_1b.yaml`, `cpt_8b.yaml`, `cpt_30b.yaml` — continued pretraining. `cpt_8b_zero3.yaml` is the same 8B run on ZeRO-3.

The loop is gradient accumulation, bf16 autocast when `precision: bf16`, AdamW, linear warmup then cosine decay, gradient clipping, and JSON logs on stdout. Set `logging.wandb` or `logging.tensorboard` to also write those (install `uv sync --extra tracking`). Checkpoints store the model, the optimizer, and the step. `resume_from` continues from that step.

FSDP and DeepSpeed require torchrun (`RANK` must be set). Launch scripts:

| script | scale |
| --- | --- |
| `scripts/launch/torchrun_1x8.sh` | one node, 8 processes |
| `scripts/launch/torchrun_multinode.sh` | default 50 nodes × 8 GPUs, c10d rendezvous |
| `scripts/launch/slurm_1x8.sbatch` | one node |
| `scripts/launch/slurm_multinode.sbatch` | 50 nodes, 8 GPUs per node |

```bash
bash scripts/launch/torchrun_1x8.sh configs/train/cpt_8b.yaml
NNODES=50 NODE_RANK=0 MASTER_ADDR=node0 \
  bash scripts/launch/torchrun_multinode.sh configs/train/cpt_8b.yaml
```

### GPU environment

This repo's lockfile uses the CPU wheel from `download.pytorch.org/whl/cpu`. On a GPU node, install a CUDA build of PyTorch that matches the driver, then install DeepSpeed if you use the ZeRO configs:

```bash
uv sync --extra deepspeed --extra tracking
```

and replace the CPU torch wheel with the CUDA wheel for that machine. The smoke config forces `device: cpu`. The continued-pretraining configs set `device: cuda` and `precision: bf16`.

## Evaluation

Held-out perplexity is mean token NLL, reported as `exp(NLL)`, and is written only after the forward pass runs.

Public tasks are lm-evaluation-harness YAML files:

| task | dataset | licence on the card we follow |
| --- | --- | --- |
| `belebele_bn` | `facebook/belebele` `ben_Beng` | CC BY-SA 4.0, test only |
| `sib200_bn` | `Davlan/sib200` `ben_Beng` | CC BY-SA 4.0 |
| `indicxnli_bn` | `Divyanshu/indicxnli` `bn` | CC BY-NC 4.0 in the dataset card's licensing section |

The CPU report lists them as `not_run`. A GPU score is an lm-eval run, for example the command from `bangla_llm.eval.harness.lm_eval_command`. Install the extra with `uv sync --extra eval` when you are ready to execute it. This repository does not vendor lm-evaluation-harness.

```bash
uv run bangla-eval --config configs/eval/smoke.yaml --output results/cpu_smoke
```

Checkpoints upload through `scripts/push_to_hub.py`. `--dry-run` lists files. `--push` calls the Hub and needs a token from the environment.

```bash
uv run python scripts/push_to_hub.py \
  --checkpoint runs/cpt_8b/checkpoint-500 \
  --repo-id your-org/bangla-llm-8b \
  --dry-run
```

## Planning and team

[`docs/training_plan.md`](docs/training_plan.md) derives parameter counts, `6 * N * D` FLOPs, Adam memory under ZeRO-2 and ZeRO-3, and wall-clock time on HGX H200 and HGX B200 nodes for four cluster sizes. The formulas and the MFU assumption (0.35) are in that file.

[`docs/team.md`](docs/team.md) is the role structure. Md Tanvir Alam is CTO and technical lead. ML research, data engineering, and cluster/MLOps are unfilled and marked hiring.

## What has been run

CPU only, on the fixture:

- the cleaner, end to end, including a streaming read of two records from `wikimedia/wikipedia` `20231101.bn` during development (those articles are not committed)
- the tokenizer benchmark in `results/cpu_smoke/tokenizer_benchmark.json`
- eight optimizer steps of the tiny model, log in `results/cpu_smoke/train_log.jsonl`
- held-out byte perplexity of that checkpoint

No GPU training run, no loss curve from a real pretraining job, and no Belebele / SIB-200 / IndicXNLI score is in this repository. Those go in `results/gpu/` after they exist.

## Roadmap

1. Run the open mix at full scale and publish a dataset card whose statistics come from that run.
2. Train the Bengali extension on that corpus for the 1B, 8B, or 30B-class base named in the training configs, and record fertility against that base tokenizer.
3. Continued pretraining on one 8-GPU node, then the 50-node template, with checkpoints and the stdout log saved.
4. Score the public tasks on those checkpoints and commit the reports under `results/gpu/`.
5. Replace the 0.35 MFU assumption in the training plan with the utilization the run actually sustained.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

CI is [`.github/workflows/ci.yml`](.github/workflows/ci.yml): ruff and pytest on CPU.

## License

Apache-2.0. See [LICENSE](LICENSE). Upstream corpora keep the licences in the data-source table.
