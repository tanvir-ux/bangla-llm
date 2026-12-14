# Training plan

Planning figures for continued pretraining of a Bangla decoder. Every number in the tables is computed by [`bangla_llm.planning.estimate`](../src/bangla_llm/planning/estimate.py). Regenerate them with:

```bash
uv run bangla-plan
```

Nothing in this document is a measured loss, a measured throughput, or a benchmark score. Model FLOPs utilization is an assumption. Token budgets are planning targets, not the output of a scaling-law fit on our runs. GPU runs, when they exist, belong in [`results/`](../results/).

## Architectures

Bias-free SwiGLU decoder with grouped-query attention. Per layer:

```text
kv        = d_model * n_kv_heads / n_heads
attention = 2 * d_model^2 + 2 * d_model * kv          # Q, K, V, O
mlp       = 3 * d_model * d_ff                        # SwiGLU gate, up, down
layer     = attention + mlp + 2 * d_model             # two RMSNorms
```

The total adds input embeddings (`vocab * d_model`), a final RMSNorm (`d_model`), and an untied lm head (`vocab * d_model`) when embeddings are not tied.

| key | family | layers | d_model | heads | kv heads | d_ff | vocab | tied |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1b | Llama 3.2 1B shape | 16 | 2048 | 32 | 8 | 8192 | 128256 | yes |
| 8b | Llama 3.1 8B shape | 32 | 4096 | 32 | 8 | 14336 | 128256 | no |
| 30b | 30B-class planning shape | 60 | 5120 | 40 | 8 | 27648 | 128256 | no |

The 1B and 8B rows are those published configurations (no biases). The 30B row is a planning shape in the same style. It is not a claim that a particular checkpoint file has this count. The loadable 30B-class config in `configs/train/cpt_30b.yaml` names `Qwen/Qwen2.5-32B`, which has its own parameter count.

### 8B arithmetic

```text
kv        = 4096 * 8 / 32 = 1024
attention = 2 * 4096^2 + 2 * 4096 * 1024 = 41,943,040
mlp       = 3 * 4096 * 14336 = 176,160,768
layer     = 41,943,040 + 176,160,768 + 8,192 = 218,112,000
blocks    = 218,112,000 * 32 = 6,979,584,000
embedding = 128256 * 4096 = 525,336,576
lm head   = 525,336,576
final norm = 4,096
total     = 8,030,261,248
```

| model | total | non-embedding | embedding | lm head |
| --- | ---: | ---: | ---: | ---: |
| 1b | 1,235,814,400 | 973,146,112 | 262,668,288 | 0 |
| 8b | 8,030,261,248 | 6,979,588,096 | 525,336,576 | 525,336,576 |
| 30b | 30,569,231,360 | 29,255,889,920 | 656,670,720 | 656,670,720 |

Non-embedding here is total minus input embeddings minus the untied head. The final norm stays in the non-embedding term.

## Token budgets

Three stages, all continued pretraining rather than training from scratch:

1. **continued_pretraining** — the cleaned open mix (Wikipedia Bengali, IndicCorpV2 Bengali, Sangraha verified Bengali).
2. **high_quality_replay** — a second pass that upsamples the curated end of that mix.
3. **cooldown** — a short tail at a lower learning rate.

| model | continued pretraining | high-quality replay | cooldown | stage total | from-scratch 20N |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1b | 20B | 4B | 1B | 25B | 24.7B |
| 8b | 50B | 8B | 2B | 60B | 160.6B |
| 30b | 80B | 12B | 3B | 95B | 611.4B |

`20N` is a from-scratch comparison (`20 * total parameters`), not the budget this plan trains. The selected budgets sit near or under that line for the 1B model and well under it for 8B and 30B, because the run is continued pretraining.

Context for whether those budgets are even a few epochs of public Bangla text, using publisher figures, not our tokenizer:

- CulturaX dataset card, Bangla row: 9.57B tokens under their tokenizer, 12,436,596 documents.
- Sangraha dataset card, Bengali total across splits: about 30.0B tokens. The verified split is the one this pipeline selects (about 10.6B on that card).
- Wikipedia `20231101.bn`: 143,069 articles. This repository has not tokenized that dump, so it does not quote a token count for it.

An 8B continued-pretraining budget of 50B tokens is multiple epochs of those card figures if they are taken at face value. That is a reason to keep the curated replay small, not a measurement of our corpus.

## FLOPs

```text
C = 6 * N * D
```

`N` is the total parameter count, including embeddings. `D` is tokens seen. This is the convention used for the tables. It over-counts embedding FLOPs relative to an estimate that uses non-embedding parameters only, so it is a conservative planning figure. The code also reports the non-embedding count for anyone who wants `6 * N_nonembed * D` instead.

| model | stage | tokens | FLOPs, 6ND |
| --- | --- | ---: | ---: |
| 1b | continued pretraining | 20B | 1.483e20 |
| 8b | continued pretraining | 50B | 2.409e21 |
| 30b | continued pretraining | 80B | 1.467e22 |

Exact integers for every stage are what `uv run bangla-plan` prints. For the reference 8B continued-pretraining run, `6 * 8,030,261,248 * 50,000,000,000 = 2,409,078,374,400,000,000,000`.

## Memory

AdamW in bf16 is counted as **16 bytes per parameter**:

| state | dtype | bytes |
| --- | --- | ---: |
| weights | bf16 | 2 |
| gradients | bf16 | 2 |
| fp32 master weights | fp32 | 4 |
| Adam first moment | fp32 | 4 |
| Adam second moment | fp32 | 4 |

Sharding, for `G` GPUs:

```text
replicated = 16 * N                         # every GPU holds a full copy
zero2      = N * (2 + 14 / G)               # bf16 weights replicated; grads + Adam sharded
zero3      = 16 * N / G                     # FSDP FULL_SHARD / DeepSpeed ZeRO-3
```

Activation checkpointing is estimated as one bf16 residual per layer, not a profile:

```text
activations = n_layers * micro_batch * seq_len * d_model * 2
```

The fit table uses micro-batch 1, sequence length 4096, ZeRO-3 across the 8 GPUs of one node, and that activation term on each GPU. Usable memory is 90% of the marketed GB figure (decimal `10^9` bytes). The other 10% is an allowance for allocator fragmentation, not a measurement.

| GPU | marketed memory | dense BF16 peak | source of the peak |
| --- | ---: | ---: | --- |
| H200 SXM | 141 GB | 989.5 TFLOPS | NVIDIA H200 page lists 1,979 TFLOPS BF16 with sparsity. Dense training does not use 2:4 sparsity, so the peak used here is half. |
| B200 SXM | 180 GB | 2,250 TFLOPS | NVIDIA HGX page lists 36 PFLOPS BF16 for an 8-GPU HGX B200, sparse, and says dense is half. Per GPU that is 2,250 TFLOPS. 180 GB is 1,440 GB on the 8-GPU board divided by 8. |

| model | GB/GPU, ZeRO-3 state + activations | usable H200 GB | usable B200 GB | fits one node |
| --- | ---: | ---: | ---: | --- |
| 1b | 2.74 | 126.90 | 162.00 | yes |
| 8b | 17.13 | 126.90 | 162.00 | yes |
| 30b | 63.66 | 126.90 | 162.00 | yes |

Worked 8B line: `16 * 8,030,261,248 / 8 = 16.06 GB` of sharded Adam state, plus `32 * 4096 * 4096 * 2 = 1.07 GB` of checkpointed activations, equals 17.13 GB. That fits in 126.9 GB usable on an H200. Unsharded Adam state for the same model is `16 * N = 128.5 GB`, which does not fit in 90% of 141 GB, so the 8B configs use FSDP full shard or ZeRO-3 even on a single node.

## Wall-clock

```text
tokens/s/GPU = (MFU * dense_BF16_FLOP/s) / (6 * N)
hours        = D / (tokens/s/GPU * GPUs) / 3600
```

`MFU = 0.35`. Replace it with a measured utilization after a real run; do not treat 0.35 as one. Dense peaks are the table above. A node has 8 GPUs.

Reference workload: **8B continued pretraining, 50B tokens**.

| tranche | nodes | GPUs | what the size is | H200 hours | B200 hours |
| --- | ---: | ---: | --- | ---: | ---: |
| T1 pilot | 8 | 64 | one small cluster | 30.19 | 13.28 |
| T2 cluster | 50 | 400 | the multi-node launch templates (`NNODES` 50, 8 GPUs each) | 4.83 | 2.12 |
| T3 regional | 128 | 1,024 | | 1.89 | 0.83 |
| T4 full | 400 | 3,200 | | 0.60 | 0.27 |

Worked T2 / H200 line:

```text
dense peak     = 989.5e12 FLOP/s
effective      = 0.35 * 989.5e12 = 3.463e14 FLOP/s/GPU
FLOP/token     = 6 * 8,030,261,248 = 4.818e10
tokens/s/GPU   = 3.463e14 / 4.818e10 = 7,188
tokens/s       = 7,188 * 400 GPUs = 2.875e6
seconds        = 50e9 / 2.875e6 = 17,391
hours          = 4.83
```

The same identity produces the other cells. B200's dense peak is 2,250 / 989.5 times H200's, so its hours are that factor shorter (13.28 / 30.19 ≈ 989.5 / 2,250).

These hours are compute-limited estimates. They do not include checkpoint I/O, eval, restarts, or a lower MFU on a memory-bound shape. A measured tokens/s from the first 8B run should replace `MFU` before anyone treats the table as a schedule.
