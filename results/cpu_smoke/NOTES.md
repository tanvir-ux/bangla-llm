# CPU smoke measurements

Produced by `bash scripts/run_cpu_smoke.sh` on the fixture in `data/sample/`. These are not Bangla benchmark scores and not GPU training curves.

The base tokenizer in the fertility table is a byte-level BPE trained on `data/sample/english.txt`. It is not a Llama or Qwen production vocabulary. The extended tokenizer is a SentencePiece BPE (vocabulary requested: 400, byte fallback off) merged onto that base.

## Corpus pipeline

`pipeline_manifest.json`, 23 fixture documents:

| | |
| --- | ---: |
| input | 23 |
| dropped empty | 1 |
| dropped language heuristic | 3 |
| dropped quality | 2 (1 repetition, 1 digits) |
| dropped exact duplicate | 1 |
| dropped near duplicate | 1 |
| output | 15 |

Four JSONL shards, `max_docs` 4.

## Tokenizer benchmark

`tokenizer_benchmark.json`, four held-out fixture lines (50 words, 313 characters, 845 bytes):

| | tokens | tokens/word | chars/token |
| --- | ---: | ---: | ---: |
| byte-level base | 845 | 16.9 | 0.370 |
| Bengali extension | 163 | 3.26 | 1.920 |

Fertility ratio (extended / base) = 0.193. Bytes per token on the base is 1.0, which is what a byte tokenizer does on this text.

## Tiny training smoke

`train_log.jsonl`. `configs/train/smoke_cpu.yaml`: 2-layer model, hidden size 64, byte vocabulary 257, 8 optimizer steps, CPU, fp32. Loss is mean token NLL on repeated fixture bytes.

| step | loss |
| ---: | ---: |
| 1 | 58.393 |
| 8 | 14.759 |

The drop shows the step loop, AdamW, and the cosine schedule ran. It is not a language-model loss in the usual word-level sense.

## Held-out perplexity

`eval_report.json`, checkpoint `runs/smoke/checkpoint-8`, 128 byte tokens from `data/sample/heldout.txt` (no repeat of the file):

| | |
| --- | ---: |
| mean NLL | 14.865 |
| perplexity, exp(NLL) | 2.856e6 |

A uniform distribution over 257 byte ids would have NLL `ln(257) ≈ 5.55`. This checkpoint is still far from that on held-out bytes, which matches a randomly initialized tiny net after eight steps. Belebele, SIB-200, and IndicXNLI are listed in the report as `not_run`.
