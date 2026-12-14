# Results

This directory is for measurements this repository actually produced.

| path | what it is |
| --- | --- |
| [`cpu_smoke/`](cpu_smoke/) | CPU runs of the fixture pipeline, the tokenizer benchmark, the tiny training smoke, and held-out perplexity of that tiny model. See [`cpu_smoke/NOTES.md`](cpu_smoke/NOTES.md). |
| [`gpu/`](gpu/) | Empty on purpose. Loss curves, checkpoint evals, and public Bangla benchmark scores go here after a GPU run writes them. Do not add a number that a run did not produce. |

Regenerate the CPU smoke files with `bash scripts/run_cpu_smoke.sh`.
