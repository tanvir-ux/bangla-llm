# Team

Bangla LLM program, Alawaf Technologies Limited.

## Leadership

**Md Tanvir Alam** — CTO and technical lead.

Owns technical direction for this repository: corpus pipeline, Bengali tokenizer extension, continued-pretraining recipe, evaluation, and the training plan. Reviews data, tokenizer, and distributed-training changes before a GPU run.

## Roles

### ML research — hiring

Unfilled.

Owns architecture choice within the shapes in the training plan, the continued-pretraining and cooldown schedule, ablation design, and reading evaluation reports. Does not publish a score that a run did not produce.

### Data engineering — hiring

Unfilled.

Owns acquisition under the licences in [`docs/data_sources.md`](data_sources.md), operation of the cleaning pipeline, dedup at full corpus scale, and dataset cards for anything that is published.

### Cluster and MLOps — hiring

Unfilled.

Owns Slurm and torchrun launches, FSDP and DeepSpeed configs on the 8-GPU nodes, checkpoint storage, stdout and optional Weights & Biases or TensorBoard logging, and the path from a checkpoint to `scripts/push_to_hub.py`.

## Hiring plan

The three seats above are open. Until they are filled, the CTO and technical lead is the owner of every component in this repository. A seat is filled by naming the person in this file. No other names belong here until then.
