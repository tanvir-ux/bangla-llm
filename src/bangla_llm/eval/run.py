"""Load a smoke checkpoint and write an evaluation report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from bangla_llm.eval.harness import load_tasks, not_run_record
from bangla_llm.eval.perplexity import perplexity_on_file
from bangla_llm.eval.report import build_report, write_report
from bangla_llm.train.checkpoint import load_checkpoint
from bangla_llm.train.config import TrainConfig, load_train_config
from bangla_llm.train.model import build_tiny_model
from bangla_llm.yaml_util import load_yaml


def _load_smoke_model(train_config: TrainConfig, checkpoint: Path) -> torch.nn.Module:
    if train_config.model.get("type") != "tiny":
        raise SystemExit(
            "The CPU eval path loads the tiny smoke model. "
            "Score a Hugging Face checkpoint with lm_eval; see docs in configs/eval/tasks."
        )
    model = build_tiny_model(train_config.model, activation_checkpointing=False)
    load_checkpoint(checkpoint, model)
    return model


def run_eval(config_path: str | Path, output_dir: str | Path | None = None) -> dict[str, Any]:
    spec = load_yaml(config_path)
    train_config = load_train_config(spec["train_config"])
    checkpoint = Path(spec["checkpoint"])
    heldout = Path(spec["heldout_path"])
    device = torch.device(spec.get("device", "cpu"))
    model = _load_smoke_model(train_config, checkpoint)
    model.to(device)
    measured_ppl = perplexity_on_file(
        model,
        path=heldout,
        seq_len=int(spec.get("seq_len", train_config.seq_len)),
        device=device,
        tokenizer=train_config.tokenizer,
        tokenizer_path=train_config.tokenizer_path,
        max_sequences=int(spec.get("max_sequences", 8)),
    )
    measured = [
        {
            "task": "heldout_perplexity",
            "metric": "perplexity",
            "value": measured_ppl["perplexity"],
            "nll": measured_ppl["nll"],
            "tokens": measured_ppl["tokens"],
            "status": "measured",
            "detail": (
                "CPU smoke perplexity of the tiny model on the held-out sample file. "
                "Not a Bangla benchmark score."
            ),
        }
    ]
    skipped = [not_run_record(task) for task in load_tasks() if task["task"] != "heldout_perplexity"]
    report = build_report(
        checkpoint=str(checkpoint),
        measured=measured,
        skipped=skipped,
        note=str(
            spec.get(
                "note",
                "CPU smoke report. Public tasks stay not_run until a GPU eval writes them.",
            )
        ),
    )
    destination = Path(output_dir or spec.get("output_dir", "results/cpu_smoke"))
    write_report(report, destination)
    return report
