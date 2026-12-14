"""Multiple-choice scoring and lm-evaluation-harness launch commands.

Public Bangla tasks are described as lm-eval task YAMLs under
``configs/eval/tasks``. This module validates those files and can build the
``lm_eval`` command line. It does not invent accuracy numbers. A score is
written only after ``lm_eval`` returns, which the CPU smoke run does not do.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from bangla_llm.paths import repo_root
from bangla_llm.yaml_util import load_yaml

_REQUIRED = ("task", "dataset_path", "output_type")


def task_dir() -> Path:
    return repo_root() / "configs" / "eval" / "tasks"


def list_task_files() -> list[Path]:
    return sorted(task_dir().glob("*.yaml"))


def load_task(path: Path) -> dict[str, Any]:
    spec = load_yaml(path)
    missing = [key for key in _REQUIRED if key not in spec]
    if missing:
        raise ValueError(f"{path} is missing {missing}")
    license_name = (spec.get("metadata") or {}).get("license")
    if not license_name:
        raise ValueError(f"{path} metadata.license is required")
    return spec


def load_tasks() -> list[dict[str, Any]]:
    return [load_task(path) for path in list_task_files()]


def continuation_mean_logprob(
    model: nn.Module,
    context_ids: list[int],
    continuation_ids: list[int],
    device: torch.device,
) -> float:
    """Mean log-probability of ``continuation_ids`` given ``context_ids``."""
    if not context_ids:
        raise ValueError("context_ids must be non-empty")
    if not continuation_ids:
        raise ValueError("continuation_ids must be non-empty")
    ids = context_ids + continuation_ids
    inputs = torch.tensor(ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits, _ = model(inputs, None)
        log_probs = torch.log_softmax(logits[0], dim=-1)
    if was_training:
        model.train()
    total = 0.0
    origin = len(context_ids) - 1
    for offset, token in enumerate(continuation_ids):
        total += float(log_probs[origin + offset, token].item())
    return total / len(continuation_ids)


def select_choice(
    model: nn.Module,
    context_ids: list[int],
    choice_ids: list[list[int]],
    device: torch.device,
) -> tuple[int, list[float]]:
    """Return the index of the continuation with the highest mean log-probability."""
    scores = [continuation_mean_logprob(model, context_ids, choice, device) for choice in choice_ids]
    winner = max(range(len(scores)), key=lambda index: scores[index])
    return winner, scores


def lm_eval_command(
    model_path: str,
    tasks: list[str],
    output_path: str,
    batch_size: int = 1,
) -> list[str]:
    """Argument list for the public lm-evaluation-harness CLI.

    The task YAMLs in ``configs/eval/tasks`` are passed with ``--include_path``.
    Running this command requires a GPU-sized checkpoint and the ``lm-eval``
    extra. Nothing in the CPU smoke path executes it.
    """
    return [
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        f"pretrained={model_path}",
        "--tasks",
        ",".join(tasks),
        "--include_path",
        str(task_dir()),
        "--output_path",
        output_path,
        "--batch_size",
        str(batch_size),
    ]


def not_run_record(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "task": spec["task"],
        "dataset_path": spec["dataset_path"],
        "dataset_name": spec.get("dataset_name"),
        "license": (spec.get("metadata") or {}).get("license"),
        "status": "not_run",
        "reason": (
            "No score is recorded. Run lm-evaluation-harness on a GPU checkpoint "
            "with the command from bangla_llm.eval.harness.lm_eval_command."
        ),
    }
