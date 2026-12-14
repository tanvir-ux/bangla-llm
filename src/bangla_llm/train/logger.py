"""Stdout JSON logs, plus optional Weights & Biases and TensorBoard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class MetricLogger:
    def __init__(
        self,
        output_dir: Path,
        wandb_enabled: bool,
        wandb_project: str,
        tensorboard: bool,
        config: dict[str, Any],
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.path = output_dir / "train_log.jsonl"
        self._handle = self.path.open("a", encoding="utf-8")
        self._wandb = None
        self._tb = None
        if wandb_enabled:
            try:
                import wandb
            except ImportError as exc:
                raise SystemExit(
                    "logging.wandb is true but wandb is not installed. "
                    "Install the extra: uv sync --extra tracking"
                ) from exc
            self._wandb = wandb.init(project=wandb_project, config=config)
        if tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as exc:
                raise SystemExit(
                    "logging.tensorboard is true but tensorboard is not installed. "
                    "Install the extra: uv sync --extra tracking"
                ) from exc
            self._tb = SummaryWriter(log_dir=str(output_dir / "tb"))

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        row = {"step": step, **metrics}
        line = json.dumps(row, ensure_ascii=False)
        print(line, flush=True)
        self._handle.write(line + "\n")
        self._handle.flush()
        if self._wandb is not None:
            self._wandb.log(row, step=step)
        if self._tb is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self._tb.add_scalar(key, value, step)

    def close(self) -> None:
        self._handle.close()
        if self._tb is not None:
            self._tb.close()
        if self._wandb is not None:
            self._wandb.finish()
