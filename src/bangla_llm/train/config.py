"""YAML training configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bangla_llm.yaml_util import load_yaml


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    output_dir: Path
    max_steps: int
    micro_batch_size: int
    grad_accumulation: int
    seq_len: int
    lr: float
    weight_decay: float
    betas: tuple[float, float]
    warmup_steps: int
    grad_clip: float
    precision: str
    log_every: int
    save_every: int
    resume_from: str | None
    train_path: Path
    text_field: str
    tokenizer: str
    tokenizer_path: str | None
    device: str
    activation_checkpointing: bool
    distributed_backend: str
    fsdp_config: str | None
    deepspeed_config: str | None
    wandb: bool
    wandb_project: str
    tensorboard: bool
    model: dict[str, Any]
    raw: dict[str, Any]


def _require(data: dict[str, Any], key: str) -> Any:
    if key not in data:
        raise ValueError(f"training config is missing {key}")
    return data[key]


def load_train_config(path: str | Path) -> TrainConfig:
    raw = load_yaml(path)
    logging_cfg = raw.get("logging") or {}
    distributed = raw.get("distributed") or {}
    model = _require(raw, "model")
    if model.get("type") not in {"tiny", "hf"}:
        raise ValueError("model.type must be tiny or hf")
    precision = str(raw.get("precision", "bf16"))
    if precision not in {"fp32", "bf16"}:
        raise ValueError("precision must be fp32 or bf16")
    backend = str(distributed.get("backend", "none"))
    if backend not in {"none", "fsdp", "deepspeed"}:
        raise ValueError("distributed.backend must be none, fsdp, or deepspeed")
    tokenizer = str(raw.get("tokenizer", "byte"))
    if tokenizer not in {"byte", "hf"}:
        raise ValueError("tokenizer must be byte or hf")
    betas = raw.get("betas", [0.9, 0.95])
    return TrainConfig(
        seed=int(raw.get("seed", 1)),
        output_dir=Path(_require(raw, "output_dir")),
        max_steps=int(_require(raw, "max_steps")),
        micro_batch_size=int(raw.get("micro_batch_size", 1)),
        grad_accumulation=int(raw.get("grad_accumulation", 1)),
        seq_len=int(raw.get("seq_len", 1024)),
        lr=float(raw.get("lr", 3e-4)),
        weight_decay=float(raw.get("weight_decay", 0.1)),
        betas=(float(betas[0]), float(betas[1])),
        warmup_steps=int(raw.get("warmup_steps", 0)),
        grad_clip=float(raw.get("grad_clip", 1.0)),
        precision=precision,
        log_every=int(raw.get("log_every", 1)),
        save_every=int(raw.get("save_every", 100)),
        resume_from=raw.get("resume_from") or None,
        train_path=Path(_require(raw, "train_path")),
        text_field=str(raw.get("text_field", "text")),
        tokenizer=tokenizer,
        tokenizer_path=raw.get("tokenizer_path"),
        device=str(raw.get("device", "auto")),
        activation_checkpointing=bool(raw.get("activation_checkpointing", False)),
        distributed_backend=backend,
        fsdp_config=distributed.get("fsdp_config"),
        deepspeed_config=distributed.get("deepspeed_config"),
        wandb=bool(logging_cfg.get("wandb", False)),
        wandb_project=str(logging_cfg.get("wandb_project", "bangla-llm")),
        tensorboard=bool(logging_cfg.get("tensorboard", False)),
        model=dict(model),
        raw=raw,
    )


def learning_rate(step: int, base_lr: float, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup, then cosine decay to zero. ``step`` is zero-based."""
    import math

    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    if total_steps == warmup_steps:
        return base_lr
    progress = (step - warmup_steps) / float(total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * cosine
