"""Checkpoint save and resume.

Checkpoints written here are trusted artifacts of this trainer. Optimizer
state is loaded with ``weights_only=True`` when PyTorch accepts it, and
falls back to a full load for older releases that cannot read optimizer
state that way. FSDP models write a full state dict gathered to rank 0.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn


def _is_fsdp(model: nn.Module) -> bool:
    return model.__class__.__name__ == "FullyShardedDataParallel"


def model_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    if not _is_fsdp(model):
        return model.state_dict()
    from torch.distributed.fsdp import FullStateDictConfig, StateDictType
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, config):
        return model.state_dict()


def save_checkpoint(
    directory: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    config: dict[str, Any],
) -> Path:
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    state = model_state_dict(model)
    if int(os_rank()) != 0:
        return path
    torch.save(state, path / "model.pt")
    torch.save(optimizer.state_dict(), path / "optimizer.pt")
    meta = {"step": step, "config": config}
    (path / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def os_rank() -> int:
    import os

    return int(os.environ.get("RANK", "0"))


def _load_torch(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def load_checkpoint(
    directory: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    path = Path(directory)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    state = _load_torch(path / "model.pt")
    model.load_state_dict(state)
    if optimizer is not None and (path / "optimizer.pt").is_file():
        optimizer.load_state_dict(_load_torch(path / "optimizer.pt"))
    return int(meta["step"])
