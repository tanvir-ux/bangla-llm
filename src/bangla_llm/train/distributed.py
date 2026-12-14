"""FSDP and DeepSpeed setup.

The CPU smoke config uses ``distributed.backend: none``. FSDP wrapping runs
only when the process was launched with torchrun (``RANK`` is set). DeepSpeed
is imported only for that backend. JSON configs in ``configs/train`` are the
ZeRO-2 and ZeRO-3 templates; batch fields are filled from the YAML so one
file serves every launch size.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from bangla_llm.yaml_util import load_yaml

_DTYPE = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

_LAYER_NAMES = {
    "Block",
    "LlamaDecoderLayer",
    "Qwen2DecoderLayer",
    "Qwen3DecoderLayer",
    "MistralDecoderLayer",
}


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def apply_deepspeed_batch(
    config: dict[str, Any],
    micro_batch: int,
    grad_accumulation: int,
    grad_clip: float,
    world_size: int,
) -> dict[str, Any]:
    """Fill DeepSpeed ``auto`` batch fields from the training YAML."""
    filled = json.loads(json.dumps(config))
    filled["train_micro_batch_size_per_gpu"] = micro_batch
    filled["gradient_accumulation_steps"] = grad_accumulation
    filled["gradient_clipping"] = grad_clip
    filled["train_batch_size"] = micro_batch * grad_accumulation * world_size
    return filled


def fsdp_policy_from_file(path: str | Path) -> dict[str, Any]:
    spec = load_yaml(path)
    strategy = spec.get("sharding_strategy", "FULL_SHARD")
    allowed = {"FULL_SHARD", "SHARD_GRAD_OP", "HYBRID_SHARD", "NO_SHARD"}
    if strategy not in allowed:
        raise ValueError(f"sharding_strategy must be one of {sorted(allowed)}")
    precision = spec.get("mixed_precision") or {}
    for key in ("param_dtype", "reduce_dtype", "buffer_dtype"):
        value = precision.get(key, "bf16" if key != "reduce_dtype" else "fp32")
        if value not in _DTYPE:
            raise ValueError(f"mixed_precision.{key} must be one of {sorted(_DTYPE)}")
    return spec


def _layer_classes(model: nn.Module) -> set[type]:
    found: set[type] = set()
    for module in model.modules():
        if module.__class__.__name__ in _LAYER_NAMES:
            found.add(module.__class__)
    return found


def wrap_fsdp(model: nn.Module, spec: dict[str, Any], device: torch.device) -> nn.Module:
    """Wrap ``model`` in FSDP. The default process group must already exist."""
    import functools

    from torch.distributed.fsdp import CPUOffload, MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    strategies = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
        "NO_SHARD": ShardingStrategy.NO_SHARD,
    }
    precision = spec.get("mixed_precision") or {}
    mixed = MixedPrecision(
        param_dtype=_DTYPE[precision.get("param_dtype", "bf16")],
        reduce_dtype=_DTYPE[precision.get("reduce_dtype", "fp32")],
        buffer_dtype=_DTYPE[precision.get("buffer_dtype", "bf16")],
    )
    classes = _layer_classes(model)
    kwargs: dict[str, Any] = {
        "sharding_strategy": strategies[spec.get("sharding_strategy", "FULL_SHARD")],
        "mixed_precision": mixed,
        "use_orig_params": bool(spec.get("use_orig_params", True)),
        "cpu_offload": CPUOffload(offload_params=True) if spec.get("cpu_offload") else None,
        "device_id": device if device.type == "cuda" else None,
    }
    if classes:
        kwargs["auto_wrap_policy"] = functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=classes,
        )
    return FSDP(model, **kwargs)


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def require_torchrun(backend: str) -> None:
    if backend in {"fsdp", "deepspeed"} and "RANK" not in os.environ:
        raise SystemExit(
            f"distributed.backend={backend} must be launched with torchrun "
            "(RANK is not set). See scripts/launch/."
        )


def init_process_group(backend_name: str) -> None:
    import torch.distributed as dist

    if backend_name == "none" or dist.is_initialized():
        return
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend)


def maybe_init_deepspeed(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    ds_config: dict[str, Any],
) -> Any:
    try:
        import deepspeed
    except ImportError as exc:
        raise SystemExit("deepspeed is not installed. Install the extra: uv sync --extra deepspeed") from exc
    engine, _, _, _ = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        config=ds_config,
        model_parameters=[parameter for parameter in model.parameters() if parameter.requires_grad],
    )
    return engine
