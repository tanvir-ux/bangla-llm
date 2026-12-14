"""Continued-pretraining loop.

One step is ``grad_accumulation`` micro-batches. The loss is averaged over
those micro-batches before ``optimizer.step``, which matches a single step
on the concatenated batch when every micro-batch has the same token count.
Precision ``bf16`` enables autocast. The smoke config stays on fp32 CPU.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch import nn

from bangla_llm.train.checkpoint import load_checkpoint, save_checkpoint
from bangla_llm.train.config import TrainConfig, learning_rate, load_train_config
from bangla_llm.train.data import make_loader_sequences, stack_batch
from bangla_llm.train.distributed import (
    apply_deepspeed_batch,
    fsdp_policy_from_file,
    init_process_group,
    is_main_process,
    load_json,
    maybe_init_deepspeed,
    require_torchrun,
    world_size,
    wrap_fsdp,
)
from bangla_llm.train.logger import MetricLogger
from bangla_llm.train.model import build_tiny_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("device cuda was requested but CUDA is not available")
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(config: TrainConfig) -> nn.Module:
    spec = config.model
    if spec["type"] == "tiny":
        return build_tiny_model(spec, config.activation_checkpointing)
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if config.precision == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(spec["name"], torch_dtype=dtype)
    if spec.get("resize_embeddings") == "mean":
        from bangla_llm.tokenizer.resize import resize_embeddings_mean

        if config.tokenizer_path is None and spec.get("tokenizer_path") is None:
            raise ValueError("resize_embeddings mean requires tokenizer_path")
        tokenizer_path = config.tokenizer_path or spec["tokenizer_path"]
        new_size = spec.get("vocab_size")
        if new_size is None:
            from bangla_llm.tokenizer.merge import BengaliExtendedTokenizer

            new_size = BengaliExtendedTokenizer.load(tokenizer_path).vocab_size
        resize_embeddings_mean(model, int(new_size))
    return model


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def train(config: TrainConfig) -> dict[str, Any]:
    """Run ``config.max_steps`` optimizer steps. Returns the last log row."""
    require_torchrun(config.distributed_backend)
    if config.distributed_backend != "none":
        init_process_group(config.distributed_backend)
    set_seed(config.seed)
    device = resolve_device(config.device)
    model = build_model(config)
    model.to(device)
    sequences = make_loader_sequences(
        path=config.train_path,
        text_field=config.text_field,
        tokenizer=config.tokenizer,
        tokenizer_path=config.tokenizer_path,
        seq_len=config.seq_len,
        min_sequences=config.micro_batch_size * config.grad_accumulation * max(config.max_steps, 1),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        betas=config.betas,
        weight_decay=config.weight_decay,
    )
    start_step = 0
    if config.resume_from:
        start_step = load_checkpoint(config.resume_from, model, optimizer)
        _move_optimizer_state(optimizer, device)
    engine = None
    if config.distributed_backend == "fsdp":
        if not config.fsdp_config:
            raise ValueError("distributed.fsdp_config is required when backend is fsdp")
        spec = fsdp_policy_from_file(config.fsdp_config)
        model = wrap_fsdp(model, spec, device)
    elif config.distributed_backend == "deepspeed":
        if not config.deepspeed_config:
            raise ValueError("distributed.deepspeed_config is required when backend is deepspeed")
        ds_config = apply_deepspeed_batch(
            load_json(config.deepspeed_config),
            micro_batch=config.micro_batch_size,
            grad_accumulation=config.grad_accumulation,
            grad_clip=config.grad_clip,
            world_size=world_size(),
        )
        engine = maybe_init_deepspeed(model, optimizer, ds_config)
    logger = MetricLogger(
        output_dir=config.output_dir,
        wandb_enabled=config.wandb and is_main_process(),
        wandb_project=config.wandb_project,
        tensorboard=config.tensorboard and is_main_process(),
        config=config.raw,
    )
    autocast_device = device.type
    last: dict[str, Any] = {"step": start_step}
    model.train()
    try:
        for step in range(start_step, config.max_steps):
            if engine is None:
                optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step, config.lr, config.warmup_steps, config.max_steps)
            param_groups = optimizer.param_groups
            if engine is not None and hasattr(engine, "optimizer"):
                param_groups = getattr(engine.optimizer, "param_groups", param_groups)
            for group in param_groups:
                group["lr"] = lr
            loss_sum = 0.0
            token_count = 0
            for micro in range(config.grad_accumulation):
                cursor = step * config.grad_accumulation * config.micro_batch_size
                cursor += micro * config.micro_batch_size
                inputs, labels = stack_batch(sequences, cursor, config.micro_batch_size, device)
                token_count += int(labels.numel())
                if engine is not None:
                    # DeepSpeed applies gradient_accumulation_steps from its config.
                    # step() is a no-op until that many backwards have run.
                    output = engine(inputs, labels=labels)
                    loss = output[1] if isinstance(output, tuple) else output.loss
                    engine.backward(loss)
                    engine.step()
                    loss_sum += float(loss.detach().item())
                    continue
                with torch.autocast(
                    device_type=autocast_device,
                    dtype=torch.bfloat16,
                    enabled=config.precision == "bf16",
                ):
                    _, loss = model(inputs, labels)
                if loss is None:
                    raise RuntimeError("model did not return a loss")
                (loss / config.grad_accumulation).backward()
                loss_sum += float(loss.detach().item())
            if engine is not None:
                grad_norm = None
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip))
                optimizer.step()
            finished = step + 1
            mean_loss = loss_sum / config.grad_accumulation
            if finished % config.log_every == 0 and is_main_process():
                row = {
                    "loss": mean_loss,
                    "lr": lr,
                    "tokens": token_count * world_size(),
                    "grad_norm": grad_norm,
                }
                logger.log(finished, row)
                last = {"step": finished, **row}
            if finished % config.save_every == 0 or finished == config.max_steps:
                save_checkpoint(
                    config.output_dir / f"checkpoint-{finished}",
                    engine.module if engine is not None else model,
                    optimizer,
                    finished,
                    config.raw,
                )
    finally:
        logger.close()
    return last


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Continued pretraining for Bangla LMs")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = load_train_config(args.config)
    train(config)
    return 0
