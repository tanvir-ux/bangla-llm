"""Held-out perplexity for a causal LM.

The score is the exponential of the mean token negative log-likelihood.
Callers label which corpus and which checkpoint produced it. This module
does not fill in a number when the forward pass did not run.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from bangla_llm.train.data import make_loader_sequences


def perplexity_from_sequences(
    model: nn.Module,
    sequences: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> dict[str, float | int]:
    """Mean NLL and perplexity over ``sequences``. Every token is scored."""
    if not sequences:
        raise ValueError("no sequences to score")
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for inputs, labels in sequences:
            inputs = inputs.unsqueeze(0).to(device)
            labels = labels.unsqueeze(0).to(device)
            _, loss = model(inputs, labels)
            if loss is None:
                raise RuntimeError("model did not return a loss")
            tokens = int(labels.numel())
            total_nll += float(loss.item()) * tokens
            total_tokens += tokens
    if was_training:
        model.train()
    mean_nll = total_nll / total_tokens
    return {
        "nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "tokens": total_tokens,
        "sequences": len(sequences),
    }


def perplexity_on_file(
    model: nn.Module,
    path: Path,
    seq_len: int,
    device: torch.device,
    tokenizer: str = "byte",
    tokenizer_path: str | None = None,
    text_field: str = "text",
    max_sequences: int = 32,
) -> dict[str, float | int]:
    sequences = make_loader_sequences(
        path=path,
        text_field=text_field,
        tokenizer=tokenizer,
        tokenizer_path=tokenizer_path,
        seq_len=seq_len,
        min_sequences=max_sequences,
        repeat=False,
    )
    sequences = sequences[:max_sequences]
    result = perplexity_from_sequences(model, sequences, device)
    result["path"] = str(path)
    return result
