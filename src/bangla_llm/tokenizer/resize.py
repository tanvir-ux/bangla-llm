"""Mean-initialize new embedding rows after a vocabulary resize.

Hugging Face ``resize_token_embeddings`` copies the old rows and draws the
new rows from the model's initializer. Continued pretraining is more stable
when each new row starts at the mean of the pretrained rows. Existing rows
are copied back from a snapshot so the mean step cannot change them.

Tied input and output embeddings are detected by storage identity and are
not written twice.
"""

from __future__ import annotations

import torch
from torch import nn


def _mean_fill(weight: torch.Tensor, old_weight: torch.Tensor, old_size: int, new_size: int) -> None:
    copy_rows = min(old_size, weight.shape[0], old_weight.shape[0])
    weight[:copy_rows].copy_(old_weight[:copy_rows])
    if new_size > old_size:
        mean = old_weight[:old_size].mean(dim=0)
        fill_to = min(new_size, weight.shape[0])
        weight[old_size:fill_to].copy_(mean)


def resize_embeddings_mean(model: nn.Module, new_size: int) -> int:
    """Grow ``model`` embeddings to ``new_size`` and mean-init the new rows.

    The model must implement ``get_input_embeddings`` and
    ``resize_token_embeddings``, which both Hugging Face causal LMs and
    ``TinyCausalLM`` do. Returns the embedding size after resize (a model may
    round the request).
    """
    if not hasattr(model, "get_input_embeddings") or not hasattr(model, "resize_token_embeddings"):
        raise TypeError("model must provide get_input_embeddings and resize_token_embeddings")
    input_embeddings = model.get_input_embeddings()
    if not isinstance(input_embeddings, nn.Embedding):
        raise TypeError("input embeddings must be nn.Embedding")
    old_size = input_embeddings.num_embeddings
    old_input = input_embeddings.weight.detach().clone()
    output_layer = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    old_output = None
    output_is_tied = False
    if isinstance(output_layer, nn.Linear) or isinstance(output_layer, nn.Embedding):
        output_is_tied = output_layer.weight.data_ptr() == input_embeddings.weight.data_ptr()
        if not output_is_tied:
            old_output = output_layer.weight.detach().clone()
    model.resize_token_embeddings(new_size)
    input_embeddings = model.get_input_embeddings()
    actual = input_embeddings.num_embeddings
    with torch.no_grad():
        _mean_fill(input_embeddings.weight, old_input, old_size, actual)
        output_layer = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        if old_output is not None and output_layer is not None:
            if output_layer.weight.data_ptr() != input_embeddings.weight.data_ptr():
                _mean_fill(output_layer.weight, old_output, old_size, actual)
    return actual
