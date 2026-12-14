"""A small causal Transformer used by the CPU smoke run.

The block is pre-norm, with a fused QKV projection and a GELU MLP. It is
not a Llama checkpoint. Production configs load a Hugging Face causal LM
instead. ``resize_token_embeddings`` only allocates the new matrix; call
``resize_embeddings_mean`` to initialize new rows.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, channels = hidden.shape
        qkv = self.qkv(hidden).view(batch, length, 3, self.n_heads, self.head_dim)
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.proj(attended)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm_1 = nn.RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm_2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.GELU(),
            nn.Linear(d_ff, d_model, bias=False),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.attn(self.norm_1(hidden))
        hidden = hidden + self.mlp(self.norm_2(hidden))
        return hidden


class TinyCausalLM(nn.Module):
    """Decoder-only language model with tied embeddings."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.activation_checkpointing = activation_checkpointing
        self.tok = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, d_ff) for _ in range(n_layers))
        self.norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight

    def get_input_embeddings(self) -> nn.Embedding:
        return self.tok

    def get_output_embeddings(self) -> nn.Linear:
        return self.head

    def resize_token_embeddings(self, new_size: int) -> nn.Embedding:
        old = self.tok
        new = nn.Embedding(new_size, old.embedding_dim)
        copied = min(old.num_embeddings, new_size)
        with torch.no_grad():
            new.weight[:copied].copy_(old.weight[:copied])
        self.tok = new
        self.head = nn.Linear(new_size, old.embedding_dim, bias=False)
        self.head.weight = new.weight
        self.vocab_size = new_size
        return new

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden = self.tok(input_ids)
        for block in self.blocks:
            if self.activation_checkpointing and self.training:
                hidden = torch.utils.checkpoint.checkpoint(block, hidden, use_reentrant=False)
            else:
                hidden = block(hidden)
        logits = self.head(self.norm(hidden))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.reshape(-1))
        return logits, loss


def build_tiny_model(spec: dict, activation_checkpointing: bool) -> TinyCausalLM:
    return TinyCausalLM(
        vocab_size=int(spec["vocab_size"]),
        d_model=int(spec["hidden_size"]),
        n_layers=int(spec["num_layers"]),
        n_heads=int(spec["num_heads"]),
        d_ff=int(spec["intermediate_size"]),
        activation_checkpointing=activation_checkpointing,
    )
