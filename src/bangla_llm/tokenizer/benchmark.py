"""Token fertility and compression against a base tokenizer.

Fertility is tokens per whitespace-separated word (lower means the tokenizer
wastes fewer tokens on the same text). Compression is characters per token
and UTF-8 bytes per token (higher characters per token means a denser code).
Numbers from this module are measurements of the tokenizers passed in, on the
texts passed in. They are not model-quality scores.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol


class Encoder(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


def _tokens(encoder: Encoder, text: str) -> list[int]:
    try:
        return list(encoder.encode(text, add_special_tokens=False))
    except TypeError:
        return list(encoder.encode(text))


def summarize(encoder: Encoder, texts: list[str]) -> dict[str, float | int]:
    """Aggregate fertility and compression over ``texts``."""
    words = 0
    chars = 0
    raw_bytes = 0
    tokens = 0
    for text in texts:
        if not text:
            continue
        words += max(len(text.split()), 1)
        chars += len(text)
        raw_bytes += len(text.encode("utf-8"))
        tokens += len(_tokens(encoder, text))
    if tokens == 0:
        raise ValueError("encoder produced zero tokens")
    return {
        "documents": sum(1 for text in texts if text),
        "words": words,
        "chars": chars,
        "bytes": raw_bytes,
        "tokens": tokens,
        "tokens_per_word": tokens / words,
        "tokens_per_char": tokens / chars,
        "chars_per_token": chars / tokens,
        "bytes_per_token": raw_bytes / tokens,
    }


def benchmark_tokenizers(
    base: Encoder,
    extended: Encoder,
    texts: list[str],
    label: str = "sample",
) -> dict[str, Any]:
    """Compare ``extended`` with ``base`` on the same texts."""
    base_stats = summarize(base, texts)
    extended_stats = summarize(extended, texts)
    return {
        "label": label,
        "note": (
            "Measured on the texts in this run. Fertility is tokens per word; "
            "lower is better. chars_per_token is the compression figure; higher is better."
        ),
        "base": base_stats,
        "extended": extended_stats,
        "fertility_ratio_extended_over_base": (
            extended_stats["tokens_per_word"] / base_stats["tokens_per_word"]
        ),
        "compression_ratio_extended_over_base": (
            extended_stats["chars_per_token"] / base_stats["chars_per_token"]
        ),
    }


def write_benchmark(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
