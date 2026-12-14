"""Pack text into fixed-length causal-LM sequences.

The smoke tokenizer is a byte tokenizer: each UTF-8 byte is an id in
``0..255`` and ``256`` is the document boundary. That keeps the CPU smoke
run independent of a downloaded vocabulary. ``tokenizer: hf`` uses a saved
extended tokenizer or any Hugging Face tokenizer directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

EOS_BYTE = 256
BYTE_VOCAB = 257


def encode_bytes(text: str) -> list[int]:
    return list(text.encode("utf-8")) + [EOS_BYTE]


def load_text_blobs(path: Path, text_field: str) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".jsonl":
        texts: list[str] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                value = row.get(text_field, "")
                if value:
                    texts.append(str(value))
        return texts
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _encode_documents(texts: list[str], tokenizer: str, tokenizer_path: str | None) -> list[int]:
    if tokenizer == "byte":
        ids: list[int] = []
        for text in texts:
            ids.extend(encode_bytes(text))
        return ids
    if tokenizer == "hf":
        if not tokenizer_path:
            raise ValueError("tokenizer hf requires tokenizer_path")
        from bangla_llm.tokenizer.merge import BengaliExtendedTokenizer

        extended_vocab = Path(tokenizer_path) / "extended_vocab.json"
        if extended_vocab.is_file():
            encoder = BengaliExtendedTokenizer.load(tokenizer_path)
        else:
            from transformers import AutoTokenizer

            encoder = AutoTokenizer.from_pretrained(tokenizer_path)
        eos = getattr(encoder, "eos_token_id", None)
        ids = []
        for text in texts:
            piece = list(encoder.encode(text, add_special_tokens=False))
            if eos is not None:
                piece.append(int(eos))
            ids.extend(piece)
        return ids
    raise ValueError(f"unknown tokenizer: {tokenizer}")


def pack_sequences(
    token_ids: list[int],
    seq_len: int,
    min_sequences: int,
    repeat: bool = True,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Chunk ``token_ids`` into (input, labels) pairs of length ``seq_len``.

    When ``repeat`` is true the stream is tiled until at least ``min_sequences``
    windows exist. The smoke corpus is short, so training turns that on.
    Evaluation leaves it off and scores only the real tokens.
    """
    if seq_len < 2:
        raise ValueError("seq_len must be >= 2")
    if not token_ids:
        raise ValueError("no tokens to pack")
    width = seq_len + 1
    stream = list(token_ids)
    guard = 0
    while repeat and len(stream) < width * max(min_sequences, 1):
        stream.extend(token_ids)
        guard += 1
        if guard > 10_000:
            raise RuntimeError("failed to build enough training sequences")
    sequences: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(stream) - width + 1, seq_len):
        chunk = stream[start : start + width]
        inputs = torch.tensor(chunk[:-1], dtype=torch.long)
        labels = torch.tensor(chunk[1:], dtype=torch.long)
        sequences.append((inputs, labels))
        if len(sequences) >= min_sequences:
            break
    if not sequences:
        raise RuntimeError("seq_len is longer than the token stream")
    return sequences


def make_loader_sequences(
    path: Path,
    text_field: str,
    tokenizer: str,
    tokenizer_path: str | None,
    seq_len: int,
    min_sequences: int,
    repeat: bool = True,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    texts = load_text_blobs(path, text_field)
    ids = _encode_documents(texts, tokenizer, tokenizer_path)
    return pack_sequences(ids, seq_len, min_sequences, repeat=repeat)


def stack_batch(
    sequences: list[tuple[torch.Tensor, torch.Tensor]],
    index: int,
    micro_batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack ``micro_batch_size`` windows starting at ``index`` (wrapping)."""
    chosen = []
    labels = []
    for offset in range(micro_batch_size):
        inputs, target = sequences[(index + offset) % len(sequences)]
        chosen.append(inputs)
        labels.append(target)
    return torch.stack(chosen).to(device), torch.stack(labels).to(device)
