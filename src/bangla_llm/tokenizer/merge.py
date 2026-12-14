"""Merge a SentencePiece Bengali vocabulary into a base Hugging Face tokenizer.

Base token ids are left unchanged. SentencePiece pieces that are not already
in the base vocabulary receive new ids starting at ``len(base)``. Bengali
spans are segmented with the SentencePiece model; other spans are segmented
with the base tokenizer. Adding the pieces with ``add_tokens`` grows
``len(tokenizer)`` so an embedding resize matches the extended id space, but
encode/decode for Bangla goes through this class: a stock BPE model does not
apply the new pieces as subword merges by itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sentencepiece as spm

from bangla_llm.data.normalize import DANDA, DOUBLE_DANDA, ZWJ, ZWNJ

_CONTROL_PREFIXES = ("<unk>", "<s>", "</s>", "<pad>")


def _is_bengali_char(char: str) -> bool:
    code = ord(char)
    if 0x0980 <= code <= 0x09FF:
        return True
    if char in (DANDA, DOUBLE_DANDA, ZWJ, ZWNJ):
        return True
    return False


def split_script_spans(text: str) -> list[tuple[str, str]]:
    """Split text into ``("bn", span)`` and ``("other", span)`` pieces.

    Whitespace between Bengali characters stays inside the Bengali span so
    SentencePiece can see word boundaries.
    """
    if not text:
        return []
    labels: list[str] = []
    for char in text:
        if char.isspace():
            labels.append("s")
        elif _is_bengali_char(char):
            labels.append("b")
        else:
            labels.append("o")
    for index, label in enumerate(labels):
        if label != "s":
            continue
        prev = next((labels[j] for j in range(index - 1, -1, -1) if labels[j] != "s"), None)
        nxt = next((labels[j] for j in range(index + 1, len(labels)) if labels[j] != "s"), None)
        if prev == "b" and nxt == "b":
            labels[index] = "b"
        elif prev == "o" and nxt == "o":
            labels[index] = "o"
        elif prev == "b":
            labels[index] = "b"
        elif prev == "o":
            labels[index] = "o"
        else:
            labels[index] = "o"
    spans: list[tuple[str, str]] = []
    start = 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            kind = "bn" if labels[start] == "b" else "other"
            spans.append((kind, text[start:index]))
            start = index
    return spans


@dataclass
class AddedPiece:
    id: int
    piece: str


class BengaliExtendedTokenizer:
    """Base tokenizer plus a SentencePiece model for Bengali spans."""

    def __init__(
        self,
        base: Any,
        sp_model: spm.SentencePieceProcessor,
        piece_to_id: dict[str, int],
        added: list[AddedPiece],
        base_vocab_size: int,
    ) -> None:
        self.base = base
        self.sp = sp_model
        self.piece_to_id = piece_to_id
        self.added = added
        self.base_vocab_size = base_vocab_size
        self.id_to_piece = {item.id: item.piece for item in added}
        self._base_id_to_token = {index: token for token, index in base.get_vocab().items()}

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(self.added)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for kind, span in split_script_spans(text):
            if not span:
                continue
            if kind == "bn":
                ids.extend(self._encode_bengali(span))
            else:
                ids.extend(self.base.encode(span, add_special_tokens=False))
        if add_special_tokens:
            bos = getattr(self.base, "bos_token_id", None)
            eos = getattr(self.base, "eos_token_id", None)
            if bos is not None:
                ids = [bos, *ids]
            if eos is not None:
                ids = [*ids, eos]
        return ids

    def _encode_bengali(self, span: str) -> list[int]:
        pieces = self.sp.encode(span, out_type=str)
        ids: list[int] = []
        for piece in pieces:
            mapped = self.piece_to_id.get(piece)
            if mapped is not None:
                ids.append(mapped)
                continue
            surface = piece.replace("\u2581", " ")
            ids.extend(self.base.encode(surface, add_special_tokens=False))
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        parts: list[str] = []
        base_ids: list[int] = []

        def flush_base() -> None:
            if not base_ids:
                return
            parts.append(self.base.decode(base_ids, skip_special_tokens=skip_special_tokens))
            base_ids.clear()

        for index in ids:
            piece = self.id_to_piece.get(index)
            if piece is None:
                base_ids.append(index)
                continue
            flush_base()
            parts.append(piece.replace("\u2581", " "))
        flush_base()
        return "".join(parts)

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.base.save_pretrained(path / "base")
        model_file = path / "bengali.model"
        proto = self.sp.serialized_model_proto()
        model_file.write_bytes(proto)
        manifest = {
            "base_vocab_size": self.base_vocab_size,
            "vocab_size": self.vocab_size,
            "added": [{"id": item.id, "piece": item.piece} for item in self.added],
        }
        (path / "extended_vocab.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> BengaliExtendedTokenizer:
        from transformers import AutoTokenizer

        path = Path(directory)
        base = AutoTokenizer.from_pretrained(path / "base")
        manifest = json.loads((path / "extended_vocab.json").read_text(encoding="utf-8"))
        processor = spm.SentencePieceProcessor()
        processor.Load(str(path / "bengali.model"))
        added = [AddedPiece(id=int(item["id"]), piece=item["piece"]) for item in manifest["added"]]
        piece_to_id = {item.piece: item.id for item in added}
        # Pieces that reused a base id are stored only in piece_to_id if present.
        for item in manifest.get("reused", []):
            piece_to_id[item["piece"]] = int(item["id"])
        return cls(
            base=base,
            sp_model=processor,
            piece_to_id=piece_to_id,
            added=added,
            base_vocab_size=int(manifest["base_vocab_size"]),
        )


def _content_pieces(processor: spm.SentencePieceProcessor) -> list[str]:
    pieces: list[str] = []
    for index in range(processor.get_piece_size()):
        if processor.is_control(index) or processor.is_unknown(index) or processor.is_unused(index):
            continue
        piece = processor.id_to_piece(index)
        if piece in _CONTROL_PREFIXES:
            continue
        pieces.append(piece)
    return pieces


def merge_sentencepiece(
    base: Any,
    processor: spm.SentencePieceProcessor,
) -> BengaliExtendedTokenizer:
    """Assign new ids to SentencePiece pieces missing from ``base``."""
    base_vocab = base.get_vocab()
    base_size = len(base_vocab)
    piece_to_id: dict[str, int] = {}
    added: list[AddedPiece] = []
    reused: list[dict[str, Any]] = []
    next_id = base_size
    new_tokens: list[str] = []
    for piece in _content_pieces(processor):
        if piece in base_vocab:
            piece_to_id[piece] = int(base_vocab[piece])
            reused.append({"id": int(base_vocab[piece]), "piece": piece})
            continue
        piece_to_id[piece] = next_id
        added.append(AddedPiece(id=next_id, piece=piece))
        new_tokens.append(piece)
        next_id += 1
    if new_tokens:
        base.add_tokens(new_tokens)
    extended = BengaliExtendedTokenizer(
        base=base,
        sp_model=processor,
        piece_to_id=piece_to_id,
        added=added,
        base_vocab_size=base_size,
    )
    # Stash reused pieces so save/load keeps ids that already existed.
    extended._reused = reused  # type: ignore[attr-defined]
    return extended


def save_extended(tokenizer: BengaliExtendedTokenizer, directory: str | Path) -> None:
    tokenizer.save(directory)
    reused = getattr(tokenizer, "_reused", [])
    path = Path(directory) / "extended_vocab.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["reused"] = reused
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def train_and_merge(config: dict[str, Any]) -> BengaliExtendedTokenizer:
    """Train SentencePiece from ``config`` and merge it into the base tokenizer."""
    from bangla_llm.tokenizer.train import load_texts, train_sentencepiece, write_corpus_file

    output_dir = Path(config["output_dir"])
    texts = load_texts(Path(config["corpus"]), config.get("text_field", "text"))
    corpus_file = output_dir / "corpus.txt"
    write_corpus_file(texts, corpus_file)
    model_path = train_sentencepiece(
        corpus_file=corpus_file,
        model_prefix=output_dir / "bengali_sp",
        vocab_size=int(config.get("vocab_size", 8000)),
        model_type=str(config.get("model_type", "bpe")),
        character_coverage=float(config.get("character_coverage", 1.0)),
        byte_fallback=bool(config.get("byte_fallback", True)),
    )
    processor = spm.SentencePieceProcessor()
    processor.Load(str(model_path))
    base = load_base_tokenizer(config)
    pristine = output_dir / "base_original"
    if not pristine.is_dir():
        base.save_pretrained(pristine)
    extended = merge_sentencepiece(base, processor)
    save_extended(extended, output_dir)
    return extended


def load_base_tokenizer(config: dict[str, Any]) -> Any:
    """Load a base tokenizer from a local directory or a Hugging Face model id.

    ``base_corpus`` trains a throwaway byte-level BPE so the sample config
    can run without downloading a Llama or Qwen tokenizer. Production configs
    set ``base_model`` instead.
    """
    from transformers import AutoTokenizer

    from bangla_llm.tokenizer.train import build_bytelevel_bpe

    if config.get("base_tokenizer_path"):
        return AutoTokenizer.from_pretrained(config["base_tokenizer_path"])
    if config.get("base_corpus"):
        output = Path(config["output_dir"]) / "base_original"
        build_bytelevel_bpe(
            Path(config["base_corpus"]),
            output,
            vocab_size=int(config.get("base_vocab_size", 400)),
        )
        return AutoTokenizer.from_pretrained(output)
    model_id = config.get("base_model")
    if not model_id:
        raise ValueError("config needs base_tokenizer_path, base_corpus, or base_model")
    return AutoTokenizer.from_pretrained(model_id)
