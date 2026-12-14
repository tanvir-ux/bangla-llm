"""Train a SentencePiece BPE model on Bangla text."""

from __future__ import annotations

from pathlib import Path

import sentencepiece as spm


def write_corpus_file(texts: list[str], path: Path) -> Path:
    """Write one document per line for SentencePiece."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for text in texts:
        flat = " ".join(text.split())
        if flat:
            lines.append(flat)
    if not lines:
        raise ValueError("corpus is empty")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def train_sentencepiece(
    corpus_file: Path,
    model_prefix: Path,
    vocab_size: int,
    model_type: str = "bpe",
    character_coverage: float = 1.0,
    byte_fallback: bool = True,
) -> Path:
    """Train SentencePiece and return the ``.model`` path.

    Normalization inside SentencePiece is identity because the corpus pipeline
    already applies NFC. ``hard_vocab_limit`` is off so a small smoke corpus
    trains a smaller vocabulary instead of failing.
    """
    if model_type not in {"bpe", "unigram"}:
        raise ValueError("model_type must be bpe or unigram")
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=str(corpus_file),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=character_coverage,
        split_by_unicode_script=True,
        byte_fallback=byte_fallback,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        add_dummy_prefix=False,
        shuffle_input_sentence=False,
        num_threads=1,
        hard_vocab_limit=False,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=-1,
        train_extremely_large_corpus=False,
    )
    model_path = model_prefix.with_suffix(".model")
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    return model_path


def load_texts_from_jsonl(path: Path, text_field: str = "text") -> list[str]:
    import json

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


def build_bytelevel_bpe(corpus: Path, output_dir: Path, vocab_size: int) -> Path:
    """Train a local byte-level BPE and save it as a Hugging Face tokenizer.

    Used when a sample run must not download a Llama or Qwen tokenizer.
    Vocabulary size has to cover the 256 byte alphabet plus special tokens.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer
    from transformers import PreTrainedTokenizerFast

    if vocab_size < 260:
        raise ValueError("byte-level BPE vocab_size must be at least 260")
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<unk>", "<s>", "</s>"],
        show_progress=False,
    )
    tokenizer.train_from_iterator(load_texts(corpus), trainer=trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(output_dir)
    return output_dir


def load_texts(path: Path, text_field: str = "text") -> list[str]:
    """Load a plain-text file, a JSONL file, or a directory of those files."""
    if path.is_dir():
        children = sorted(path.glob("*.jsonl")) + sorted(path.glob("*.txt"))
        if not children:
            raise FileNotFoundError(f"no .jsonl or .txt files in {path}")
        texts: list[str] = []
        for child in children:
            texts.extend(load_texts(child, text_field))
        return texts
    if path.suffix == ".jsonl":
        return load_texts_from_jsonl(path, text_field)
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
