"""Bengali-script language heuristic and document quality filters.

Language ID is a script ratio, not a neural language detector. A document
passes when enough of its letters are in the Bengali block (U+0980–U+09FF).
Digits and danda are not counted as letters. Quality checks then drop short,
repetitive, URL-heavy, or digit-heavy documents.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


@dataclass(frozen=True)
class LangConfig:
    min_bengali_ratio: float = 0.8
    min_letters: int = 20


@dataclass(frozen=True)
class QualityConfig:
    min_chars: int = 80
    max_chars: int = 200_000
    min_words: int = 8
    max_url_count: int = 2
    max_digit_ratio: float = 0.3
    max_punct_ratio: float = 0.35
    max_repetition: float = 0.3
    repetition_ngram: int = 10
    min_unique_word_ratio: float = 0.25
    max_word_chars: int = 60


def script_counts(text: str) -> tuple[int, int, int]:
    """Count Bengali letters, Latin letters, and other letters."""
    bengali = latin = other = 0
    for char in text:
        if not char.isalpha():
            continue
        code = ord(char)
        if 0x0980 <= code <= 0x09FF:
            bengali += 1
        elif code < 128:
            latin += 1
        else:
            other += 1
    return bengali, latin, other


def bengali_letter_ratio(text: str) -> float:
    bengali, latin, other = script_counts(text)
    total = bengali + latin + other
    if total == 0:
        return 0.0
    return bengali / total


def passes_langid(text: str, config: LangConfig | None = None) -> bool:
    cfg = config or LangConfig()
    bengali, latin, other = script_counts(text)
    total = bengali + latin + other
    if total < cfg.min_letters:
        return False
    return (bengali / total) >= cfg.min_bengali_ratio


def repetition_ratio(text: str, ngram: int = 10) -> float:
    """Fraction of character n-grams that are repeats.

    ``1 - unique_ngrams / total_ngrams``. A copied line or a short phrase
    tiled across the document scores near 1. Ordinary prose scores near 0.
    """
    if ngram <= 0 or len(text) <= ngram:
        return 0.0
    total = len(text) - ngram + 1
    unique = len({text[i : i + ngram] for i in range(total)})
    return 1.0 - unique / total


def quality_reason(text: str, config: QualityConfig | None = None) -> str | None:
    """Return a short rejection reason, or None if the document is kept."""
    cfg = config or QualityConfig()
    length = len(text)
    if length < cfg.min_chars:
        return "too_short"
    if length > cfg.max_chars:
        return "too_long"
    words = text.split()
    if len(words) < cfg.min_words:
        return "too_few_words"
    if any(len(word) > cfg.max_word_chars for word in words):
        return "token_too_long"
    if len(_URL.findall(text)) > cfg.max_url_count:
        return "urls"
    digit_ratio = sum(char.isdigit() for char in text) / length
    if digit_ratio > cfg.max_digit_ratio:
        return "digits"
    # Category P is punctuation. Bengali vowel signs are marks, not punctuation.
    punct = sum(unicodedata.category(char).startswith("P") for char in text)
    punct_ratio = punct / length
    if punct_ratio > cfg.max_punct_ratio:
        return "punctuation"
    if repetition_ratio(text, cfg.repetition_ngram) > cfg.max_repetition:
        return "repetition"
    unique_ratio = len(set(words)) / len(words)
    if unique_ratio < cfg.min_unique_word_ratio:
        return "low_unique_words"
    return None
