"""Unicode NFC and Bengali-script normalization.

Joiner policy: U+200D (ZWJ) and U+200C (ZWNJ) are kept only when both
neighbors are Bengali letters or marks (including hasanta). That preserves
conjuncts and explicit breaks such as consonant + hasanta + ZWNJ + consonant.
Stray joiners, zero-width space, BOM, word joiner, and soft hyphen are removed.

Digit policy is configurable: ``preserve``, ``ascii``, or ``bengali``.
ASCII digits, Arabic-Indic digits (U+0660), and extended Arabic-Indic digits
(U+06F0) are mapped together. Punctuation folding covers curly quotes, dashes,
ellipsis, and non-breaking spaces. NFC is applied, not NFKC, so Bengali
letters are not compatibility-decomposed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

BENGALI_DIGITS = "০১২৩৪৫৬৭৮৯"
ASCII_DIGITS = "0123456789"
ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
EXTENDED_ARABIC_INDIC_DIGITS = "۰۱۲۳۴۵۶۷۸۹"

ZWJ = "\u200d"
ZWNJ = "\u200c"
DANDA = "\u0964"
DOUBLE_DANDA = "\u0965"

_INVISIBLE = frozenset(
    {
        "\u200b",  # zero-width space
        "\ufeff",  # BOM
        "\u2060",  # word joiner
        "\u00ad",  # soft hyphen
        "\u2061",
        "\u2062",
        "\u2063",
        "\u2064",
    }
)

_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u00ab": '"',
        "\u00bb": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u202f": " ",
        "\u3000": " ",
    }
)

_TO_ASCII_DIGITS = str.maketrans(
    BENGALI_DIGITS + ARABIC_INDIC_DIGITS + EXTENDED_ARABIC_INDIC_DIGITS,
    ASCII_DIGITS * 3,
)
_TO_BENGALI_DIGITS = str.maketrans(
    ASCII_DIGITS + ARABIC_INDIC_DIGITS + EXTENDED_ARABIC_INDIC_DIGITS,
    BENGALI_DIGITS * 3,
)

_PIPE_BETWEEN = re.compile(r"\s\|\s")
_PIPE_EOL = re.compile(r"\|(?=\n|$)")
_DANDA_SPACE = re.compile(r"[ \t]*।[ \t]*")
_DOUBLE_DANDA_SPACE = re.compile(r"[ \t]*॥[ \t]*")
_SPACES = re.compile(r"[ \t]+")
_NEWLINES = re.compile(r"\n{3,}")
_SPACE_AROUND_NL = re.compile(r" *\n *")


@dataclass(frozen=True)
class NormalizeConfig:
    """Normalization switches. Defaults match the documented policy."""

    digits: str = "preserve"
    pipe_to_danda: bool = True

    def __post_init__(self) -> None:
        if self.digits not in {"preserve", "ascii", "bengali"}:
            raise ValueError("digits must be preserve, ascii, or bengali")


def is_bengali_anchor(char: str) -> bool:
    """True for Bengali letters and marks that may border a joiner."""
    if not char:
        return False
    code = ord(char)
    if not (0x0980 <= code <= 0x09FF):
        return False
    if char in BENGALI_DIGITS or char in (DANDA, DOUBLE_DANDA):
        return False
    return True


def _strip_unanchored_joiners(text: str) -> str:
    chars = list(text)
    kept: list[str] = []
    last = len(chars) - 1
    for index, char in enumerate(chars):
        if char in _INVISIBLE:
            continue
        if char in (ZWJ, ZWNJ):
            prev = kept[-1] if kept else ""
            nxt = chars[index + 1] if index < last else ""
            if is_bengali_anchor(prev) and is_bengali_anchor(nxt):
                kept.append(char)
            continue
        kept.append(char)
    return "".join(kept)


def convert_digits(text: str, mode: str) -> str:
    """Map digit characters to one system, or leave them unchanged."""
    if mode == "preserve":
        return text
    if mode == "ascii":
        return text.translate(_TO_ASCII_DIGITS)
    if mode == "bengali":
        return text.translate(_TO_BENGALI_DIGITS)
    raise ValueError(f"unknown digit mode: {mode}")


def normalize_text(text: str, config: NormalizeConfig | None = None) -> str:
    """Return the canonical form of ``text``."""
    cfg = config or NormalizeConfig()
    text = unicodedata.normalize("NFC", text)
    text = _strip_unanchored_joiners(text)
    text = convert_digits(text, cfg.digits)
    text = text.translate(_PUNCT_MAP)
    if cfg.pipe_to_danda:
        text = _PIPE_BETWEEN.sub("। ", text)
        text = _PIPE_EOL.sub("।", text)
    text = _DANDA_SPACE.sub("। ", text)
    text = _DOUBLE_DANDA_SPACE.sub(" ॥ ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES.sub(" ", text)
    text = _SPACE_AROUND_NL.sub("\n", text)
    text = _NEWLINES.sub("\n\n", text)
    text = unicodedata.normalize("NFC", text)
    return text.strip()
