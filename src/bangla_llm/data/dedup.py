"""Exact hashing and MinHash near-duplicate removal.

Exact duplicates share a SHA-256 of the whitespace-collapsed text.
Near-duplicates use character n-gram MinHash. Below ``pairwise_limit``
documents, every pair is scored. Above that, LSH proposes candidate pairs
and the same MinHash Jaccard estimate confirms them. Permutation parameters
come from a fixed seed, so signatures do not depend on PYTHONHASHSEED.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import xxhash

# Mersenne prime used as the MinHash field. Fits inside a signed 64-bit int
# so the modulo step stays in Python's arbitrary precision without overflow
# surprises when multiplied.
_PRIME = (1 << 61) - 1


@dataclass(frozen=True)
class DedupConfig:
    ngram: int = 5
    num_perm: int = 64
    threshold: float = 0.8
    seed: int = 17
    pairwise_limit: int = 5000
    lsh_rows: int = 4

    def __post_init__(self) -> None:
        if self.num_perm % self.lsh_rows != 0:
            raise ValueError("num_perm must be divisible by lsh_rows")
        if self.ngram < 1:
            raise ValueError("ngram must be >= 1")
        if not 0 < self.threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")


def exact_key(text: str) -> str:
    """SHA-256 of whitespace-collapsed text."""
    collapsed = " ".join(text.split())
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def _perm_params(num_perm: int, seed: int) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    slopes = [rng.randrange(1, _PRIME) for _ in range(num_perm)]
    intercepts = [rng.randrange(0, _PRIME) for _ in range(num_perm)]
    return slopes, intercepts


def iter_shingles(text: str, ngram: int):
    """Yield character n-grams over whitespace-stripped text."""
    compact = "".join(text.split())
    if not compact:
        return
    if len(compact) <= ngram:
        yield compact
        return
    last = len(compact) - ngram + 1
    for index in range(last):
        yield compact[index : index + ngram]


def minhash_signature(text: str, config: DedupConfig) -> tuple[int, ...]:
    """Return the MinHash signature of ``text``."""
    slopes, intercepts = _perm_params(config.num_perm, config.seed)
    signature = [_PRIME] * config.num_perm
    for shingle in iter_shingles(text, config.ngram):
        digest = xxhash.xxh64(shingle.encode("utf-8"), seed=0).intdigest() % _PRIME
        for index in range(config.num_perm):
            value = (slopes[index] * digest + intercepts[index]) % _PRIME
            if value < signature[index]:
                signature[index] = value
    return tuple(signature)


def jaccard_estimate(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    """Fraction of equal MinHash slots. An unbiased estimate of Jaccard."""
    if len(left) != len(right) or not left:
        raise ValueError("signatures must be non-empty and the same length")
    matches = sum(a == b for a, b in zip(left, right, strict=True))
    return matches / len(left)


def exact_jaccard(left: str, right: str, ngram: int) -> float:
    """True shingle Jaccard, for tests and small-document checks."""
    a = set(iter_shingles(left, ngram))
    b = set(iter_shingles(right, ngram))
    if not a and not b:
        return 1.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            # Keep the smaller index as the representative so "first" is stable.
            if left_root < right_root:
                self.parent[right_root] = left_root
            else:
                self.parent[left_root] = right_root


def _pairs_to_drop(size: int, pairs: list[tuple[int, int]]) -> list[int]:
    if not pairs:
        return []
    clusters = _UnionFind(size)
    for left, right in pairs:
        clusters.union(left, right)
    grouped: dict[int, list[int]] = {}
    for index in range(size):
        grouped.setdefault(clusters.find(index), []).append(index)
    dropped: list[int] = []
    for members in grouped.values():
        members.sort()
        dropped.extend(members[1:])
    dropped.sort()
    return dropped


def _candidate_pairs_pairwise(signatures: list[tuple[int, ...]], threshold: float) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    total = len(signatures)
    for left in range(total):
        for right in range(left + 1, total):
            if jaccard_estimate(signatures[left], signatures[right]) >= threshold:
                pairs.append((left, right))
    return pairs


def _candidate_pairs_lsh(
    signatures: list[tuple[int, ...]],
    rows: int,
    threshold: float,
) -> list[tuple[int, int]]:
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for doc_index, signature in enumerate(signatures):
        for band_index in range(0, len(signature), rows):
            key = (band_index, signature[band_index : band_index + rows])
            buckets.setdefault(key, []).append(doc_index)
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int]] = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        for i, left in enumerate(members):
            for right in members[i + 1 :]:
                ordered = (left, right) if left < right else (right, left)
                if ordered in seen:
                    continue
                seen.add(ordered)
                if jaccard_estimate(signatures[left], signatures[right]) >= threshold:
                    pairs.append(ordered)
    return pairs


def near_duplicate_indices(texts: list[str], config: DedupConfig | None = None) -> list[int]:
    """Indices to drop. The earliest document in each near-duplicate cluster is kept."""
    cfg = config or DedupConfig()
    if len(texts) < 2:
        return []
    signatures = [minhash_signature(text, cfg) for text in texts]
    if len(texts) <= cfg.pairwise_limit:
        pairs = _candidate_pairs_pairwise(signatures, cfg.threshold)
    else:
        pairs = _candidate_pairs_lsh(signatures, cfg.lsh_rows, cfg.threshold)
    return _pairs_to_drop(len(texts), pairs)
