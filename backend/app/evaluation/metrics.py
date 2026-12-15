"""Measuring retrieval quality. Pure functions, no framework needed.

The central question: "does this retrieved chunk contain (part of) the text a lawyer marked as the answer?"
Character offsets cannot be compared directly (our pipeline cleans and re-splits text), so we compare WORDS:
we turn both texts into overlapping 3-word groups ("shingles") and see how many are shared. Reading order and exact wording matter,
which a bag of words would ignore."""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
SHINGLE = 3


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _shingles(toks: list[str], n: int = SHINGLE) -> set[tuple[str, ...]]:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


@dataclass(frozen=True)
class Overlap:
    answer_coverage: float      # share of the gold answer that appears in the chunk
    chunk_coverage: float       # share of the chunk that lies inside the gold answer (matters when the answer is longer than a chunk)


def overlap(chunk_text: str, answer_text: str) -> Overlap:
    a, c = tokens(answer_text), tokens(chunk_text)
    if not a or not c:
        return Overlap(0.0, 0.0)
    if len(a) < SHINGLE:                                   # very short answers ("Delaware", "30 days"): look for the exact word sequence
        found = any(c[i:i + len(a)] == a for i in range(len(c) - len(a) + 1))
        return Overlap(1.0 if found else 0.0, 0.0)
    sa, sc = _shingles(a), _shingles(c)
    inter = len(sa & sc)
    return Overlap(inter / len(sa), inter / len(sc) if sc else 0.0)


def chunk_matches(chunk_text: str, answer_text: str, min_answer: float = 0.5, min_chunk: float = 0.5) -> bool:
    """A chunk 'hits' a gold answer if it holds at least half of the answer, or if at least half of the chunk is part of the answer."""
    o = overlap(chunk_text, answer_text)
    return o.answer_coverage >= min_answer or o.chunk_coverage >= min_chunk


def first_hit_rank(chunk_texts: list[str], golds: list[str]) -> int | None:
    """1-based rank of the first retrieved chunk that hits ANY gold answer, or None."""
    for rank, text in enumerate(chunk_texts, start=1):
        if any(chunk_matches(text, g) for g in golds):
            return rank
    return None


def covered_golds(chunk_texts: list[str], golds: list[str]) -> int:
    """How many of the gold answers are hit by at least one of these chunks."""
    return sum(1 for g in golds if any(chunk_matches(t, g) for t in chunk_texts))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Confidence interval of the mean by resampling. With few items the interval is WIDE: that is the honest message."""
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(mean([rng.choice(values) for _ in values]) for _ in range(n_boot))
    lo = means[int(((1 - level) / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - (1 - level) / 2) * n_boot))]
    return (lo, hi)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    f, c = math.floor(k), math.ceil(k)
    return s[int(k)] if f == c else s[f] + (s[c] - s[f]) * (k - f)
