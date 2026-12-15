"""Decide which clause in document A corresponds to which clause in document B.

1. Identical clauses (after normalising case/punctuation) are paired first, in reading order.
2. The rest are paired by TF-IDF cosine similarity, best pairs first, each clause used at most once.
   Similarity ignores stopwords such as 'not'/'shall'/'may' on purpose: a clause with a flipped meaning must still be PAIRED with
   its old version so the change shows up as 'modified' (the diff step then spots the negation), not as one removed + one added.
"""
from __future__ import annotations

from collections import defaultdict, deque

from sklearn.feature_extraction.text import TfidfVectorizer

from app.comparison.diffing import normalize
from app.comparison.models import Clause
from app.rag.text_utils import terms

THRESHOLD = 0.5


def align(a: list[Clause], b: list[Clause], threshold: float = THRESHOLD) -> list[tuple[int, int, float]]:
    """-> list of (index in a, index in b, similarity), sorted by index in a. Unpaired clauses are simply absent."""
    pairs: list[tuple[int, int, float]] = []
    exact: dict[str, deque[int]] = defaultdict(deque)
    for j, c in enumerate(b):
        exact[normalize(c.text)].append(j)
    used_b: set[int] = set()
    rest_a: list[int] = []
    for i, c in enumerate(a):
        q = exact.get(normalize(c.text))
        if q:
            j = q.popleft()
            used_b.add(j)
            pairs.append((i, j, 1.0))
        else:
            rest_a.append(i)
    rest_b = [j for j in range(len(b)) if j not in used_b]
    if rest_a and rest_b:
        pairs += _fuzzy(a, b, rest_a, rest_b, threshold)
    return sorted(pairs)


def _alignment_terms(text: str) -> list[str]:
    """Ignore legal negation and modal words for alignment scoring only."""
    ignored = {"not", "shall", "may"}
    return [term for term in terms(text) if term not in ignored]


def _fuzzy(a, b, rest_a, rest_b, threshold):
    docs = [" ".join(_alignment_terms(a[i].text)) for i in rest_a] + [
        " ".join(_alignment_terms(b[j].text)) for j in rest_b
    ]
    try:
        x = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True).fit_transform(docs)
    except ValueError:                                     # no usable words at all
        return []
    sim = (x[:len(rest_a)] @ x[len(rest_a):].T).tocoo()
    cands = []
    for r, c, s in zip(sim.row, sim.col, sim.data):
        if s >= threshold:
            i, j = rest_a[r], rest_b[c]
            same_section = bool(a[i].section and a[i].section == b[j].section)
            cands.append((float(s) + (0.05 if same_section else 0.0), float(s), i, j))
    cands.sort(key=lambda t: (-t[0], t[2], t[3]))
    taken_a, taken_b, out = set(), set(), []
    for _, s, i, j in cands:
        if i not in taken_a and j not in taken_b:
            taken_a.add(i)
            taken_b.add(j)
            out.append((i, j, round(min(s, 0.999), 4)))   # 1.0 is reserved for identical wording
    return out
