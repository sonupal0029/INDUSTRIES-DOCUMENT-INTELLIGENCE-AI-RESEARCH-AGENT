"""Keyword extraction and document similarity, both based on TF-IDF."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_TOKEN = r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b"


def document_keywords(page_texts: list[str], top_k: int = 10) -> list[tuple[str, float]]:
    """Top terms of one document. Each page is treated as a mini-document, so words that
    are frequent on a page but not on every page rank highest."""
    texts = [t for t in page_texts if t.strip()]
    if not texts:
        return []
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", token_pattern=_TOKEN, sublinear_tf=True)
    try:
        matrix = vec.fit_transform(texts)
    except ValueError:  # only stop-words / no usable tokens
        return []
    scores = np.asarray(matrix.sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    order = np.argsort(-scores)
    picked: list[tuple[str, float]] = []
    used_words: set[str] = set()
    for i in order:
        term = terms[i]
        words = set(term.split())
        if words & used_words:      # each word may appear in only one keyword -> diverse list
            continue
        picked.append((term, round(float(scores[i]), 4)))
        used_words |= words
        if len(picked) >= top_k:
            break
    return picked


def similarity_matrix(texts: list[str]) -> np.ndarray:
    """Cosine similarity (0..1) between every pair of documents using TF-IDF vectors."""
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", token_pattern=_TOKEN, sublinear_tf=True)
    matrix = vec.fit_transform(texts)               # rows are already L2-normalised
    return (matrix @ matrix.T).toarray()


def most_similar_pairs(names: list[str], texts: list[str], top_k: int = 5) -> list[tuple[str, str, float]]:
    sim = similarity_matrix(texts)
    pairs = [(names[i], names[j], round(float(sim[i, j]), 4)) for i in range(len(names)) for j in range(i + 1, len(names))]
    return sorted(pairs, key=lambda p: -p[2])[:top_k]
