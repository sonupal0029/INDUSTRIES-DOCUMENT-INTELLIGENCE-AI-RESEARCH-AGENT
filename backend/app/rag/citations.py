
"""Citations are built ONLY from retrieved chunks (never from model text), and the model's
answer is checked against those chunks sentence by sentence.

What the check can and cannot do: it verifies that cited labels exist and that each cited
sentence's words and numbers appear in the cited source. It does NOT understand meaning, so a
sentence that reuses the source's words but reverses its sense (e.g. drops a "not") can pass.
Phase 9's verification agent and Phase 14's faithfulness evaluation address that.
"""
from __future__ import annotations

import re

from pydantic import BaseModel

from app.rag.context import NOT_FOUND
from app.rag.retriever import Retrieved
from app.rag.text_utils import numbers_in, sentences, terms, tokens

_LABEL = re.compile(r"\[S(\d+)\]")
_GROUP = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S?\d+)*)\s*\]")


class Citation(BaseModel):
    label: str
    document_id: str
    document_name: str
    page: int
    section: str | None = None
    excerpt: str
    chunk_id: str
    score: float


class Verification(BaseModel):
    supported_ratio: float
    invalid_labels: list[str]
    uncited_sentences: list[str]
    unsupported_sentences: list[str]
    cleaned_answer: str


def build_citations(used: list[Retrieved], excerpt_chars: int = 320) -> list[Citation]:
    out = []
    for i, h in enumerate(used, start=1):
        text = re.sub(r"\s+", " ", h.chunk.text).strip()
        out.append(Citation(label=f"S{i}", document_id=h.chunk.document_id, document_name=h.chunk.document_name,
                            page=h.chunk.page_number, section=h.chunk.section,
                            excerpt=text[:excerpt_chars] + ("…" if len(text) > excerpt_chars else ""),
                            chunk_id=h.chunk.chunk_id, score=round(h.score, 4)))
    return out


def normalize_labels(answer: str) -> str:
    """[S1, S2] and [S1;S2] -> [S1][S2]"""
    def split(m: re.Match) -> str:
        nums = re.findall(r"\d+", m.group(1))
        return "".join(f"[S{n}]" for n in nums)

    return _GROUP.sub(split, answer)


def support(sentence: str, source_text: str) -> float:
    """0..1: share of the sentence's content words found in the source; 0 if any number is missing."""
    body = _LABEL.sub("", sentence)
    need = numbers_in(body)
    if need and not need <= set(tokens(source_text)):
        return 0.0
    words = set(terms(body))
    if not words:
        return 1.0
    return len(words & set(terms(source_text))) / len(words)


def verify_answer(answer: str, used: list[Retrieved], min_support: float = 0.6) -> Verification:
    """Keep only sentences that cite an existing source and are supported by it."""
    n = len(used)
    kept: list[str] = []
    invalid: set[str] = set()
    uncited: list[str] = []
    unsupported: list[str] = []
    factual = supported = 0

    for sent in sentences(normalize_labels(answer)):
        if sent.strip() == NOT_FOUND:
            kept.append(sent)
            continue

        labels = [int(x) for x in _LABEL.findall(sent)]
        good = [x for x in labels if 1 <= x <= n]
        invalid |= {f"S{x}" for x in labels if not 1 <= x <= n}
        body = _LABEL.sub("", sent).strip(" -*•#")

        # Discard citation-only fragments instead of treating them as headings.
        if not body.strip():
            continue

        if len(tokens(body)) < 4 and not good:  # only uncited short text can be treated as a heading
            kept.append(_LABEL.sub(lambda m: m.group(0) if int(m.group(1)) <= n else "", sent))
            continue

        factual += 1
        if not good:
            uncited.append(sent)
            continue

        if max(support(sent, used[g - 1].chunk.text) for g in good) >= min_support:
            supported += 1
            kept.append(_LABEL.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n else "", sent))
        else:
            unsupported.append(sent)

    # Zero factual claims must not receive a perfect verification score.
    has_not_found = any(s.strip() == NOT_FOUND for s in sentences(normalize_labels(answer)))
    ratio = supported / factual if factual else (1.0 if has_not_found else 0.0)

    return Verification(
        supported_ratio=round(ratio, 4),
        invalid_labels=sorted(invalid),
        uncited_sentences=uncited,
        unsupported_sentences=unsupported,
        cleaned_answer=" ".join(kept).strip() or NOT_FOUND,
    )
