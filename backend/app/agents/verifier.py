"""Verification agent: checks an answer AFTER the RAG pipeline's own lexical check.

Closes two gaps that Phase 7/8 left open (and were measured):
 1. MEANING REVERSAL: "shall NOT pay within 45 days" reuses all of the source's words, so the lexical check passes it.
    Here each cited sentence is compared with its best-matching source sentence and removed if one is negated and the other is not.
 2. ABSENT NUMBERS IN THE QUESTION: asked "who is paid within 90 days?", the system found a clause about "90 days written notice".
    Here every number in the QUESTION must appear in the cited sources, otherwise a caveat is attached.

Still lexical: it catches negation and numbers, not every kind of wrong answer (see the test file for known misses).
"""
from __future__ import annotations

import re

from app.rag.context import NOT_FOUND
from app.rag.query import build_plan, coverage
from app.rag.text_utils import jaccard, numbers_in, sentences, terms

_NEG = re.compile(r"\b(not|no|never|without|cannot|neither|nor|none|unable)\b|n't", re.I)
_LABEL = re.compile(r"\[S\d+\]")
MIN_OVERLAP = 0.2


def is_negated(text: str) -> bool:
    return bool(_NEG.search(text))


def best_source_sentence(sentence: str, source_text: str) -> tuple[str | None, float]:
    mine, best, best_score = set(terms(sentence)), None, 0.0
    for cand in sentences(source_text):
        score = jaccard(mine, set(terms(cand)))
        if score > best_score:
            best, best_score = cand, score
    return best, best_score


def negation_conflict(sentence: str, source_text: str) -> bool:
    src, score = best_source_sentence(sentence, source_text)
    return bool(src) and score >= MIN_OVERLAP and is_negated(sentence) != is_negated(src)


def question_number_caveat(question: str, source_texts: list[str]) -> str | None:
    wanted = numbers_in(question)
    if not wanted:
        return None
    have = set().union(*[numbers_in(t) for t in source_texts]) if source_texts else set()
    missing = sorted(wanted - have)
    if not missing:
        return None
    return (f"Your question mentions {', '.join(missing)}, which does not appear in the cited passages. "
            f"The answer describes what the documents say, which may differ from what you asked about.")


def number_context_caveat(question: str, answer: str, min_cov: float = 0.5) -> str | None:
    """Flag question numbers that are missing from, or unrelated to, the answer."""
    nums = numbers_in(question)
    if not nums:
        return None

    groups = [
        g for g in build_plan(question, None, {}).groups
        if not any(any(c.isdigit() for c in stem) for stem in g)
    ]
    if not groups:
        return None

    off_topic = []

    for n in sorted(nums):
        carriers = [s for s in sentences(answer) if n in numbers_in(s)]

        # The question's number does not appear in the answer at all.
        if not carriers:
            off_topic.append(n)
            continue

        # The number appears, but in a sentence unrelated to the question.
        if all(coverage(groups, set(terms(s))) < min_cov for s in carriers):
            off_topic.append(n)

    if not off_topic:
        return None

    return (
        f"The passage that mentions {', '.join(off_topic)} does not seem to address "
        f"the rest of your question, so treat the answer with care."
    )


def verify_draft(question: str, answer: str, cited: list[tuple[str, str]]) -> dict:
    """`cited` = [(label, full source text)]. Returns {answer, removed, caveat}. Sentences that conflict are dropped."""
    texts = dict(cited)
    kept, removed = [], []
    for sent in sentences(answer):
        labels = re.findall(r"\[(S\d+)\]", sent)
        body = _LABEL.sub("", sent)
        if labels and any(negation_conflict(body, texts[l]) for l in labels if l in texts):
            removed.append(sent)
        else:
            kept.append(sent)
    new_answer = " ".join(kept).strip() or NOT_FOUND
    caveat = None
    if new_answer != NOT_FOUND:
        caveat = question_number_caveat(question, [t for _, t in cited]) or number_context_caveat(question, new_answer)
    return {"answer": new_answer, "removed": removed, "caveat": caveat}
