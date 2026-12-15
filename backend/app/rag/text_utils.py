
"""Tokenizing, light stemming, sentences and similarity helpers shared by the RAG modules."""
from __future__ import annotations

import re

# Legal negation and modal words are deliberately NOT stopwords.
# Removing these can change the meaning of a contractual obligation.
STOPWORDS = frozenset("""a an and are as at be been by can could do does did for from had has have how i if in is it its of on
or that the their them then there these they this those to was were what when where which who whom why will with would you your
we our us per any all each many much long get also about into than document documents under""".split())

_WORD = re.compile(
    r"[A-Za-z0-9]+(?:['’][sS])?(?:[-/][A-Za-z0-9]+)*(?:[.,][0-9]+)*"
)

_SPELLING_NORMALIZATION = {
    "licence": "license",
    "licences": "licenses",
}


def tokens(text: str) -> list[str]:
    """Return lowercase tokens while preserving compounds and identifiers."""
    result = []

    for token in _WORD.findall(text):
        token = token.lower()

        if token.endswith("'s") or token.endswith("’s"):
            token = token[:-2]

        result.append(token)

    return result


def stem(tok: str) -> str:
    """Apply conservative spelling normalization and light plural stemming."""
    tok = tok.lower()
    tok = _SPELLING_NORMALIZATION.get(tok, tok)

    if not tok.isalpha() or len(tok) <= 3:
        return tok

    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"

    if tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]

    return tok


def terms(text: str) -> list[str]:
    """Return searchable stems while preserving legal negation and modal words."""
    out: list[str] = []

    for token in tokens(text):
        # Check stopwords before stemming so 'this' and 'does' are removed.
        if token in STOPWORDS:
            continue

        normalized = stem(token)

        if normalized in STOPWORDS:
            continue

        out.append(normalized)

        if "-" in token or "/" in token:
            parts = re.split(r"[-/]", token)
            out += [
                stem(part)
                for part in parts
                if part
                and part not in STOPWORDS
                and stem(part) not in STOPWORDS
                and not part.isdigit()
            ]

    return out


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[ #])|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def shingles(text: str, k: int = 4) -> set[tuple[str, ...]]:
    token_list = tokens(text)
    return {
        tuple(token_list[i:i + k])
        for i in range(max(1, len(token_list) - k + 1))
    }


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def numbers_in(text: str) -> set[str]:
    """Return tokens containing digits; numbers and identifiers must match exactly."""
    return {
        token for token in tokens(text)
        if any(char.isdigit() for char in token)
    }
