"""Text cleaning: normalise characters and remove repeated headers/footers."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from app.document_processing.models import ExtractedDocument

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)           # e.g. fancy ligature "ﬁ" -> "fi"
    text = _CONTROL_CHARS.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # join words hyphenated at line end
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_PAGE_NUMBER_LINE = re.compile(r"\bpage\s*\d+|^\W*\d+\s*(of|/)\s*\d+\W*$|^\W*\d+\W*$", re.IGNORECASE)


def _shape(line: str) -> str:
    """Comparison key for a line. Digits are masked ONLY on page-number lines
    ('Page 1 of 9' == 'Page 2 of 9'); other lines must match exactly, so body text that
    differs by a number (e.g. 'Invoice 1' vs 'Invoice 2') is never mistaken for a header."""
    s = line.strip().lower()
    return re.sub(r"\d+", "#", s) if _PAGE_NUMBER_LINE.search(s) else s


def strip_headers_footers(doc: ExtractedDocument, edge_lines: int = 2, min_ratio: float = 0.5) -> ExtractedDocument:
    """Remove lines at the top/bottom of at least half the pages (needs 3+ pages)."""
    total = len(doc.pages)
    if total < 3:
        return doc
    counts: Counter[str] = Counter()
    for page in doc.pages:
        lines = [l for l in page.text.split("\n") if l.strip()]
        for line in set(lines[:edge_lines] + lines[-edge_lines:]):
            counts[_shape(line)] += 1
    repeated = {shape for shape, n in counts.items() if shape and n / total >= min_ratio}
    if not repeated:
        return doc
    for page in doc.pages:
        lines = page.text.split("\n")
        nonblank = [i for i, l in enumerate(lines) if l.strip()]
        edges = set(nonblank[:edge_lines] + nonblank[-edge_lines:])
        page.text = "\n".join(l for i, l in enumerate(lines) if not (i in edges and _shape(l) in repeated))
    doc.metadata["repeated_lines_removed"] = len(repeated)
    return doc


def clean_document(doc: ExtractedDocument) -> ExtractedDocument:
    for page in doc.pages:
        page.text = clean_text(page.text)
    return strip_headers_footers(doc)
