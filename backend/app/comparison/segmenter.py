"""Split a document into clauses: the unit we align and compare.

A clause is one sentence/line of body text. Headings are not clauses; they become the `section` label of the clauses under them.
Why sentences and not whole sections? A one-sentence change inside a long section would otherwise show as 'the section changed'.
"""
from __future__ import annotations

import re

from app.comparison.models import Clause
from app.document_processing.chunking import is_heading
from app.document_processing.models import ExtractedDocument
from app.rag.text_utils import sentences

MAX_CLAUSES = 5000
_VERSION_TITLE = re.compile(r"\bversion\s+[A-Z0-9]+\b", re.IGNORECASE)


def keep(text: str) -> bool:
    words = text.split()
    return len(words) >= 4 or (len(words) >= 2 and any(c.isdigit() for c in text))


def _is_version_title(line: str) -> bool:
    """Recognize a short version-labelled document title, not a contract clause."""
    text = line.strip().lstrip("# ").strip()
    return bool(_VERSION_TITLE.search(text)) and len(text.split()) <= 20


def segment(doc: ExtractedDocument, max_clauses: int = MAX_CLAUSES) -> tuple[list[Clause], bool]:
    """-> (clauses, truncated). The section label carries over page breaks until the next heading."""
    out: list[Clause] = []
    section: str | None = None

    for page in doc.pages:
        for line in page.text.split("\n"):
            if not line.strip():
                continue

            if _is_version_title(line):
                continue

            if is_heading(line):
                section = line.strip().lstrip("# ").strip()
                continue

            for sent in sentences(line):
                sent = re.sub(r"\s+", " ", sent).strip()
                if keep(sent):
                    out.append(Clause(index=len(out), page=page.page_number, section=section, text=sent))
                    if len(out) >= max_clauses:
                        return out, True

    return out, False
