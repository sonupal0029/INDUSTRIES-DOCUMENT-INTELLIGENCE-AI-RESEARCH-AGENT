"""Helpers for formats that have no real pages (DOCX, TXT)."""
from __future__ import annotations

from app.document_processing.models import PageContent

LOGICAL_PAGE_CHARS = 3000


def paginate(blocks: list[str], max_chars: int = LOGICAL_PAGE_CHARS) -> list[PageContent]:
    """Group text blocks (paragraphs) into logical pages of roughly max_chars."""
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for block in blocks:
        if current and size + len(block) > max_chars:
            groups.append(current)
            current, size = [], 0
        current.append(block)
        size += len(block) + 1
    if current:
        groups.append(current)
    return [PageContent(page_number=i + 1, text="\n".join(g), logical=True) for i, g in enumerate(groups)]
