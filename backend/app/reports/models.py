"""A report is DATA first (sections, blocks, numbered sources), and only then rendered to HTML / Markdown / PDF.
Keeping the content separate from the format means all formats say exactly the same thing, and the content can be tested without parsing files."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class SourceRef(BaseModel):
    n: int                                  # the number shown as [n] in the text
    document: str
    page: int | None = None
    excerpt: str                            # the exact words from the document


class Block(BaseModel):
    kind: Literal["paragraph", "bullets", "table", "note"]
    text: str = ""                          # paragraph / note
    items: list[str] = Field(default_factory=list)          # bullets
    headers: list[str] = Field(default_factory=list)        # table
    rows: list[list[str]] = Field(default_factory=list)
    refs: list[int] = Field(default_factory=list)           # sources for a paragraph / bullet list
    row_refs: list[list[int]] = Field(default_factory=list)  # sources per table row (same length as rows)


class Section(BaseModel):
    heading: str
    blocks: list[Block] = Field(default_factory=list)


class Report(BaseModel):
    kind: Literal["document", "comparison"]
    title: str
    generated_at: datetime
    sections: list[Section]
    sources: list[SourceRef]
    warnings: list[str] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)


class SourceCollector:
    """Hands out source numbers; the same document/page/excerpt always gets the same number."""

    def __init__(self) -> None:
        self.sources: list[SourceRef] = []
        self._index: dict[tuple, int] = {}

    def add(self, document: str, page: int | None, excerpt: str | None) -> int | None:
        text = " ".join((excerpt or "").split())
        if not text:
            return None
        key = (document, page, text[:120])
        if key not in self._index:
            self.sources.append(SourceRef(n=len(self.sources) + 1, document=document, page=page, excerpt=text[:400]))
            self._index[key] = len(self.sources)
        return self._index[key]


def refs(*numbers: int | None) -> list[int]:
    return sorted({n for n in numbers if n})
