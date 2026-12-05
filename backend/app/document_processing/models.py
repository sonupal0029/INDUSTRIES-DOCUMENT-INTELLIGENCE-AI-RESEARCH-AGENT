
"""Data structures shared by the ingestion and chunking code."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


class PageContent(BaseModel):
    """Text of one page. page_number starts at 1.

    logical=True means the page boundary is invented by us (DOCX, TXT, CSV, XLSX have
    no fixed pages), so a citation "page 3" refers to our grouping, not a printed page.
    """

    page_number: int
    text: str
    tables: list[list[list[str]]] = Field(default_factory=list)
    ocr_used: bool = False
    logical: bool = False


class ExtractedDocument(BaseModel):
    pages: list[PageContent]
    metadata: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


class Chunk(BaseModel):
    """A passage from one page, with exact source offsets."""

    chunk_id: str
    document_id: str
    workspace_id: str
    document_name: str
    chunk_index: int
    page_number: int
    char_start: int
    char_end: int
    text: str
    section: str | None = None
    doc_type: str | None = None
    token_count: int = 0
    strategy: str = ""
    config_fingerprint: str = ""

    @property
    def embedding_text(self) -> str:
        """Passage plus document and section context for embedding."""
        header = self.document_name + (f" > {self.section}" if self.section else "")
        return f"{header}\n{self.text}"


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    EXTRACTED = "extracted"
    INDEXED = "indexed"
    FAILED = "failed"


class DocumentRecord(BaseModel):
    document_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    workspace_id: str
    filename: str
    file_type: str
    size_bytes: int
    sha256: str
    status: DocumentStatus = DocumentStatus.UPLOADED
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    page_count: int | None = None
    metadata: dict = Field(default_factory=dict)
    error: str | None = None
    index_fingerprint: str | None = None
    chunk_count: int | None = None
    doc_type: str | None = None
