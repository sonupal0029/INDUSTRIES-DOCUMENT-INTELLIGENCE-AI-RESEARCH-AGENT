"""Request/response models of the HTTP API. FastAPI turns these into validation and the /docs page."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.document_processing.models import DocumentRecord, DocumentStatus


class DocumentOut(BaseModel):
    document_id: str
    filename: str
    file_type: str
    size_bytes: int
    status: DocumentStatus
    uploaded_at: datetime
    page_count: int | None = None
    doc_type: str | None = None
    chunk_count: int | None = None
    error: str | None = None

    @classmethod
    def from_record(cls, r: DocumentRecord) -> "DocumentOut":
        return cls(document_id=r.document_id, filename=r.filename, file_type=r.file_type, size_bytes=r.size_bytes,
                   status=r.status, uploaded_at=r.uploaded_at, page_count=r.page_count, doc_type=r.doc_type,
                   chunk_count=r.chunk_count, error=r.error)


class DocumentList(BaseModel):
    documents: list[DocumentOut]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    document_ids: list[str] | None = Field(default=None, max_length=50, description="Limit the answer to these documents")
    history: list[ChatMessage] = Field(default_factory=list, max_length=10)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=20)
    document_ids: list[str] | None = Field(default=None, max_length=50)
    page_min: int | None = Field(default=None, ge=1)
    page_max: int | None = Field(default=None, ge=1)


class SearchHitOut(BaseModel):
    rank: int
    score: float
    document_id: str
    document_name: str
    page: int
    section: str | None
    excerpt: str


class SearchResponse(BaseModel):
    query: str
    confidence: float
    sufficient: bool
    hits: list[SearchHitOut]


class StatusOut(BaseModel):
    workspace: str
    documents: int
    indexed_documents: int
    vectors: int
    embedder: str
    llm: str
    answer_mode: Literal["llm", "extractive"]


class ErrorOut(BaseModel):
    error: str
    detail: str
    request_id: str | None = None

class CompareRequest(BaseModel):
    document_a: str = Field(
        min_length=1,
        max_length=100,
        description="The earlier / reference document (before)",
    )
    document_b: str = Field(
        min_length=1,
        max_length=100,
        description="The later / changed document (after)",
    )
    include_unchanged: bool = False

class ReportRequest(BaseModel):
    kind: Literal["document", "comparison"] = "document"
    document_ids: list[str] = Field(
        min_length=1,
        max_length=5,
        description="document: 1-5 ids. comparison: exactly 2 (before, after)",
    )
    format: Literal["pdf", "html", "md", "json"] = "pdf"
    save: bool = False


class ReportSummaryOut(BaseModel):
    report_id: str
    kind: str
    title: str
    created_at: datetime
    sources: int


class HistoryEntryOut(BaseModel):
    entry_id: str
    workspace_id: str
    created_at: datetime | None = None
    question: str
    intent: str
    answer: str
    found: bool
    mode: str
    citations: list[dict] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
