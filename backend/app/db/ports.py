"""The storage INTERFACES the application depends on (a "port" in hexagonal architecture).

The rest of the code only knows these shapes. Two implementations exist:
  * memory.py   - dictionaries; nothing survives a restart (default, used by most tests)
  * sql.py      - SQLAlchemy; PostgreSQL in production, SQLite for quick local use

IMPORTANT difference that bit us while refactoring: the in-memory registry hands back THE SAME Python object every time, so
`record.status = "indexed"` silently changes what is stored. A database hands back a fresh COPY on every read, so a change
only exists after `registry.update(record)`. All code that changes a record now calls update().
"""
from __future__ import annotations

from datetime import datetime
from typing import Protocol

from pydantic import BaseModel, Field

from app.document_processing.models import DocumentRecord, ExtractedDocument
from app.reports.models import Report


class DocumentRegistry(Protocol):
    def add(self, record: DocumentRecord) -> None: ...
    def update(self, record: DocumentRecord) -> None: ...
    def find_by_hash(self, workspace_id: str, sha256: str) -> DocumentRecord | None: ...
    def get(self, workspace_id: str, document_id: str) -> DocumentRecord | None: ...
    def list(self, workspace_id: str) -> list[DocumentRecord]: ...
    def list_all(self) -> list[DocumentRecord]: ...                       # all workspaces: only for start-up index rebuilding
    def save_extraction(self, document_id: str, extracted: ExtractedDocument) -> None: ...
    def get_extraction(self, workspace_id: str, document_id: str) -> ExtractedDocument | None: ...
    def delete(self, workspace_id: str, document_id: str) -> bool: ...


class ReportSummary(BaseModel):
    report_id: str
    kind: str
    title: str
    created_at: datetime
    sources: int


class ReportStore(Protocol):
    def save(self, workspace_id: str, report: Report) -> str: ...
    def get(self, workspace_id: str, report_id: str) -> Report | None: ...
    def list(self, workspace_id: str, limit: int = 50) -> list[ReportSummary]: ...
    def delete(self, workspace_id: str, report_id: str) -> bool: ...


class HistoryEntry(BaseModel):
    entry_id: str = ""
    workspace_id: str = ""
    created_at: datetime | None = None
    question: str
    intent: str = "qa"
    answer: str
    found: bool
    mode: str
    citations: list[dict] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class HistoryStore(Protocol):
    def add(self, workspace_id: str, entry: HistoryEntry) -> str: ...
    def list(self, workspace_id: str, limit: int = 50, offset: int = 0) -> list[HistoryEntry]: ...
    def clear(self, workspace_id: str) -> int: ...
