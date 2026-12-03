"""In-memory document registry.

Phase 3 keeps records in memory so we can focus on extraction. In Phase 12 this class is
replaced by PostgreSQL tables with the SAME methods, so the rest of the code won't change.
"""
from __future__ import annotations

from app.document_processing.models import DocumentRecord, ExtractedDocument


class InMemoryDocumentRegistry:
    def __init__(self) -> None:
        self._records: dict[str, DocumentRecord] = {}
        self._extracted: dict[str, ExtractedDocument] = {}

    def add(self, record: DocumentRecord) -> None:
        self._records[record.document_id] = record

    def find_by_hash(self, workspace_id: str, sha256: str) -> DocumentRecord | None:
        """Duplicates are checked per workspace: two workspaces may hold the same file."""
        for r in self._records.values():
            if r.workspace_id == workspace_id and r.sha256 == sha256:
                return r
        return None

    def get(self, workspace_id: str, document_id: str) -> DocumentRecord | None:
        r = self._records.get(document_id)
        return r if r and r.workspace_id == workspace_id else None  # never leak across workspaces

    def list(self, workspace_id: str) -> list[DocumentRecord]:
        return [r for r in self._records.values() if r.workspace_id == workspace_id]

    def save_extraction(self, document_id: str, extracted: ExtractedDocument) -> None:
        self._extracted[document_id] = extracted

    def get_extraction(self, workspace_id: str, document_id: str) -> ExtractedDocument | None:
        return self._extracted.get(document_id) if self.get(workspace_id, document_id) else None
