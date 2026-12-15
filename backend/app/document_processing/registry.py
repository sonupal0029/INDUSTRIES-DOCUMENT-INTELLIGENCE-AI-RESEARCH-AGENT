"""In-memory document registry with copy-safe storage."""
from __future__ import annotations

from app.document_processing.models import DocumentRecord, ExtractedDocument


class InMemoryDocumentRegistry:
    """In-memory implementation of the document registry port.

    Records and extracted documents are copied on both storage and retrieval.
    Call update(record) to persist changes made to a retrieved record.
    """

    def __init__(self) -> None:
        self._records: dict[str, DocumentRecord] = {}
        self._extracted: dict[str, ExtractedDocument] = {}

    def add(self, record: DocumentRecord) -> None:
        """Store an independent copy of a new document record."""
        if record.document_id in self._records:
            raise ValueError(f"Document already exists: {record.document_id}")
        self._records[record.document_id] = record.model_copy(deep=True)

    def update(self, record: DocumentRecord) -> None:
        """Update an existing record without allowing workspace reassignment."""
        existing = self._records.get(record.document_id)
        if existing is None:
            raise ValueError(f"Document not found: {record.document_id}")

        if existing.workspace_id != record.workspace_id:
            raise ValueError("A document cannot be moved to another workspace.")

        for other in self._records.values():
            if (
                other.document_id != record.document_id
                and other.workspace_id == record.workspace_id
                and other.sha256 == record.sha256
            ):
                raise ValueError(
                    f"Duplicate document content already exists: {other.document_id}"
                )

        self._records[record.document_id] = record.model_copy(deep=True)

    def find_by_hash(self, workspace_id: str, sha256: str) -> DocumentRecord | None:
        """Find a duplicate within the specified workspace."""
        for record in self._records.values():
            if record.workspace_id == workspace_id and record.sha256 == sha256:
                return record.model_copy(deep=True)
        return None

    def get(self, workspace_id: str, document_id: str) -> DocumentRecord | None:
        record = self._records.get(document_id)
        if record is None or record.workspace_id != workspace_id:
            return None
        return record.model_copy(deep=True)

    def list(self, workspace_id: str) -> list[DocumentRecord]:
        return [
            record.model_copy(deep=True)
            for record in self._records.values()
            if record.workspace_id == workspace_id
        ]

    def list_all(self) -> list[DocumentRecord]:
        """Return independent copies of all records across workspaces."""
        return [record.model_copy(deep=True) for record in self._records.values()]

    def save_extraction(self, document_id: str, extracted: ExtractedDocument) -> None:
        self._extracted[document_id] = extracted.model_copy(deep=True)

    def get_extraction(self, workspace_id: str, document_id: str) -> ExtractedDocument | None:
        if self.get(workspace_id, document_id) is None:
            return None

        extracted = self._extracted.get(document_id)
        return extracted.model_copy(deep=True) if extracted is not None else None

    def delete(self, workspace_id: str, document_id: str) -> bool:
        """Delete a document and its extraction only when it belongs to this workspace."""
        record = self.get(workspace_id, document_id)
        if record is None:
            return False

        del self._records[document_id]
        self._extracted.pop(document_id, None)
        return True
