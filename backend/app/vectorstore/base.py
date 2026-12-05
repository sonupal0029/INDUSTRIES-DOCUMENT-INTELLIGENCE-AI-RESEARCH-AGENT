"""Vector store interface shared by every backend (in-memory, Qdrant, later pgvector).

Rules every implementation MUST follow:
  1. workspace_id is required for search/delete/get/count and is applied as a hard filter,
     so one workspace can never read another workspace's vectors.
  2. upsert is idempotent: the same point id overwrites, it never duplicates.
  3. Scores are cosine similarity: higher is more similar.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass

from app.document_processing.models import Chunk
from app.embeddings.service import VectorPoint


@dataclass(frozen=True)
class SearchFilter:
    """Optional narrowing of a search (always combined with the workspace filter)."""

    document_ids: tuple[str, ...] | None = None
    doc_types: tuple[str, ...] | None = None
    page_min: int | None = None
    page_max: int | None = None


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


def require_workspace(workspace_id: str | None) -> str:
    if not workspace_id or not str(workspace_id).strip():
        raise ValueError("workspace_id is required")
    return workspace_id


def payload_matches(payload: dict, workspace_id: str, flt: SearchFilter | None) -> bool:
    """Reference filter logic (used by the in-memory store; Qdrant implements the same rules natively)."""
    if payload.get("workspace_id") != workspace_id:
        return False
    if flt is None:
        return True
    if flt.document_ids is not None and payload.get("document_id") not in flt.document_ids:
        return False
    if flt.doc_types is not None and payload.get("doc_type") not in flt.doc_types:
        return False
    page = payload.get("page_number")
    if flt.page_min is not None and (page is None or page < flt.page_min):
        return False
    if flt.page_max is not None and (page is None or page > flt.page_max):
        return False
    return True


class VectorStore(abc.ABC):
    @abc.abstractmethod
    def ensure_collection(self, dim: int) -> None:
        """Create the collection if missing. Raise VectorStoreError if it exists with another dimension."""

    @abc.abstractmethod
    def upsert(self, points: list[VectorPoint]) -> None: ...

    @abc.abstractmethod
    def search(self, vector: list[float], workspace_id: str, top_k: int = 5, flt: SearchFilter | None = None,
               min_score: float | None = None) -> list[SearchHit]:
        """Best matches first."""

    @abc.abstractmethod
    def delete_document(self, workspace_id: str, document_id: str) -> None: ...

    @abc.abstractmethod
    def get_document_chunks(self, workspace_id: str, document_id: str) -> list[Chunk]:
        """All stored chunks of one document ordered by chunk_index."""

    @abc.abstractmethod
    def count(self, workspace_id: str, document_id: str | None = None) -> int: ...

    @abc.abstractmethod
    def health(self) -> bool: ...
