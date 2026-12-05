"""In-memory vector store: exact cosine search with NumPy.

Good for tests, demos and small corpora. Data disappears when the program stops.
It is also the reference behaviour that the Qdrant store must match (see the contract tests).
"""
from __future__ import annotations

import numpy as np

from app.core.errors import VectorStoreError
from app.document_processing.models import Chunk
from app.embeddings.service import VectorPoint
from app.vectorstore.base import SearchFilter, SearchHit, VectorStore, payload_matches, require_workspace


class InMemoryVectorStore(VectorStore):
    def __init__(self) -> None:
        self._dim: int | None = None
        self._points: dict[str, tuple[np.ndarray, dict]] = {}

    def ensure_collection(self, dim: int) -> None:
        if self._dim is not None and self._dim != dim:
            raise VectorStoreError(f"Collection has dimension {self._dim} but the embedder produces {dim}. "
                                   "Re-index with a new collection.")
        self._dim = dim

    def upsert(self, points: list[VectorPoint]) -> None:
        for p in points:
            if self._dim is not None and len(p.vector) != self._dim:
                raise VectorStoreError(f"Vector has dimension {len(p.vector)}, expected {self._dim}")
            self._points[p.id] = (np.asarray(p.vector, dtype=np.float32), p.payload)

    def search(self, vector, workspace_id, top_k=5, flt=None, min_score=None):
        require_workspace(workspace_id)
        ids = [i for i, (_, pl) in self._points.items() if payload_matches(pl, workspace_id, flt)]
        if not ids:
            return []
        matrix = np.stack([self._points[i][0] for i in ids])
        q = np.asarray(vector, dtype=np.float32)
        denom = np.maximum(np.linalg.norm(matrix, axis=1) * max(float(np.linalg.norm(q)), 1e-12), 1e-12)
        scores = (matrix @ q) / denom
        # sort by score (desc), then by document and chunk index so ties are deterministic
        order = sorted(range(len(ids)), key=lambda k: (-scores[k], self._points[ids[k]][1].get("document_id", ""),
                                                      self._points[ids[k]][1].get("chunk_index", 0)))
        hits = [SearchHit(Chunk(**self._points[ids[k]][1]), float(scores[k])) for k in order]
        if min_score is not None:
            hits = [h for h in hits if h.score >= min_score]
        return hits[:top_k]

    def delete_document(self, workspace_id, document_id):
        require_workspace(workspace_id)
        for i in [i for i, (_, pl) in self._points.items()
                  if pl.get("workspace_id") == workspace_id and pl.get("document_id") == document_id]:
            del self._points[i]

    def get_document_chunks(self, workspace_id, document_id):
        require_workspace(workspace_id)
        chunks = [Chunk(**pl) for _, pl in self._points.values()
                  if pl.get("workspace_id") == workspace_id and pl.get("document_id") == document_id]
        return sorted(chunks, key=lambda c: c.chunk_index)

    def count(self, workspace_id, document_id=None):
        require_workspace(workspace_id)
        return sum(1 for _, pl in self._points.values() if pl.get("workspace_id") == workspace_id
                   and (document_id is None or pl.get("document_id") == document_id))

    def health(self):
        return True
