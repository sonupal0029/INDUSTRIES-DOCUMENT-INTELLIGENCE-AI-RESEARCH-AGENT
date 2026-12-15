"""BM25 keyword index with a hard workspace boundary.

BM25 scores a chunk by how many query words it contains, weighting rare words more and
penalising very long chunks. It is what makes exact things (INV-1001, "45 days") easy to find.
The index lives in memory and is filled by IndexingService; Phase 12 can rebuild it from PostgreSQL.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from app.document_processing.models import Chunk
from app.rag.text_utils import terms


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self._chunks: dict[str, Chunk] = {}
        self._tf: dict[str, Counter] = {}
        self._len: dict[str, int] = {}
        self._df: dict[str, Counter] = defaultdict(Counter)      # workspace -> term -> number of chunks containing it
        self._n: Counter = Counter()                             # workspace -> number of chunks
        self._total: Counter = Counter()                         # workspace -> total terms

    def add(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            if c.chunk_id in self._chunks:
                self._remove_chunk(c.chunk_id)
            toks = terms(c.text) + terms(c.section or "") + terms(c.document_name)
            tf = Counter(toks)
            self._chunks[c.chunk_id], self._tf[c.chunk_id], self._len[c.chunk_id] = c, tf, len(toks)
            for t in tf:
                self._df[c.workspace_id][t] += 1
            self._n[c.workspace_id] += 1
            self._total[c.workspace_id] += len(toks)

    def _remove_chunk(self, chunk_id: str) -> None:
        c = self._chunks.pop(chunk_id)
        for t in self._tf.pop(chunk_id):
            self._df[c.workspace_id][t] -= 1
        self._n[c.workspace_id] -= 1
        self._total[c.workspace_id] -= self._len.pop(chunk_id)

    def remove_document(self, workspace_id: str, document_id: str) -> None:
        for cid in [i for i, c in self._chunks.items() if c.document_id == document_id and c.workspace_id == workspace_id]:
            self._remove_chunk(cid)

    def count(self, workspace_id: str) -> int:
        return self._n[workspace_id]

    def get(self, chunk_id: str) -> Chunk | None:
        """Return a chunk by ID for agent-side citation verification."""
        return self._chunks.get(chunk_id)

    def search(self, query_terms: list[str], workspace_id: str, top_k: int = 20, *, document_ids=None, doc_types=None,
               page_min=None, page_max=None) -> list[tuple[Chunk, float]]:
        if not workspace_id:
            raise ValueError("workspace_id is required")
        n = self._n[workspace_id]
        if not n or not query_terms:
            return []
        avg = self._total[workspace_id] / n
        scored: list[tuple[float, str]] = []
        for cid, c in self._chunks.items():
            if c.workspace_id != workspace_id:
                continue
            if document_ids is not None and c.document_id not in document_ids:
                continue
            if doc_types is not None and c.doc_type not in doc_types:
                continue
            if (page_min is not None and c.page_number < page_min) or (page_max is not None and c.page_number > page_max):
                continue
            tf, dl, score = self._tf[cid], self._len[cid], 0.0
            for t in set(query_terms):
                f = tf.get(t, 0)
                if f:
                    df = self._df[workspace_id][t]
                    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                    score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / max(avg, 1.0)))
            if score > 0:
                scored.append((score, cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(self._chunks[cid], s) for s, cid in scored[:top_k]]
