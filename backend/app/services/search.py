"""Semantic search over indexed chunks, returning results ready to cite."""
from __future__ import annotations

import re

from pydantic import BaseModel

from app.embeddings.providers import Embedder
from app.vectorstore.base import SearchFilter, VectorStore


class SearchResult(BaseModel):
    rank: int
    score: float
    document_id: str
    document_name: str
    page: int
    section: str | None
    doc_type: str | None
    excerpt: str
    chunk_id: str


class SemanticSearchService:
    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store, self.embedder = store, embedder

    def search(
        self,
        query: str,
        workspace_id: str,
        *,
        top_k: int = 5,
        document_ids: list[str] | None = None,
        doc_types: list[str] | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
        min_score: float | None = None,
        excerpt_chars: int = 300,
    ) -> list[SearchResult]:
        if not query.strip():
            return []

        flt = SearchFilter(
            tuple(document_ids) if document_ids is not None else None,
            tuple(doc_types) if doc_types is not None else None,
            page_min,
            page_max,
        )

        hits = self.store.search(
            self.embedder.embed_query(query),
            workspace_id,
            top_k,
            flt,
            min_score,
        )

        results = []
        for rank, hit in enumerate(hits, start=1):
            text = re.sub(r"\s+", " ", hit.chunk.text).strip()
            excerpt = text[:excerpt_chars]
            if len(text) > excerpt_chars:
                excerpt += "..."

            results.append(
                SearchResult(
                    rank=rank,
                    score=round(hit.score, 4),
                    document_id=hit.chunk.document_id,
                    document_name=hit.chunk.document_name,
                    page=hit.chunk.page_number,
                    section=hit.chunk.section,
                    doc_type=hit.chunk.doc_type,
                    excerpt=excerpt,
                    chunk_id=hit.chunk.chunk_id,
                )
            )

        return results
