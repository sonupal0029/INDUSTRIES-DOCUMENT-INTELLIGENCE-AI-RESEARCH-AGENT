"""IndexingService: extracted document -> chunks -> embeddings -> vector database.

Re-indexing is safe: old vectors of the document are deleted first, and chunk ids are
deterministic, so running it twice never leaves duplicates.
"""
from __future__ import annotations

import logging
import time

from app.core.errors import AppError
from app.document_processing.chunking import ChunkingConfig, chunk_document
from app.document_processing.models import DocumentRecord, DocumentStatus, ExtractedDocument
from app.embeddings.providers import Embedder
from app.embeddings.service import IndexingConfig, embed_chunks, needs_reindex, prepare_points
from app.extraction.analysis import get_classifier
from app.rag.bm25 import BM25Index
from app.vectorstore.base import VectorStore

log = logging.getLogger(__name__)


class IndexingService:
    def __init__(self, store: VectorStore, embedder: Embedder, chunking: ChunkingConfig,
                 keyword_index: BM25Index | None = None):
        self.store, self.embedder, self.chunking = store, embedder, chunking
        self.keyword_index = keyword_index          # BM25 index kept in step with the vector store
        self.config = IndexingConfig(chunking, embedder.name, embedder.dim)
        self.store.ensure_collection(embedder.dim)

    def index(self, record: DocumentRecord, extracted: ExtractedDocument) -> int:
        """Index one document and update its record. Returns the number of vectors stored."""
        started = time.perf_counter()
        try:
            doc_type = get_classifier().predict(extracted.full_text).label
            chunks = chunk_document(extracted, document_id=record.document_id, workspace_id=record.workspace_id,
                                    document_name=record.filename, config=self.chunking, doc_type=doc_type)
            points = prepare_points(chunks, embed_chunks(chunks, self.embedder))
            self.store.delete_document(record.workspace_id, record.document_id)   # replace, never duplicate
            self.store.upsert(points)
            if self.keyword_index is not None:
                self.keyword_index.remove_document(record.workspace_id, record.document_id)
                self.keyword_index.add(chunks)
        except AppError as exc:
            record.status, record.error = DocumentStatus.FAILED, f"Indexing failed: {exc.message}"
            log.warning("Indexing failed for %s: %s", record.filename, exc.message)
            return 0
        record.status = DocumentStatus.INDEXED
        record.doc_type, record.chunk_count = doc_type, len(points)
        record.index_fingerprint = self.config.fingerprint
        log.info("Indexed %s: %d vectors in %.2fs", record.filename, len(points), time.perf_counter() - started)
        return len(points)

    def is_stale(self, record: DocumentRecord) -> bool:
        return needs_reindex(record.index_fingerprint, self.config)

    def remove(self, record: DocumentRecord) -> None:
        self.store.delete_document(record.workspace_id, record.document_id)
        if self.keyword_index is not None:
            self.keyword_index.remove_document(record.workspace_id, record.document_id)
        record.chunk_count, record.index_fingerprint = None, None
