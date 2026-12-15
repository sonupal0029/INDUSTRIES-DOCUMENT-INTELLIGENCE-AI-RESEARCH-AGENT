"""AppServices: the single object the HTTP layer talks to.

All real behaviour lives here (and in the modules it wires together), NOT in the route functions. Routes only
translate HTTP <-> these methods. That keeps the API layer thin and lets us test the behaviour without a web server.

Concurrency: web servers handle many requests at once and file processing runs in worker threads. Our current stores
are plain in-memory dictionaries, which are not safe to change while another thread reads them, so one lock
serialises uploads/deletes against searches. This is a Phase 8 simplification; PostgreSQL/Qdrant (Phase 12) do
their own concurrency control.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass
from typing import AsyncIterator

from app.core.config import Settings, get_settings
from app.comparison.engine import compare_documents
from app.extraction.analysis import analyze_document
from app.reports.builder import build_comparison_report, build_document_report
from app.core.errors import NotFoundError, ValidationFailure
from app.document_processing.chunking import ChunkingConfig
from app.document_processing.models import DocumentRecord, DocumentStatus
from app.db.memory import InMemoryHistoryStore, InMemoryReportStore
from app.db.ports import DocumentRegistry, HistoryEntry, HistoryStore, ReportStore
from app.document_processing.registry import InMemoryDocumentRegistry
from app.document_processing.service import IngestionService
from app.embeddings.providers import Embedder, build_embedder
from app.llm.providers import LLMProvider, build_llm
from app.rag.bm25 import BM25Index
from app.rag.pipeline import RagAnswer, RagPipeline
from app.rag.retriever import HybridRetriever
from app.services.indexing import IndexingService
from app.vectorstore.base import SearchFilter, VectorStore
from app.vectorstore.factory import build_vector_store
from app.agents.workflow import AgentWorkflow


log = logging.getLogger(__name__)


class _retrieve_lockedr:
    """Takes the shared lock around every retrieval so a search never sees a half-finished upload."""

    def __init__(self, inner: HybridRetriever, lock: threading.RLock):
        self._inner, self._lock = inner, lock

    def retrieve(self, *args, **kwargs):
        with self._lock:
            return self._inner.retrieve(*args, **kwargs)


@dataclass
class SearchResult:
    query: str
    confidence: float
    sufficient: bool
    hits: list[dict]


class AppServices:
    def __init__(self, settings: Settings, store: VectorStore, embedder: Embedder, llm: LLMProvider | None, *,
                 registry: DocumentRegistry | None = None, reports: ReportStore | None = None, history: HistoryStore | None = None):
        self.settings, self.store, self.embedder, self.llm = settings, store, embedder, llm
        self.lock = threading.RLock()
        self.registry = registry if registry is not None else InMemoryDocumentRegistry()
        self.reports = reports if reports is not None else InMemoryReportStore()
        self.history = history if history is not None else InMemoryHistoryStore()
        self.keyword = BM25Index()
        self.ingestion = IngestionService(self.registry, settings)
        chunking = ChunkingConfig.from_settings(settings)
        self.indexer = IndexingService(store, embedder, chunking, self.keyword)
        self.retriever = HybridRetriever(store, embedder, self.keyword, min_coverage=settings.min_retrieval_coverage,
                                         min_dense=settings.min_dense_score)
        self.pipeline = RagPipeline(_retrieve_lockedr(self.retriever, self.lock), llm, top_k=settings.retrieval_top_k,
                                    token_budget=settings.context_token_budget)
        self.agent = AgentWorkflow(self, settings.agent_engine, settings.agent_max_steps)

    # ------------------------------------------------------------ documents
    def upload(self, workspace_id: str, filename: str, data: bytes) -> DocumentRecord:
        """Validate -> extract -> chunk -> embed -> index. Validation/duplicate problems raise AppError;
        extraction/indexing problems are stored on the returned record (status=failed)."""
        with self.lock:
            record = self.ingestion.ingest(workspace_id, filename, data)
            if record.status == DocumentStatus.EXTRACTED:
                self.indexer.index(record, self.registry.get_extraction(workspace_id, record.document_id))
                self.registry.update(record)
            return record

    def list_documents(self, workspace_id: str) -> list[DocumentRecord]:
        with self.lock:
            return sorted(self.registry.list(workspace_id), key=lambda r: r.uploaded_at, reverse=True)

    def get_document(self, workspace_id: str, document_id: str) -> DocumentRecord:
        with self.lock:
            record = self.registry.get(workspace_id, document_id)
        if record is None:                                  # same answer for "missing" and "belongs to someone else"
            raise NotFoundError("Document not found.")
        return record

    def delete_document(self, workspace_id: str, document_id: str) -> None:
        with self.lock:
            record = self.get_document(workspace_id, document_id)
            self.indexer.remove(record)
            self.registry.delete(workspace_id, document_id)

    def _known(self, workspace_id: str) -> dict[str, str]:
        with self.lock:
            return {r.document_id: r.filename for r in self.registry.list(workspace_id) if r.status == DocumentStatus.INDEXED}

    def rebuild_indexes(self) -> dict:
        """Rebuild in-memory search indexes from persisted document extractions."""
        done = failed = skipped = 0
        with self.lock:
            for record in self.registry.list_all():
                if record.status not in (DocumentStatus.INDEXED, DocumentStatus.EXTRACTED):
                    skipped += 1
                    continue
                extracted = self.registry.get_extraction(record.workspace_id, record.document_id)
                if extracted is None:
                    failed += 1
                    continue
                self.indexer.index(record, extracted)
                self.registry.update(record)
                done += record.status == DocumentStatus.INDEXED
                failed += record.status == DocumentStatus.FAILED
        log.info("Index rebuild: %d indexed, %d failed, %d skipped", done, failed, skipped)
        return {"indexed": done, "failed": failed, "skipped": skipped}

    def known_documents(self, workspace_id: str) -> dict[str, str]:
        """Public document-name lookup used by the agent workflow."""
        return self._known(workspace_id)

    def compare(self, workspace_id: str, document_a: str, document_b: str, include_unchanged: bool = False):
        """Compare two documents clause by clause (A = before, B = after)."""
        if document_a == document_b:
            raise ValidationFailure("Choose two different documents to compare.")

        with self.lock:
            records = [self.get_document(workspace_id, d) for d in (document_a, document_b)]
            docs = [
                self.registry.get_extraction(workspace_id, r.document_id)
                for r in records
            ]

        for record, document in zip(records, docs):
            if document is None:
                raise ValidationFailure(
                    f"'{record.filename}' has no readable text "
                    f"({record.error or record.status.value}), so it cannot be compared."
                )

        analyses = [analyze_document(document) for document in docs]

        return compare_documents(
            docs[0],
            docs[1],
            (records[0].document_id, records[0].filename),
            (records[1].document_id, records[1].filename),
            analyses[0],
            analyses[1],
            include_unchanged=include_unchanged,
        )

    async def run_agent(self, workspace_id: str, question: str, document_ids=None, history=None):
        """Run the multi-agent workflow and record its completed result."""
        question = self.check_question(question)
        result = await self.agent.run(workspace_id, question, document_ids, history)
        self._log_history(workspace_id, question, result, intent=getattr(result, "intent", "agent"))
        return result

    async def build_report(self, workspace_id: str, kind: str, document_ids: list[str]):
        """kind='document' (1-5 documents) or 'comparison' (exactly 2: first = before, second = after)."""
        if kind == "comparison":
            if len(document_ids) != 2:
                raise ValidationFailure("A comparison report needs exactly two documents (before, after).")
            result = await asyncio.to_thread(self.compare, workspace_id, document_ids[0], document_ids[1])
            return build_comparison_report(result)
        if kind == "document":
            return await build_document_report(self, workspace_id, document_ids)
        raise ValidationFailure("Report kind must be 'document' or 'comparison'.")
    # ------------------------------------------------------------ persistence
    def save_report(self, workspace_id: str, report) -> str:
        return self.reports.save(workspace_id, report)

    def get_report(self, workspace_id: str, report_id: str):
        report = self.reports.get(workspace_id, report_id)
        if report is None:
            raise NotFoundError("Report not found.")
        return report

    def list_reports(self, workspace_id: str, limit: int = 50):
        return self.reports.list(workspace_id, limit=limit)

    def delete_report(self, workspace_id: str, report_id: str) -> bool:
        return self.reports.delete(workspace_id, report_id)

    def list_history(self, workspace_id: str, limit: int = 50, offset: int = 0):
        return self.history.list(workspace_id, limit=limit, offset=offset)

    def clear_history(self, workspace_id: str) -> int:
        return self.history.clear(workspace_id)

    def _log_history(self, workspace_id: str, question: str, result, intent: str = "qa") -> None:
        self.history.add(
            workspace_id,
            HistoryEntry(
                question=question,
                intent=intent,
                answer=result.answer,
                found=result.found,
                mode=result.mode,
                citations=[
                    citation.model_dump() if hasattr(citation, "model_dump") else citation
                    for citation in result.citations
                ],
                caveats=getattr(result, "caveats", []),
            ),
        )

    # ------------------------------------------------------------ search / ask
    def check_question(self, text: str) -> str:
        text = text.strip()
        if not text:
            raise ValidationFailure("The question is empty.")
        if len(text) > self.settings.max_question_chars:
            raise ValidationFailure(f"The question is too long (max {self.settings.max_question_chars} characters).")
        return text

    @staticmethod
    def _filter(document_ids, page_min=None, page_max=None) -> SearchFilter | None:
        if not document_ids and page_min is None and page_max is None:
            return None
        return SearchFilter(document_ids=tuple(document_ids) if document_ids else None, page_min=page_min, page_max=page_max)

    def search(self, workspace_id: str, query: str, top_k: int = 6, document_ids=None, page_min=None, page_max=None) -> SearchResult:
        query = self.check_question(query)
        result = self._retrieve_locked(workspace_id, query, top_k, self._filter(document_ids, page_min, page_max))
        hits = [{"rank": i, "score": round(h.score, 4), "document_id": h.chunk.document_id, "document_name": h.chunk.document_name,
                 "page": h.chunk.page_number, "section": h.chunk.section, "excerpt": h.chunk.text[:300]}
                for i, h in enumerate(result.hits, start=1)]
        return SearchResult(query, round(result.confidence, 3), result.sufficient, hits)
    def retrieve_chunks(self, workspace_id: str, query: str, top_k: int = 10, document_ids=None):
        """Return complete retrieved chunks for evaluation."""
        query = self.check_question(query)
        return self._retrieve_locked(
            workspace_id,
            query,
            top_k,
            self._filter(document_ids),
        )


    def _retrieve_locked(self, workspace_id, query, top_k, flt):
        return self.pipeline.retriever.retrieve(query, workspace_id, top_k=top_k, flt=flt,
                                                known_documents=self._known(workspace_id))

    async def ask(self, workspace_id: str, question: str, document_ids=None, history=None,
                  record_history: bool = True) -> RagAnswer:
        question = self.check_question(question)
        known = await asyncio.to_thread(self._known, workspace_id)
        result = await self.pipeline.answer(
            question, workspace_id, flt=self._filter(document_ids),
            known_documents=known, history=history,
        )
        if record_history:
            self._log_history(workspace_id, question, result)
        return result

    async def ask_stream(self, workspace_id: str, question: str, document_ids=None, history=None,
                         record_history: bool = True) -> AsyncIterator[dict]:
        question = self.check_question(question)             # raised BEFORE streaming starts, so the client gets a proper 4xx
        known = await asyncio.to_thread(self._known, workspace_id)
        async for event in self.pipeline.stream(
            question, workspace_id, flt=self._filter(document_ids),
            known_documents=known, history=history,
        ):
            if record_history and event.get("type") == "final":
                data = event.get("data") or {}
                self.history.add(
                    workspace_id,
                    HistoryEntry(
                        question=question,
                        answer=data.get("answer", ""),
                        found=bool(data.get("found", False)),
                        mode=data.get("mode", "unknown"),
                        citations=data.get("citations", []),
                    ),
                )
            yield event

    # ------------------------------------------------------------ status
    def status(self, workspace_id: str) -> dict:
        with self.lock:
            docs = self.registry.list(workspace_id)
            vectors = self.store.count(workspace_id)
        return {"workspace": workspace_id, "documents": len(docs),
                "indexed_documents": sum(d.status == DocumentStatus.INDEXED for d in docs),
                "vectors": vectors, "embedder": self.embedder.name,
                "llm": f"{self.llm.name}:{self.llm.model}" if self.llm else "none",
                "answer_mode": "llm" if self.llm else "extractive"}


def build_services(settings: Settings | None = None, *, store: VectorStore | None = None,
                   embedder: Embedder | None = None, llm: LLMProvider | None = None,
                   use_llm_from_settings: bool = True, registry: DocumentRegistry | None = None,
                   reports: ReportStore | None = None, history: HistoryStore | None = None) -> AppServices:
    """Wire services; use SQL persistence when DATABASE_URL is configured."""
    settings = settings or get_settings()
    if llm is None and use_llm_from_settings:
        llm = build_llm(settings)
    if settings.database_url and registry is None:
        from app.db.factory import build_persistence
        registry, reports, history = build_persistence(settings)
    return AppServices(
        settings, store or build_vector_store(settings), embedder or build_embedder(settings), llm,
        registry=registry, reports=reports, history=history,
    )
