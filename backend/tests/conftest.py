"""Shared fixtures: a small indexed workspace of synthetic documents."""
import asyncio
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.document_processing.chunking import ChunkingConfig
from app.document_processing.registry import InMemoryDocumentRegistry
from app.document_processing.service import IngestionService
from app.embeddings.providers import HashingEmbedder
from app.rag.bm25 import BM25Index
from app.rag.retriever import HybridRetriever
from app.services.indexing import IndexingService
from app.vectorstore.memory_store import InMemoryVectorStore
from tests.helpers import make_docx, make_text_pdf
from tests.sample_builders import CONTRACT_2025, CONTRACT_2026, make_invoice_pdf

POLICY = ["Leave Policy", "Employees receive 18 days of paid leave per year.", "Leave requests must be approved by the manager."]


def run(coro):
    """Run an async function from a normal test."""
    return asyncio.run(coro)


class Workspace:
    """Builds ingest -> index pipelines on in-memory components."""

    def __init__(self):
        self.reg = InMemoryDocumentRegistry()
        self.ingest = IngestionService(self.reg, Settings(ocr_enabled=False))
        self.store, self.embedder, self.keyword = InMemoryVectorStore(), HashingEmbedder(1024), BM25Index()
        self.indexer = IndexingService(self.store, self.embedder, ChunkingConfig("structure", 500, 80), self.keyword)
        self.retriever = HybridRetriever(self.store, self.embedder, self.keyword, min_coverage=0.5)
        self.records = {}

    def add(self, ws, name, data):
        rec = self.ingest.ingest(ws, name, data)
        self.indexer.index(rec, self.reg.get_extraction(ws, rec.document_id))
        self.reg.update(rec)
        self.records[(ws, name)] = rec
        return rec

    def known(self, ws):
        return {r.document_id: r.filename for (w, _), r in self.records.items() if w == ws}


@pytest.fixture
def space():
    w = Workspace()
    w.add("w1", "vendor_agreement_2025.pdf", make_text_pdf(CONTRACT_2025))
    w.add("w1", "vendor_agreement_2026.docx", make_docx(CONTRACT_2026, heading="Vendor Agreement 2026"))
    w.add("w1", "invoice_INV-1001.pdf", make_invoice_pdf())
    w.add("w1", "leave_policy.docx", make_docx(POLICY))
    w.add("w2", "other_company.docx", make_docx(["Secret Pricing", "Other company pays suppliers within 90 days."]))
    return SimpleNamespace(w=w, ws="w1")
