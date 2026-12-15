import pytest

from app.core.config import Settings
from app.core.errors import VectorStoreError
from app.document_processing.chunking import ChunkingConfig
from app.document_processing.models import DocumentStatus
from app.document_processing.registry import InMemoryDocumentRegistry
from app.document_processing.service import IngestionService
from app.embeddings.providers import HashingEmbedder
from app.services.indexing import IndexingService
from app.services.search import SemanticSearchService
from app.vectorstore.memory_store import InMemoryVectorStore
from tests.helpers import make_docx, make_text_pdf
from tests.sample_builders import CONTRACT_2025, CONTRACT_2026, make_invoice_pdf

POLICY = ["Leave Policy", "Employees receive 18 days of paid leave per year.", "Leave requests must be approved by the manager."]


@pytest.fixture
def env():
    reg = InMemoryDocumentRegistry()
    ingest = IngestionService(reg, Settings(ocr_enabled=False))
    store, emb = InMemoryVectorStore(), HashingEmbedder(1024)
    indexer = IndexingService(store, emb, ChunkingConfig("structure", 500, 80))
    search = SemanticSearchService(store, emb)

    def add(ws, name, data):
        rec = ingest.ingest(ws, name, data)
        indexer.index(rec, reg.get_extraction(ws, rec.document_id))
        reg.update(rec)
        return rec

    return type("Env", (), dict(reg=reg, store=store, emb=emb, indexer=indexer, search=search, add=add))


def test_index_sets_status_type_count_and_fingerprint(env):
    rec = env.add("w1", "agreement.pdf", make_text_pdf(CONTRACT_2025))
    assert rec.status == DocumentStatus.INDEXED and rec.doc_type == "contract"
    assert rec.chunk_count == env.store.count("w1", rec.document_id) > 3
    assert rec.index_fingerprint == env.indexer.config.fingerprint and not env.indexer.is_stale(rec)


def test_search_finds_the_right_clause_with_page_and_name(env):
    env.add("w1", "agreement.pdf", make_text_pdf(CONTRACT_2025))
    env.add("w1", "policy.docx", make_docx(POLICY))
    top = env.search.search("when must invoices be paid within how many days", "w1")[0]
    assert top.document_name == "agreement.pdf" and top.page == 2 and "45 days" in top.excerpt and top.section == "Payment Terms"
    leave = env.search.search("paid leave days per year", "w1")[0]
    assert leave.document_name == "policy.docx"
    assert [r.rank for r in env.search.search("payment", "w1")] == list(range(1, len(env.search.search("payment", "w1")) + 1))


def test_search_filters_by_document_and_type(env):
    a = env.add("w1", "a2025.pdf", make_text_pdf(CONTRACT_2025))
    b = env.add("w1", "a2026.docx", make_docx(CONTRACT_2026))
    inv = env.add("w1", "inv.pdf", make_invoice_pdf())
    only_b = env.search.search("payment invoices days", "w1", document_ids=[b.document_id], top_k=10)
    assert {r.document_id for r in only_b} == {b.document_id}
    invoices = env.search.search("total amount", "w1", doc_types=["invoice"], top_k=10)
    assert invoices and {r.document_id for r in invoices} == {inv.document_id}
    assert a.document_id not in {r.document_id for r in env.search.search("agreement", "w1", document_ids=[b.document_id])}


def test_other_workspace_sees_nothing(env):
    env.add("w1", "agreement.pdf", make_text_pdf(CONTRACT_2025))
    assert env.search.search("payment terms", "w2") == []


def test_reindexing_does_not_duplicate(env):
    rec = env.add("w1", "agreement.pdf", make_text_pdf(CONTRACT_2025))
    before = env.store.count("w1")
    env.indexer.index(rec, env.reg.get_extraction("w1", rec.document_id))
    assert env.store.count("w1") == before


def test_config_change_marks_documents_stale_and_reindex_replaces_vectors(env):
    rec = env.add("w1", "agreement.pdf", make_text_pdf(CONTRACT_2025))
    new = IndexingService(env.store, env.emb, ChunkingConfig("recursive", 120, 20))
    assert new.is_stale(rec)
    new.index(rec, env.reg.get_extraction("w1", rec.document_id))
    assert not new.is_stale(rec)
    assert env.store.count("w1", rec.document_id) == rec.chunk_count          # old vectors were replaced, not added


def test_remove_deletes_vectors(env):
    rec = env.add("w1", "agreement.pdf", make_text_pdf(CONTRACT_2025))
    env.indexer.remove(rec)
    assert env.store.count("w1") == 0 and rec.index_fingerprint is None


def test_blank_query_returns_nothing_and_min_score_filters(env):
    env.add("w1", "agreement.pdf", make_text_pdf(CONTRACT_2025))
    assert env.search.search("   ", "w1") == []
    assert env.search.search("zebra quantum", "w1", min_score=0.2) == []


def test_store_failure_marks_document_failed(env):
    class Broken(InMemoryVectorStore):
        def upsert(self, points):
            raise VectorStoreError("database unreachable")

    reg = InMemoryDocumentRegistry()
    rec = IngestionService(reg, Settings(ocr_enabled=False)).ingest("w1", "b.docx", make_docx(POLICY))
    n = IndexingService(Broken(), env.emb, ChunkingConfig()).index(rec, reg.get_extraction("w1", rec.document_id))
    assert n == 0 and rec.status == DocumentStatus.FAILED and "database unreachable" in rec.error
