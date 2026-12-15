import threading

import pytest

from app.core.config import Settings
from app.core.errors import DuplicateDocument, NotFoundError, ValidationFailure
from app.document_processing.models import DocumentStatus
from app.embeddings.providers import HashingEmbedder
from app.rag.context import NOT_FOUND
from app.services.container import build_services
from app.vectorstore.memory_store import InMemoryVectorStore
from tests.conftest import run
from tests.helpers import make_docx, make_text_pdf
from tests.sample_builders import CONTRACT_2025, CONTRACT_2026
from tests.test_rag_citations_pipeline import FakeLLM


def svc(llm=None, **settings):
    return build_services(Settings(ocr_enabled=False, **settings), store=InMemoryVectorStore(), embedder=HashingEmbedder(1024),
                          llm=llm, use_llm_from_settings=False)


@pytest.fixture
def s():
    x = svc()
    x.upload("w1", "vendor_agreement_2025.pdf", make_text_pdf(CONTRACT_2025))
    x.upload("w1", "vendor_agreement_2026.docx", make_docx(CONTRACT_2026, heading="Vendor Agreement 2026"))
    x.upload("w2", "other.docx", make_docx(["Secret", "Other company pays suppliers within 90 days."]))
    return x


def test_upload_indexes_and_reports_status(s):
    docs = s.list_documents("w1")
    assert len(docs) == 2 and all(d.status == DocumentStatus.INDEXED and d.chunk_count for d in docs)
    st = s.status("w1")
    assert st["documents"] == 2 and st["vectors"] > 0 and st["answer_mode"] == "extractive" and st["llm"] == "none"


def test_duplicate_and_invalid_uploads_raise(s):
    same = make_docx(["Same", "Exactly the same bytes twice."])
    s.upload("w1", "same.docx", same)
    with pytest.raises(DuplicateDocument):
        s.upload("w1", "again.docx", same)
    with pytest.raises(Exception):
        s.upload("w1", "evil.exe", b"MZ")
    assert s.upload("w3", "same.docx", same).status == DocumentStatus.INDEXED   # same file, other workspace is fine


def test_search_and_ask_only_see_own_workspace(s):
    r = s.search("w1", "pay suppliers within 90 days")
    assert all(h["document_name"] != "other.docx" for h in r.hits)
    a = run(s.ask("w1", "which suppliers are paid within 90 days"))
    assert all(c.document_name != "other.docx" for c in a.citations)   # w2 text never leaks
    b = run(s.ask("w2", "which suppliers are paid within 90 days"))
    assert b.found and {c.document_name for c in b.citations} == {"other.docx"}
    assert not run(s.ask("w3", "which suppliers are paid within 90 days")).found                   # empty workspace


def test_search_result_shape_and_document_filter(s):
    first = s.list_documents("w1")[0]
    r = s.search("w1", "terminate agreement notice", document_ids=[first.document_id])
    assert r.hits and {h["document_id"] for h in r.hits} == {first.document_id}
    assert set(r.hits[0]) == {"rank", "score", "document_id", "document_name", "page", "section", "excerpt"}


def test_delete_removes_everything_and_hides_other_workspaces(s):
    victim = s.list_documents("w1")[0]
    with pytest.raises(NotFoundError):
        s.delete_document("w2", victim.document_id)          # another workspace cannot delete it
    before = s.status("w1")["vectors"]
    s.delete_document("w1", victim.document_id)
    assert s.status("w1")["vectors"] < before and s.status("w1")["documents"] == 1
    assert all(h["document_id"] != victim.document_id for h in s.search("w1", "terminate agreement notice").hits)
    with pytest.raises(NotFoundError):
        s.get_document("w1", victim.document_id)


def test_question_validation(s):
    with pytest.raises(ValidationFailure):
        run(s.ask("w1", "   "))
    with pytest.raises(ValidationFailure):
        run(s.ask("w1", "x" * 3000))


def test_ask_uses_llm_when_configured_and_filters_documents():
    x = svc(FakeLLM("Invoices are payable within 45 days of receipt [S1]."))
    rec = x.upload("w1", "vendor_agreement_2025.pdf", make_text_pdf(CONTRACT_2025))
    a = run(x.ask("w1", "how many days to pay invoices", document_ids=[rec.document_id]))
    assert a.mode == "llm" and a.found and x.status("w1")["answer_mode"] == "llm"


def test_stream_validates_before_first_event(s):
    async def go():
        return [e async for e in s.ask_stream("w1", "how many days to pay invoices")]

    events = run(go())
    assert events[0]["type"] == "status" and events[-1]["type"] == "final" and events[-1]["data"]["found"]
    with pytest.raises(ValidationFailure):
        run(go_empty(s))


async def go_empty(s):
    return [e async for e in s.ask_stream("w1", "")]


def test_concurrent_uploads_and_searches_do_not_crash():
    x = svc()
    errors = []

    def uploader(n):
        try:
            for i in range(4):
                x.upload("w1", f"doc_{n}_{i}.docx", make_docx([f"Policy {n} {i}", f"Employees receive {n}{i} days of leave."]))
        except Exception as exc:  # pragma: no cover - only runs on failure
            errors.append(exc)

    def searcher():
        try:
            for _ in range(30):
                x.search("w1", "days of leave")
                x.list_documents("w1")
                x.status("w1")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=uploader, args=(n,)) for n in range(3)] + [threading.Thread(target=searcher) for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and x.status("w1")["indexed_documents"] == 12
