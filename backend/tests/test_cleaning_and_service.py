import pytest

from app.core.config import Settings
from app.core.errors import DuplicateDocument, ValidationFailure
from app.document_processing.cleaning import clean_document, clean_text
from app.document_processing.models import DocumentStatus, ExtractedDocument, PageContent
from app.document_processing.registry import InMemoryDocumentRegistry
from app.document_processing.service import IngestionService
from tests.helpers import make_docx, make_scanned_pdf, make_text_pdf


def test_clean_text_joins_hyphenated_words_and_fixes_spaces():
    assert clean_text("pay-\nment   terms\r\n\r\n\r\n\r\nnet 30") == "payment terms\n\nnet 30"


def test_clean_text_normalizes_ligatures_and_control_chars():
    assert clean_text("ﬁnal\x00 report") == "final report"


def test_repeated_header_and_page_numbers_removed_but_body_kept():
    pages = [PageContent(page_number=i, text=f"ACME CONFIDENTIAL\nBody text {i} is unique\nPage {i} of 4") for i in range(1, 5)]
    doc = clean_document(ExtractedDocument(pages=pages))
    for p in doc.pages:
        assert "CONFIDENTIAL" not in p.text and "Page" not in p.text
        assert f"Body text {p.page_number} is unique" in p.text


def test_short_documents_are_not_stripped():
    doc = ExtractedDocument(pages=[PageContent(page_number=1, text="HEADER\nbody"), PageContent(page_number=2, text="HEADER\nmore")])
    assert "HEADER" in clean_document(doc).pages[0].text


@pytest.fixture
def service():
    return IngestionService(InMemoryDocumentRegistry(), Settings(ocr_enabled=False))


def test_successful_ingestion_sets_status_pages_and_metadata(service):
    rec = service.ingest("ws1", "contract.pdf", make_text_pdf(["Payment terms: net 45 days.", "Termination clause."]))
    assert rec.status == DocumentStatus.EXTRACTED and rec.page_count == 2 and rec.error is None
    assert rec.metadata["word_count"] > 3 and rec.metadata["page_count"] == 2
    assert service.registry.get_extraction("ws1", rec.document_id).pages[0].page_number == 1


def test_duplicate_in_same_workspace_rejected_but_allowed_in_another(service):
    data = make_docx(["Same content"])
    first = service.ingest("ws1", "a.docx", data)
    with pytest.raises(DuplicateDocument) as exc:
        service.ingest("ws1", "renamed.docx", data)
    assert exc.value.existing_document_id == first.document_id
    assert service.ingest("ws2", "a.docx", data).status == DocumentStatus.EXTRACTED


def test_invalid_upload_raises_and_is_not_stored(service):
    with pytest.raises(ValidationFailure):
        service.ingest("ws1", "x.exe", b"MZ...")
    assert service.registry.list("ws1") == []


def test_corrupt_pdf_is_recorded_as_failed_not_raised(service):
    rec = service.ingest("ws1", "bad.pdf", b"%PDF-1.4 this is broken")
    assert rec.status == DocumentStatus.FAILED and rec.error


def test_scanned_pdf_without_ocr_fails_with_helpful_message(service):
    rec = service.ingest("ws1", "scan.pdf", make_scanned_pdf("HELLO WORLD"))
    assert rec.status == DocumentStatus.FAILED and "No text could be extracted" in rec.error


def test_workspace_isolation_in_registry(service):
    rec = service.ingest("ws1", "a.docx", make_docx(["secret"]))
    assert service.registry.get("ws2", rec.document_id) is None
    assert service.registry.get_extraction("ws2", rec.document_id) is None
    assert service.registry.list("ws2") == []
