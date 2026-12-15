"""One set of rules that EVERY document registry must obey (in-memory, copy-returning, SQLite, PostgreSQL).

If the in-memory registry and a SQL registry both pass these tests, the rest of the application cannot tell them apart.
This file is imported by test_registry_memory.py (runs everywhere) and test_registry_sql.py (needs SQLAlchemy)."""
import copy
from datetime import datetime, timezone

import pytest

from app.core.errors import DuplicateDocument
from app.document_processing.models import DocumentRecord, DocumentStatus, ExtractedDocument, PageContent


def rec(ws="w1", name="a.pdf", sha="a" * 64, **kw) -> DocumentRecord:
    return DocumentRecord(workspace_id=ws, filename=name, file_type="pdf", size_bytes=123, sha256=sha, **kw)


def extraction(text="Hello page one.", pages=2) -> ExtractedDocument:
    return ExtractedDocument(
        pages=[PageContent(page_number=i + 1, text=f"{text} {i + 1}", tables=[[["Item", "Qty"], ["Widget", "2"]]] if i == 0 else [],
                           ocr_used=i == 1, logical=(i == 1)) for i in range(pages)],
        metadata={"title": "Ünïcödé 日本 ₹", "nested": {"a": [1, 2, {"b": None}]}}, warnings=["page 2 was blurry"])


class RegistryContract:
    """Subclass and provide `make_registry()` (fresh, empty registry per test)."""

    def make_registry(self):  # pragma: no cover
        raise NotImplementedError

    @pytest.fixture
    def reg(self):
        return self.make_registry()

    # ---------------------------------------------------------------- records
    def test_roundtrip_preserves_every_field(self, reg):
        r = rec(status=DocumentStatus.INDEXED, page_count=2, error=None, doc_type="contract", chunk_count=7, index_fingerprint="fp1",
                metadata={"k": [1, {"x": "ü"}]})
        reg.add(r)
        got = reg.get("w1", r.document_id)
        assert got is not None
        assert got is not r
        for f in ("document_id", "workspace_id", "filename", "file_type", "size_bytes", "sha256", "status", "page_count", "error",
                  "doc_type", "chunk_count", "index_fingerprint", "metadata"):
            assert getattr(got, f) == getattr(r, f), f
        assert got.uploaded_at.astimezone(timezone.utc) == r.uploaded_at.astimezone(timezone.utc)
        assert got.uploaded_at.tzinfo is not None                      # timezone-aware, never naive
        assert isinstance(got.status, DocumentStatus)

    def test_workspace_isolation(self, reg):
        a, b = rec("w1", "a.pdf", "a" * 64), rec("w2", "b.pdf", "b" * 64)
        reg.add(a), reg.add(b)
        assert reg.get("w2", a.document_id) is None and reg.get("w1", b.document_id) is None
        assert [r.filename for r in reg.list("w1")] == ["a.pdf"] and [r.filename for r in reg.list("w2")] == ["b.pdf"]
        assert reg.list("nobody") == []
        assert {r.filename for r in reg.list_all()} == {"a.pdf", "b.pdf"}

    def test_duplicate_hash_is_per_workspace(self, reg):
        first = rec("w1", "a.pdf", "c" * 64)
        reg.add(first)
        assert reg.find_by_hash("w1", "c" * 64).document_id == first.document_id
        assert reg.find_by_hash("w2", "c" * 64) is None and reg.find_by_hash("w1", "d" * 64) is None
        with pytest.raises(DuplicateDocument) as exc:
            reg.add(rec("w1", "copy.pdf", "c" * 64))                    # same file, same workspace: rejected by the storage itself
        assert exc.value.existing_document_id == first.document_id
        reg.add(rec("w2", "copy.pdf", "c" * 64))                        # same file, other workspace: fine
        assert len(reg.list("w1")) == 1

    def test_update_persists_changes(self, reg):
        r = rec()
        reg.add(r)
        fresh = reg.get("w1", r.document_id)
        fresh.status, fresh.chunk_count, fresh.error, fresh.metadata = DocumentStatus.FAILED, 5, "boom", {"a": 1}
        reg.update(fresh)
        again = reg.get("w1", r.document_id)
        assert (again.status, again.chunk_count, again.error, again.metadata) == (DocumentStatus.FAILED, 5, "boom", {"a": 1})
        assert len(reg.list("w1")) == 1                                 # updated in place, not duplicated

    def test_changes_without_update_are_not_stored_by_a_database(self, reg):
        """Documents the difference between registries: this test only asserts what is TRUE for all of them - after update() it is stored."""
        r = rec()
        reg.add(r)
        got = reg.get("w1", r.document_id)
        got.page_count = 9
        reg.update(got)
        assert reg.get("w1", r.document_id).page_count == 9

    def test_update_unknown_record_raises(self, reg):
        with pytest.raises(KeyError):
            reg.update(rec())

    def test_update_cannot_move_a_record_to_another_workspace_hash_collision(self, reg):
        a, b = rec("w1", "a.pdf", "e" * 64), rec("w1", "b.pdf", "f" * 64)
        reg.add(a), reg.add(b)
        clash = reg.get("w1", b.document_id)
        clash.sha256 = "e" * 64
        with pytest.raises(DuplicateDocument):
            reg.update(clash)

    # ---------------------------------------------------------------- extraction
    def test_extraction_roundtrip(self, reg):
        r = rec()
        reg.add(r)
        ex = extraction()
        reg.save_extraction(r.document_id, ex)
        got = reg.get_extraction("w1", r.document_id)
        assert got is not None and got.model_dump() == ex.model_dump()
        assert [p.page_number for p in got.pages] == [1, 2]            # reading order preserved

    def test_extraction_is_replaced_not_appended(self, reg):
        r = rec()
        reg.add(r)
        reg.save_extraction(r.document_id, extraction("old", pages=3))
        reg.save_extraction(r.document_id, extraction("new", pages=1))
        got = reg.get_extraction("w1", r.document_id)
        assert [p.text for p in got.pages] == ["new 1"]

    def test_extraction_respects_workspaces_and_missing(self, reg):
        r = rec()
        reg.add(r)
        reg.save_extraction(r.document_id, extraction())
        assert reg.get_extraction("w2", r.document_id) is None and reg.get_extraction("w1", "nope") is None
        assert reg.get_extraction("w1", rec().document_id) is None

    def test_large_text_and_unicode_survive(self, reg):
        r = rec()
        reg.add(r)
        big = ("Ünïcödé ₹ 日本語 " * 40_000)[:700_000]
        reg.save_extraction(r.document_id, ExtractedDocument(pages=[PageContent(page_number=1, text=big)]))
        assert reg.get_extraction("w1", r.document_id).pages[0].text == big

    # ---------------------------------------------------------------- delete
    def test_delete_removes_record_and_extraction(self, reg):
        r = rec()
        reg.add(r)
        reg.save_extraction(r.document_id, extraction())
        assert reg.delete("w1", r.document_id) is True
        assert reg.get("w1", r.document_id) is None and reg.get_extraction("w1", r.document_id) is None and reg.list_all() == []
        assert reg.delete("w1", r.document_id) is False                 # second time: nothing there
        reg.add(rec("w1", "again.pdf", r.sha256))                       # the hash is free again after deletion

    def test_delete_from_wrong_workspace_does_nothing(self, reg):
        r = rec()
        reg.add(r)
        reg.save_extraction(r.document_id, extraction())
        assert reg.delete("w2", r.document_id) is False
        assert reg.get("w1", r.document_id) is not None and reg.get_extraction("w1", r.document_id) is not None
