"""The SQL registry must obey exactly the same contract as the in-memory one (tests/registry_contract.py)."""
import pytest

from tests.db_support import fresh_sql, sql_backends
from tests.registry_contract import RegistryContract, rec, extraction


@pytest.fixture(params=sql_backends())
def backend(request):
    return request.param


class TestSqlRegistry(RegistryContract):
    @pytest.fixture
    def reg(self, backend):
        from app.db.sql import SqlDocumentRegistry
        engine, sf = fresh_sql(backend)
        yield SqlDocumentRegistry(sf)
        engine.dispose()

    def test_nul_bytes_are_stripped_instead_of_failing(self, reg):
        r = rec(name="we\x00ird.pdf", error="bad\x00thing", metadata={"k": "a\x00b"})
        reg.add(r)
        ex = extraction("pa\x00ge")
        ex.metadata["t"] = "x\x00y"
        reg.save_extraction(r.document_id, ex)
        got, gx = reg.get("w1", r.document_id), reg.get_extraction("w1", r.document_id)
        assert got.filename == "weird.pdf" and got.error == "badthing" and got.metadata == {"k": "ab"}
        assert gx.pages[0].text == "page 1" and gx.metadata["t"] == "xy"

    def test_unknown_extraction_is_none_but_empty_extraction_is_kept(self, reg):
        from app.document_processing.models import ExtractedDocument
        r = rec()
        reg.add(r)
        assert reg.get_extraction("w1", r.document_id) is None                       # never saved
        reg.save_extraction(r.document_id, ExtractedDocument(pages=[], warnings=["empty"]))
        assert reg.get_extraction("w1", r.document_id).warnings == ["empty"]         # saved, zero pages

    def test_data_survives_a_new_registry_object_on_the_same_database(self, backend):
        from app.db.sql import SqlDocumentRegistry
        engine, sf = fresh_sql(backend)
        a = SqlDocumentRegistry(sf)
        r = rec()
        a.add(r)
        a.save_extraction(r.document_id, extraction())
        b = SqlDocumentRegistry(sf)                       # like a restarted application
        assert b.get("w1", r.document_id).filename == "a.pdf" and b.get_extraction("w1", r.document_id).pages[0].tables
        engine.dispose()
