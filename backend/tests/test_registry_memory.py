import pytest

from app.document_processing.models import DocumentRecord
from app.document_processing.registry import InMemoryDocumentRegistry


def make_record(workspace_id="ws1", filename="a.txt", sha256="a" * 64):
    return DocumentRecord(
        workspace_id=workspace_id,
        filename=filename,
        file_type="txt",
        size_bytes=10,
        sha256=sha256,
    )


def test_add_stores_an_independent_copy():
    registry = InMemoryDocumentRegistry()
    record = make_record()

    registry.add(record)
    record.filename = "changed.txt"

    stored = registry.get("ws1", record.document_id)
    assert stored is not None
    assert stored.filename == "a.txt"


def test_get_returns_an_independent_copy():
    registry = InMemoryDocumentRegistry()
    record = make_record()
    registry.add(record)

    retrieved = registry.get("ws1", record.document_id)
    retrieved.filename = "changed.txt"

    stored = registry.get("ws1", record.document_id)
    assert stored is not None
    assert stored.filename == "a.txt"


def test_update_persists_record_changes():
    registry = InMemoryDocumentRegistry()
    record = make_record()
    registry.add(record)

    record.filename = "updated.txt"
    registry.update(record)

    stored = registry.get("ws1", record.document_id)
    assert stored is not None
    assert stored.filename == "updated.txt"


def test_update_rejects_workspace_reassignment():
    registry = InMemoryDocumentRegistry()
    record = make_record()
    registry.add(record)

    record.workspace_id = "ws2"

    with pytest.raises(ValueError, match="cannot be moved"):
        registry.update(record)

    assert registry.get("ws1", record.document_id) is not None
    assert registry.get("ws2", record.document_id) is None


def test_list_all_returns_independent_copies():
    registry = InMemoryDocumentRegistry()
    record = make_record()
    registry.add(record)

    listed = registry.list_all()
    listed[0].filename = "changed.txt"

    stored = registry.get("ws1", record.document_id)
    assert stored is not None
    assert stored.filename == "a.txt"

def test_update_rejects_duplicate_hash_in_same_workspace():
    registry = InMemoryDocumentRegistry()
    first = make_record(filename="first.txt", sha256="a" * 64)
    second = make_record(filename="second.txt", sha256="b" * 64)

    registry.add(first)
    registry.add(second)

    second.sha256 = first.sha256

    with pytest.raises(ValueError, match="Duplicate document content"):
        registry.update(second)

    stored = registry.get("ws1", second.document_id)
    assert stored is not None
    assert stored.sha256 == "b" * 64
