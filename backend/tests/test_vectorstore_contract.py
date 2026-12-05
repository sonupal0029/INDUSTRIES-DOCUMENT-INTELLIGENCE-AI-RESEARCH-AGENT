"""One set of tests that EVERY vector store must pass.

  * memory        - always runs.
  * qdrant-local  - runs if `qdrant-client` is installed (in-process, no Docker needed).
  * qdrant-server - runs if the env var QDRANT_TEST_URL is set, e.g. http://localhost:6333
                    (uses a throw-away collection and deletes it afterwards).
"""
import os
import uuid

import pytest

from app.core.errors import VectorStoreError
from app.document_processing.models import Chunk
from app.embeddings.service import VectorPoint
from app.vectorstore.base import SearchFilter
from app.vectorstore.memory_store import InMemoryVectorStore

DIM = 4
E = {"x": [1.0, 0.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0, 0.0], "z": [0.0, 0.0, 1.0, 0.0], "xy": [0.7, 0.7, 0.0, 0.0]}


@pytest.fixture(params=["memory", "qdrant-local", "qdrant-server"])
def store(request):
    cleanup = None
    if request.param == "memory":
        s = InMemoryVectorStore()
    else:
        pytest.importorskip("qdrant_client")
        from qdrant_client import QdrantClient

        from app.vectorstore.qdrant_store import QdrantVectorStore

        if request.param == "qdrant-local":
            s = QdrantVectorStore(client=QdrantClient(":memory:"), collection="t")
        else:
            url = os.environ.get("QDRANT_TEST_URL")
            if not url:
                pytest.skip("set QDRANT_TEST_URL to test against a Qdrant server")
            s = QdrantVectorStore(url=url, collection=f"test_{uuid.uuid4().hex}")
            cleanup = lambda: s.client.delete_collection(s.collection)  # noqa: E731
    s.ensure_collection(DIM)
    yield s
    if cleanup:
        cleanup()


def point(ws, doc, idx, vec, page=1, doc_type="contract", text="text"):
    chunk = Chunk(chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ws}:{doc}:{idx}")), document_id=doc, workspace_id=ws,
                  document_name=f"{doc}.pdf", chunk_index=idx, page_number=page, char_start=0, char_end=len(text),
                  text=text, doc_type=doc_type)
    return VectorPoint(id=chunk.chunk_id, vector=E[vec], payload=chunk.model_dump())


def test_search_returns_best_match_first_with_metadata(store):
    store.upsert([point("w1", "d1", 0, "x", text="about x"), point("w1", "d1", 1, "y", text="about y"),
                  point("w1", "d1", 2, "xy", text="about both")])
    hits = store.search(E["x"], "w1", top_k=3)
    assert [h.chunk.text for h in hits] == ["about x", "about both", "about y"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-4) and hits[0].score > hits[1].score > hits[2].score
    assert hits[0].chunk.document_name == "d1.pdf" and hits[0].chunk.page_number == 1


def test_top_k_limits_results(store):
    store.upsert([point("w1", "d1", i, v) for i, v in enumerate(["x", "y", "z", "xy"])])
    assert len(store.search(E["x"], "w1", top_k=2)) == 2


def test_workspace_isolation(store):
    store.upsert([point("w1", "d1", 0, "x", text="secret of w1"), point("w2", "d2", 0, "x", text="data of w2")])
    assert [h.chunk.text for h in store.search(E["x"], "w1")] == ["secret of w1"]
    assert [h.chunk.text for h in store.search(E["x"], "w2")] == ["data of w2"]
    assert store.search(E["x"], "w3") == []
    assert store.count("w1") == 1 and store.count("w2") == 1 and store.count("w3") == 0


def test_workspace_id_is_mandatory(store):
    with pytest.raises(ValueError):
        store.search(E["x"], "")
    with pytest.raises(ValueError):
        store.delete_document("", "d1")


def test_filter_by_document_ids(store):
    store.upsert([point("w1", "d1", 0, "x"), point("w1", "d2", 0, "x")])
    hits = store.search(E["x"], "w1", flt=SearchFilter(document_ids=("d2",)))
    assert [h.chunk.document_id for h in hits] == ["d2"]
    assert store.search(E["x"], "w1", flt=SearchFilter(document_ids=())) == []


def test_filter_by_doc_type(store):
    store.upsert([point("w1", "d1", 0, "x", doc_type="invoice"), point("w1", "d2", 0, "x", doc_type="contract")])
    hits = store.search(E["x"], "w1", flt=SearchFilter(doc_types=("invoice",)))
    assert [h.chunk.document_id for h in hits] == ["d1"]


def test_filter_by_page_range(store):
    store.upsert([point("w1", "d1", i, "x", page=i + 1) for i in range(5)])
    pages = lambda **kw: sorted(h.chunk.page_number for h in store.search(E["x"], "w1", top_k=10, flt=SearchFilter(**kw)))  # noqa: E731
    assert pages(page_min=2, page_max=3) == [2, 3]
    assert pages(page_min=4) == [4, 5] and pages(page_max=2) == [1, 2]


def test_filters_combine_with_and(store):
    store.upsert([point("w1", "d1", 0, "x", page=1), point("w1", "d1", 1, "x", page=2), point("w1", "d2", 0, "x", page=2)])
    hits = store.search(E["x"], "w1", top_k=10, flt=SearchFilter(document_ids=("d1",), page_min=2))
    assert [(h.chunk.document_id, h.chunk.page_number) for h in hits] == [("d1", 2)]


def test_min_score_drops_weak_matches(store):
    store.upsert([point("w1", "d1", 0, "x"), point("w1", "d1", 1, "xy"), point("w1", "d1", 2, "z")])
    assert len(store.search(E["x"], "w1", top_k=10, min_score=0.5)) == 2


def test_upsert_is_idempotent(store):
    p = point("w1", "d1", 0, "x", text="first")
    store.upsert([p])
    store.upsert([point("w1", "d1", 0, "x", text="second")])      # same id, new content
    assert store.count("w1") == 1 and store.search(E["x"], "w1")[0].chunk.text == "second"


def test_delete_document_only_touches_that_document_in_that_workspace(store):
    store.upsert([point("w1", "d1", 0, "x"), point("w1", "d1", 1, "y"), point("w1", "d2", 0, "x"), point("w2", "d1", 0, "x")])
    store.delete_document("w1", "d1")
    assert store.count("w1", "d1") == 0 and store.count("w1", "d2") == 1 and store.count("w2", "d1") == 1


def test_get_document_chunks_in_order(store):
    store.upsert([point("w1", "d1", 2, "x"), point("w1", "d1", 0, "y"), point("w1", "d1", 1, "z"), point("w1", "d2", 0, "x")])
    assert [c.chunk_index for c in store.get_document_chunks("w1", "d1")] == [0, 1, 2]
    assert store.get_document_chunks("w2", "d1") == []


def test_dimension_mismatch_is_rejected(store):
    with pytest.raises(VectorStoreError, match="dimension"):
        store.ensure_collection(DIM + 1)
    store.ensure_collection(DIM)           # same dimension again is fine


def test_health(store):
    assert store.health() is True
