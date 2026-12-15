"""Real HTTP tests through FastAPI's TestClient.

They need:  pip install fastapi httpx python-multipart
They are SKIPPED when those packages are missing. They were written WITHOUT being run in the authoring sandbox
(FastAPI could not be installed there), so the first run on your machine is their first run.
"""
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.embeddings.providers import HashingEmbedder  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services.container import build_services  # noqa: E402
from app.vectorstore.memory_store import InMemoryVectorStore  # noqa: E402
from tests.helpers import make_docx, make_text_pdf  # noqa: E402
from tests.sample_builders import CONTRACT_2025  # noqa: E402

KEY_A, KEY_B = "key-a-0123456789abcdef", "key-b-0123456789abcdef"
HA, HB = {"X-API-Key": KEY_A}, {"X-API-Key": KEY_B}


def make_client(**overrides):
    settings = Settings(ocr_enabled=False, api_keys=f"{KEY_A}:acme,{KEY_B}:beta", cors_origins="http://localhost:5173", **overrides)
    services = build_services(settings, store=InMemoryVectorStore(), embedder=HashingEmbedder(1024), use_llm_from_settings=False)
    return TestClient(create_app(services, settings))


@pytest.fixture
def client():
    return make_client()


def upload(client, headers, name="vendor_agreement_2025.pdf", data=None, ctype="application/pdf"):
    data = data if data is not None else make_text_pdf(CONTRACT_2025)
    return client.post("/api/v1/documents", headers=headers, files={"file": (name, data, ctype)})


def test_health_is_public_and_minimal(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"} and r.headers["x-request-id"]
    assert r.headers["x-content-type-options"] == "nosniff"


def test_api_requires_a_valid_key(client):
    assert client.get("/api/v1/documents").status_code == 401
    assert client.get("/api/v1/documents", headers={"X-API-Key": "nope-nope-nope-nope"}).status_code == 401
    assert client.get("/api/v1/documents", headers=HA).status_code == 200


def test_upload_list_get_delete_roundtrip(client):
    r = upload(client, HA)
    assert r.status_code == 201
    doc = r.json()
    assert doc["status"] == "indexed" and doc["chunk_count"] > 0 and "sha256" not in doc
    assert client.get("/api/v1/documents", headers=HA).json()["documents"][0]["document_id"] == doc["document_id"]
    assert client.get(f"/api/v1/documents/{doc['document_id']}", headers=HA).status_code == 200
    assert client.delete(f"/api/v1/documents/{doc['document_id']}", headers=HA).status_code == 204
    assert client.get(f"/api/v1/documents/{doc['document_id']}", headers=HA).status_code == 404


def test_other_workspace_cannot_see_or_delete(client):
    doc = upload(client, HA).json()
    assert client.get("/api/v1/documents", headers=HB).json()["documents"] == []
    assert client.get(f"/api/v1/documents/{doc['document_id']}", headers=HB).status_code == 404
    assert client.delete(f"/api/v1/documents/{doc['document_id']}", headers=HB).status_code == 404
    assert client.get(f"/api/v1/documents/{doc['document_id']}", headers=HA).status_code == 200


def test_duplicate_upload_is_409_with_existing_id(client):
    data = make_docx(["Same", "Same bytes."])
    first = upload(client, HA, "a.docx", data, "application/octet-stream").json()
    r = upload(client, HA, "b.docx", data, "application/octet-stream")
    assert r.status_code == 409 and r.json()["existing_document_id"] == first["document_id"]


def test_bad_uploads_are_rejected(client):
    assert upload(client, HA, "virus.exe", b"MZ", "application/octet-stream").status_code == 422
    assert upload(client, HA, "fake.pdf", b"not a pdf", "application/pdf").status_code == 422
    assert client.post("/api/v1/documents", headers=HA).status_code == 422          # no file at all


def test_oversized_upload_is_rejected():
    c = make_client(max_upload_mb=1)
    r = upload(c, HA, "big.txt", b"a" * (2 * 1024 * 1024), "text/plain")
    assert r.status_code == 422 and "too large" in r.json()["detail"]


def test_search_and_ask_with_citations(client):
    upload(client, HA)
    s = client.post("/api/v1/search", headers=HA, json={"query": "how many days to pay invoices"}).json()
    assert s["sufficient"] and s["hits"][0]["page"] >= 1
    a = client.post("/api/v1/ask", headers=HA, json={"question": "how many days to pay invoices"}).json()
    assert a["found"] and a["mode"] == "extractive" and "45 days" in a["answer"] and a["citations"][0]["page"] == 2
    miss = client.post("/api/v1/ask", headers=HB, json={"question": "how many days to pay invoices"}).json()
    assert miss["found"] is False and miss["citations"] == []                       # beta has no documents


def test_validation_errors(client):
    assert client.post("/api/v1/ask", headers=HA, json={"question": ""}).status_code == 422
    assert client.post("/api/v1/ask", headers=HA, json={"question": "x" * 3000}).status_code == 422
    assert client.post("/api/v1/search", headers=HA, json={"query": "ok", "top_k": 500}).status_code == 422
    assert client.post("/api/v1/ask", headers=HA, json={"question": "hi", "history": [{"role": "system", "content": "x"}]}).status_code == 422


def test_stream_endpoint_emits_status_tokens_final(client):
    upload(client, HA)
    r = client.post("/api/v1/ask/stream", headers=HA, json={"question": "how many days to pay invoices"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[0]["type"] == "status" and events[-1]["type"] == "final" and events[-1]["data"]["found"]
    assert client.post("/api/v1/ask/stream", headers=HA, json={"question": "  "}).status_code in (422,)


def test_rate_limit_returns_429_with_retry_after():
    c = make_client(rate_limit_per_minute=3)
    codes = [c.get("/api/v1/documents", headers=HA).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]
    r = c.get("/api/v1/documents", headers=HA)
    assert int(r.headers["retry-after"]) >= 1
    assert c.get("/api/v1/documents", headers=HB).status_code == 200                # other workspace unaffected


def test_repeated_wrong_keys_get_throttled(client):
    codes = [client.get("/api/v1/documents", headers={"X-API-Key": f"wrong-{i}-0123456789"}).status_code for i in range(12)]
    assert codes[0] == 401 and codes[-1] == 429


def test_cors_allows_only_configured_origin(client):
    ok = client.options("/api/v1/documents", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
    bad = client.options("/api/v1/documents", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "access-control-allow-origin" not in bad.headers


def test_status_endpoint(client):
    upload(client, HA)
    st = client.get("/api/v1/status", headers=HA).json()
    assert st["workspace"] == "acme" and st["indexed_documents"] == 1 and st["answer_mode"] == "extractive"


def test_openapi_docs_are_served(client):
    assert client.get("/openapi.json").status_code == 200

def test_report_endpoint_returns_document_report(client):
    uploaded = upload(client, HA)
    assert uploaded.status_code == 201

    document_id = uploaded.json()["document_id"]

    response = client.post(
        "/api/v1/reports",
        headers=HA,
        json={
            "kind": "document",
            "document_ids": [document_id],
            "format": "json",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert "attachment;" in response.headers["content-disposition"]

    report = response.json()
    assert report["kind"] == "document"
    assert report["document_ids"] == [document_id]
    assert report["title"].startswith("Document report:")
    assert report["sections"]


@pytest.fixture(params=["memory", "sqlite"])
def phase12_client(request, tmp_path):
    """Run persistence API tests against memory and SQLite stores."""
    if request.param == "memory":
        return make_client()

    pytest.importorskip("sqlalchemy")
    database_url = f"sqlite:///{tmp_path / 'phase12_api.db'}"
    return make_client(database_url=database_url)


def test_phase12_history_endpoints(phase12_client):
    c = phase12_client
    assert upload(c, HA).status_code == 201
    assert c.get("/api/v1/history", headers=HA).json() == []

    questions = [
        "How many days to pay an invoice?",
        "What are the payment terms?",
    ]
    for question in questions:
        response = c.post(
            "/api/v1/ask",
            headers=HA,
            json={"question": question},
        )
        assert response.status_code == 200

    rows = c.get("/api/v1/history", headers=HA).json()
    assert len(rows) == 2
    assert {row["question"] for row in rows} == set(questions)
    assert all(row["entry_id"] for row in rows)

    # History must remain isolated by workspace.
    assert c.get("/api/v1/history", headers=HB).json() == []

    # Pagination and clearing.
    assert len(c.get(
        "/api/v1/history?limit=1&offset=0",
        headers=HA,
    ).json()) == 1

    cleared = c.delete("/api/v1/history", headers=HA)
    assert cleared.status_code == 200
    assert cleared.json() == {"deleted": 2}
    assert c.get("/api/v1/history", headers=HA).json() == []


def test_phase12_saved_reports_roundtrip(phase12_client):
    c = phase12_client
    uploaded = upload(c, HA)
    assert uploaded.status_code == 201
    document_id = uploaded.json()["document_id"]

    # Reports are not saved unless explicitly requested.
    plain = c.post(
        "/api/v1/reports",
        headers=HA,
        json={
            "kind": "document",
            "document_ids": [document_id],
            "format": "md",
        },
    )
    assert plain.status_code == 200
    assert "x-report-id" not in plain.headers
    assert c.get("/api/v1/reports", headers=HA).json() == []

    # Save a report and retrieve its ID.
    saved = c.post(
        "/api/v1/reports",
        headers=HA,
        json={
            "kind": "document",
            "document_ids": [document_id],
            "format": "md",
            "save": True,
        },
    )
    assert saved.status_code == 200
    report_id = saved.headers["x-report-id"]

    listing = c.get("/api/v1/reports", headers=HA)
    assert listing.status_code == 200
    rows = listing.json()
    assert len(rows) == 1
    assert rows[0]["report_id"] == report_id
    assert rows[0]["kind"] == "document"
    assert rows[0]["sources"] >= 1

    # Retrieve the same saved report in another format.
    retrieved = c.get(
        f"/api/v1/reports/{report_id}?format=json",
        headers=HA,
    )
    assert retrieved.status_code == 200
    assert retrieved.headers["content-type"].startswith("application/json")
    assert retrieved.json()["document_ids"] == [document_id]

    # Another workspace cannot list, retrieve, or delete this report.
    assert c.get("/api/v1/reports", headers=HB).json() == []
    assert c.get(
        f"/api/v1/reports/{report_id}",
        headers=HB,
    ).status_code == 404
    assert c.delete(
        f"/api/v1/reports/{report_id}",
        headers=HB,
    ).status_code == 404

    # Delete using the owning workspace.
    deleted = c.delete(
        f"/api/v1/reports/{report_id}",
        headers=HA,
    )
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert c.get(
        f"/api/v1/reports/{report_id}",
        headers=HA,
    ).status_code == 404
