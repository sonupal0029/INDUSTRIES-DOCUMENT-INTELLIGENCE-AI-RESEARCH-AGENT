"""Contract for report and history stores: memory (runs everywhere) and SQL (needs SQLAlchemy)."""
from datetime import datetime, timedelta, timezone

import pytest

from app.db.memory import InMemoryHistoryStore, InMemoryReportStore
from app.db.ports import HistoryEntry
from app.reports.models import Block, Report, Section, SourceRef
from tests.db_support import fresh_sql, sql_backends


def report(title="Report", n_sources=2, at=None) -> Report:
    return Report(kind="document", title=title, generated_at=at or datetime.now(timezone.utc),
                  sections=[Section(heading="Facts", blocks=[Block(kind="paragraph", text="Ünïcödé ₹ text", refs=[1])])],
                  sources=[SourceRef(n=i + 1, document="a.pdf", page=i + 1, excerpt="x") for i in range(n_sources)], warnings=["w"])


def entry(q="q") -> HistoryEntry:
    return HistoryEntry(question=q, intent="qa", answer="a", found=True, mode="extractive",
                        citations=[{"document_name": "a.pdf", "page": 1, "label": "[1]"}], caveats=["c"])


@pytest.fixture(params=["memory"] + sql_backends())
def stores(request):
    if request.param == "memory":
        yield InMemoryReportStore(), InMemoryHistoryStore()
        return
    from app.db.sql import SqlHistoryStore, SqlReportStore
    engine, sf = fresh_sql(request.param)
    yield SqlReportStore(sf), SqlHistoryStore(sf)
    engine.dispose()


def test_report_roundtrip_and_summary(stores):
    reports, _ = stores
    r = report("Contract summary")
    rid = reports.save("w1", r)
    got = reports.get("w1", rid)
    assert got.model_dump(mode="json") == r.model_dump(mode="json")
    (s,) = reports.list("w1")
    assert (s.report_id, s.title, s.kind, s.sources) == (rid, "Contract summary", "document", 2)
    assert s.created_at.tzinfo is not None


def test_report_workspace_isolation_and_delete(stores):
    reports, _ = stores
    rid = reports.save("w1", report())
    assert reports.get("w2", rid) is None and reports.list("w2") == [] and reports.delete("w2", rid) is False
    assert reports.delete("w1", rid) is True and reports.get("w1", rid) is None and reports.delete("w1", rid) is False


def test_report_list_newest_first_and_limited(stores):
    reports, _ = stores
    now = datetime.now(timezone.utc)
    for i in range(4):
        reports.save("w1", report(f"r{i}", at=now + timedelta(minutes=i)))
    assert [s.title for s in reports.list("w1")] == ["r3", "r2", "r1", "r0"]
    assert [s.title for s in reports.list("w1", limit=2)] == ["r3", "r2"]


def test_history_roundtrip_order_pagination_clear(stores):
    _, history = stores
    for i in range(5):
        history.add("w1", entry(f"q{i}"))
    history.add("w2", entry("other"))
    rows = history.list("w1")
    assert [e.question for e in rows] == ["q4", "q3", "q2", "q1", "q0"]
    assert rows[0].citations == [{"document_name": "a.pdf", "page": 1, "label": "[1]"}] and rows[0].caveats == ["c"]
    assert rows[0].workspace_id == "w1" and rows[0].created_at.tzinfo is not None and rows[0].entry_id
    assert [e.question for e in history.list("w1", limit=2, offset=1)] == ["q3", "q2"]
    assert history.clear("w1") == 5 and history.list("w1") == [] and [e.question for e in history.list("w2")] == ["other"]
    assert history.clear("w1") == 0


def test_history_ids_are_unique(stores):
    _, history = stores
    ids = {history.add("w1", entry(f"q{i}")) for i in range(20)}
    assert len(ids) == 20
