"""Phase 15B: metrics, request log line, single-source version."""
import json
import logging
import re
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from app.main import VERSION  # noqa: E402
from app.observability import BUCKETS, Metrics  # noqa: E402
from app.version import __version__  # noqa: E402
from tests.test_api_http import HA, KEY_A, make_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def sample(text, name, **labels):
    """Value of one exposition line, e.g. sample(t, 'edi_http_requests_total', route='/health')."""
    for line in text.splitlines():
        if line.startswith(name + "{") and all(f'{k}="{v}"' in line for k, v in labels.items()):
            return float(line.rsplit(" ", 1)[1])
    return None


# ---------------------------------------------------------------- Metrics unit
def test_histogram_buckets_are_cumulative_and_consistent():
    m = Metrics("1.0")
    for s in (0.005, 0.2, 0.2, 40.0):
        m.observe("GET", "/x", 200, s)
    t = m.render()
    assert sample(t, "edi_http_request_duration_seconds_bucket", route="/x", le="0.01") == 1
    assert sample(t, "edi_http_request_duration_seconds_bucket", route="/x", le="0.25") == 3
    assert sample(t, "edi_http_request_duration_seconds_bucket", route="/x", le="30.0") == 3         # the 40 s request is only in +Inf
    assert sample(t, "edi_http_request_duration_seconds_bucket", route="/x", le="+Inf") == 4 == sample(t, "edi_http_request_duration_seconds_count", route="/x")
    assert sample(t, "edi_http_request_duration_seconds_sum", route="/x") == pytest.approx(40.405)
    counts = [sample(t, "edi_http_request_duration_seconds_bucket", route="/x", le=str(b)) for b in BUCKETS]
    assert counts == sorted(counts)


def test_label_values_are_escaped():
    m = Metrics('1"0')
    m.observe("GET", 'a"b\\c', 200, 0.1)
    t = m.render()
    assert 'version="1\\"0"' in t and 'route="a\\"b\\\\c"' in t


def test_metrics_are_thread_safe():
    import threading
    m = Metrics()
    ts = [threading.Thread(target=lambda: [m.observe("GET", "/t", 200, 0.01) for _ in range(500)]) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sample(m.render(), "edi_http_requests_total", route="/t") == 4000


# ---------------------------------------------------------------- through the real app
@pytest.fixture
def client():
    return make_client(metrics_enabled=True)


def test_metrics_endpoint_is_off_by_default():
    assert make_client().get("/metrics").status_code == 404


def test_requests_are_counted_by_route_template_not_by_real_path(client):
    for _ in range(3):
        client.get("/api/v1/documents", headers=HA)
    client.get("/api/v1/documents/does-not-exist-1", headers=HA)
    client.get("/api/v1/documents/does-not-exist-2", headers=HA)
    client.get("/health")
    t = client.get("/metrics").text
    assert sample(t, "edi_http_requests_total", route="/api/v1/documents", method="GET", status="200") == 3
    assert "does-not-exist" not in t                                                            # ids never become labels
    templated = [l for l in t.splitlines() if "{document_id}" in l and l.startswith("edi_http_requests_total")]
    assert templated and sample(t, "edi_http_requests_total", route="/api/v1/documents/{document_id}") == 2
    assert f'edi_build_info{{version="{__version__}"}} 1' in t


def test_unknown_urls_share_one_label_so_scanners_cannot_inflate_metrics(client):
    for i in range(20):
        client.get(f"/wp-admin/{i}.php")
    t = client.get("/metrics").text
    assert sample(t, "edi_http_requests_total", route="unmatched", status="404") == 20
    assert "wp-admin" not in t


def test_failed_authentication_is_visible_as_401s(client):
    client.get("/api/v1/documents", headers={"X-API-Key": "wrong-wrong-wrong-wrong"})
    assert sample(client.get("/metrics").text, "edi_http_requests_total", route="/api/v1/documents", status="401") == 1


# ---------------------------------------------------------------- request log
def test_request_log_line_has_the_essentials_and_no_secrets(client, caplog):
    caplog.set_level(logging.INFO, logger="app")
    client.get("/api/v1/documents?secret_query=hunter2", headers={**HA, "X-Request-ID": "req-123"})
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("request ")]
    assert len(lines) == 1
    line = lines[0]
    assert "id=req-123" in line and "method=GET" in line and "route=/api/v1/documents" in line and "status=200" in line and re.search(r"ms=\d+\.\d", line)
    assert "hunter2" not in line and KEY_A not in line and "secret_query" not in line


def test_health_and_metrics_requests_are_not_logged(client, caplog):
    caplog.set_level(logging.INFO, logger="app")
    client.get("/health")
    client.get("/metrics")
    assert [r for r in caplog.records if r.getMessage().startswith("request ")] == []


def test_errors_are_logged_with_the_status(client, caplog):
    caplog.set_level(logging.INFO, logger="app")
    client.get("/api/v1/documents", headers={"X-API-Key": "nope-nope-nope-nope-nope"})
    assert any("status=401" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------- version
def test_one_version_everywhere():
    assert VERSION == __version__
    assert json.loads((ROOT / "frontend" / "package.json").read_text())["version"] == __version__
    first = re.search(r"^## (\S+)", (ROOT / "CHANGELOG.md").read_text(), re.M).group(1)
    assert first == __version__, "CHANGELOG.md's newest entry must be the current version"
    assert make_client().get("/openapi.json").json()["info"]["version"] == __version__
