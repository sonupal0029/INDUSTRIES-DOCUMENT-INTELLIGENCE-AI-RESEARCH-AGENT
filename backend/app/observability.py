"""Minimal metrics, no extra dependency. Text format compatible with Prometheus (https://prometheus.io/docs/instrumenting/exposition_formats/).

Labels are deliberately LOW-CARDINALITY: the route TEMPLATE (/api/v1/documents/{document_id}), never the real path, and never a user, workspace or key.
A label that holds ids would create a new time series per document and grow memory without bound."""
from __future__ import annotations

import threading
from collections import defaultdict

BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


def _esc(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class Metrics:
    def __init__(self, version: str = "unknown"):
        self.version = version
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._buckets: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0] * len(BUCKETS))
        self._sum: dict[tuple[str, str], float] = defaultdict(float)
        self._count: dict[tuple[str, str], int] = defaultdict(int)

    def observe(self, method: str, route: str, status: int, seconds: float) -> None:
        with self._lock:
            self._requests[(method, route, str(status))] += 1
            k = (method, route)
            for i, b in enumerate(BUCKETS):
                if seconds <= b:
                    self._buckets[k][i] += 1
            self._sum[k] += seconds
            self._count[k] += 1

    def render(self) -> str:
        with self._lock:
            out = ["# HELP edi_build_info Application version.", "# TYPE edi_build_info gauge", f'edi_build_info{{version="{_esc(self.version)}"}} 1',
                   "# HELP edi_http_requests_total HTTP requests by method, route template and status.", "# TYPE edi_http_requests_total counter"]
            for (m, r, s), n in sorted(self._requests.items()):
                out.append(f'edi_http_requests_total{{method="{m}",route="{_esc(r)}",status="{s}"}} {n}')
            out += ["# HELP edi_http_request_duration_seconds Request latency.", "# TYPE edi_http_request_duration_seconds histogram"]
            for (m, r) in sorted(self._count):
                lab = f'method="{m}",route="{_esc(r)}"'
                for b, n in zip(BUCKETS, self._buckets[(m, r)]):
                    out.append(f'edi_http_request_duration_seconds_bucket{{{lab},le="{b}"}} {n}')
                out.append(f'edi_http_request_duration_seconds_bucket{{{lab},le="+Inf"}} {self._count[(m, r)]}')
                out.append(f'edi_http_request_duration_seconds_sum{{{lab}}} {self._sum[(m, r)]:.6f}')
                out.append(f'edi_http_request_duration_seconds_count{{{lab}}} {self._count[(m, r)]}')
        return "\n".join(out) + "\n"
