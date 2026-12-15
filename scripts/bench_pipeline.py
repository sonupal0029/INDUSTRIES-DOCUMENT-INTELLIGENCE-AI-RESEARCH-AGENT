"""Phase 14B: speed benchmark (ingest throughput, retrieval latency) on generated contracts. Numbers are for THIS machine only.

    python scripts/bench_pipeline.py --sizes 10 40
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.embeddings.providers import build_embedder  # noqa: E402
from app.evaluation.pipeline import WORKSPACE, eval_settings  # noqa: E402
from app.evaluation.runner import ingest_contracts, services_retriever  # noqa: E402
from app.evaluation.synthetic import make_synthetic  # noqa: E402
from app.services.container import build_services  # noqa: E402
from app.vectorstore.memory_store import InMemoryVectorStore  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", type=int, nargs="+", default=[10, 40])
a = ap.parse_args()
s = eval_settings()
print(f"embedder={s.embedding_provider} chunking={s.chunk_strategy}/{s.chunk_size}\n")
print("contracts | ingest s | docs/s | retrieve p50 ms | p95 ms")
for n in a.sizes:
    contracts, items = make_synthetic(n, 7)
    svc = build_services(s, store=InMemoryVectorStore(), embedder=build_embedder(s), use_llm_from_settings=False)
    t0 = time.perf_counter()
    corpus = ingest_contracts(svc, WORKSPACE, contracts)
    dt = time.perf_counter() - t0
    ret = services_retriever(svc, WORKSPACE, corpus)
    lat = []
    for it in items:
        t = time.perf_counter()
        ret(it, it.query("plain"), 10)
        lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    print(f"{n:9d} | {dt:8.2f} | {n / dt:6.1f} | {statistics.median(lat):15.2f} | {lat[int(len(lat) * .95) - 1]:6.2f}")
