"""Phase 7 demo: ask questions about the sample documents with the advanced RAG pipeline.

Usage (project root):
    python scripts/demo_rag.py                       # no LLM: extractive mode (clearly labelled)
    python scripts/demo_rag.py --llm                 # uses LLM_PROVIDER / LLM_MODEL / LLM_API_KEY from .env
    python scripts/demo_rag.py --ask "your question"
"""
import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import Settings, get_settings  # noqa: E402
from app.core.errors import AppError  # noqa: E402
from app.document_processing.chunking import ChunkingConfig  # noqa: E402
from app.document_processing.registry import InMemoryDocumentRegistry  # noqa: E402
from app.document_processing.service import IngestionService  # noqa: E402
from app.embeddings.providers import HashingEmbedder  # noqa: E402
from app.llm.providers import build_llm  # noqa: E402
from app.rag.bm25 import BM25Index  # noqa: E402
from app.rag.pipeline import RagPipeline  # noqa: E402
from app.rag.retriever import HybridRetriever  # noqa: E402
from app.services.indexing import IndexingService  # noqa: E402
from app.vectorstore.memory_store import InMemoryVectorStore  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--llm", action="store_true", help="use the LLM configured in .env")
ap.add_argument("--ask", default=None)
args = ap.parse_args()

QUESTIONS = ["How many days do we have to pay invoices?", "How can the contract be cancelled?",
             "What is the capital of France?", "What is the total on invoice INV-1001?"]
WS = "demo"


async def main():
    settings = get_settings()
    llm = build_llm(settings) if args.llm else None
    if args.llm and llm is None:
        sys.exit("--llm needs LLM_PROVIDER, LLM_MODEL (and LLM_API_KEY) in .env. See env_additions_phase7.txt.")
    store, embedder, keyword = InMemoryVectorStore(), HashingEmbedder(1024), BM25Index()
    registry = InMemoryDocumentRegistry()
    ingest = IngestionService(registry, Settings(ocr_enabled=False))
    indexer = IndexingService(store, embedder, ChunkingConfig("structure", 500, 80), keyword)
    known = {}
    for path in sorted((ROOT / "data" / "sample_documents").glob("*")):
        if path.suffix.lower() not in {".pdf", ".docx", ".txt"} or "scanned" in path.name:
            continue
        rec = ingest.ingest(WS, path.name, path.read_bytes())
        if not rec.error:
            indexer.index(rec, registry.get_extraction(WS, rec.document_id))
            known[rec.document_id] = rec.filename
    pipeline = RagPipeline(
        HybridRetriever(store, embedder, keyword, min_coverage=settings.min_retrieval_coverage),
        llm,
        top_k=settings.retrieval_top_k,
        token_budget=settings.context_token_budget,
    )
    print(f"Mode: {'LLM ' + llm.model if llm else 'extractive (no LLM configured)'}\n")
    for q in ([args.ask] if args.ask else QUESTIONS):
        a = await pipeline.answer(q, WS, known_documents=known)
        print(f"Q: {q}\nA: {a.answer}")
        for c in a.citations:
            print(f"   [{c.label}] {c.document_name} p.{c.page} ({c.section}) {c.excerpt[:60]!r}")
        v = a.verification
        print(f"   found={a.found} confidence={a.confidence:.2f}" + (f" supported={v.supported_ratio:.2f}" if v else "") +
              (f" warnings={a.warnings}" if a.warnings else "") + "\n")


try:
    asyncio.run(main())
except AppError as exc:
    sys.exit(f"Error: {exc.message}")
