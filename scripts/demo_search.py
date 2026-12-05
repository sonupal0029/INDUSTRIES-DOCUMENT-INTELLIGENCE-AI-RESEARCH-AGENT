"""End-to-end Phase 3-6 demo: ingest -> chunk -> embed -> store in a vector database -> search.

Usage (project root):
    python scripts/demo_search.py                          # in-memory store, no Docker needed
    python scripts/demo_search.py --qdrant                 # Qdrant at http://localhost:6333
    python scripts/demo_search.py --qdrant http://host:6333
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import Settings  # noqa: E402
from app.core.errors import AppError  # noqa: E402
from app.document_processing.chunking import ChunkingConfig  # noqa: E402
from app.document_processing.registry import InMemoryDocumentRegistry  # noqa: E402
from app.document_processing.service import IngestionService  # noqa: E402
from app.embeddings.providers import HashingEmbedder  # noqa: E402
from app.services.indexing import IndexingService  # noqa: E402
from app.services.search import SemanticSearchService  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--qdrant", nargs="?", const="http://localhost:6333", default=None, help="use Qdrant (default URL given)")
args = ap.parse_args()

try:
    if args.qdrant:
        from app.vectorstore.qdrant_store import QdrantVectorStore

        store = QdrantVectorStore(args.qdrant, collection="demo_chunks")
        if not store.health():
            sys.exit(f"Cannot reach Qdrant at {args.qdrant}. Is the container running? (docker ps)")
        print(f"Vector store: Qdrant at {args.qdrant}")
    else:
        from app.vectorstore.memory_store import InMemoryVectorStore

        store = InMemoryVectorStore()
        print("Vector store: in-memory")

    embedder = HashingEmbedder(1024)
    registry = InMemoryDocumentRegistry()
    ingest = IngestionService(registry, Settings(ocr_enabled=False))
    indexer = IndexingService(store, embedder, ChunkingConfig("structure", 500, 80))
    search = SemanticSearchService(store, embedder)

    WS, OTHER = "workspace-A", "workspace-B"
    records = {}
    for path in sorted((ROOT / "data" / "sample_documents").glob("*")):
        if path.suffix.lower() not in {".pdf", ".docx", ".txt"} or "scanned" in path.name:
            continue
        rec = ingest.ingest(WS, path.name, path.read_bytes())
        n = indexer.index(rec, registry.get_extraction(WS, rec.document_id)) if not rec.error else 0
        records[path.name] = rec
        print(f"  indexed {path.name:28s} type={rec.doc_type or '-':10s} vectors={n}")
    print(f"Total vectors in {WS}: {store.count(WS)}\n")

    def show(title, **kw):
        query = kw.pop("query")
        print(f"[{title}] query={query!r} {kw or ''}")
        for r in search.search(query, kw.pop("ws", WS), **kw):
            print(f"   {r.rank}. score={r.score:.3f}  {r.document_name}  page {r.page}  [{r.section}]  {r.excerpt[:70]!r}")
        print()

    show("plain search", query="how many days to pay invoices")
    show("filter by document", query="how many days to pay invoices",
         document_ids=[records["vendor_agreement_2026.docx"].document_id])
    show("filter by type", query="total amount", doc_types=["invoice"])
    show("filter by page", query="agreement", page_min=2, page_max=2, document_ids=[records["vendor_agreement_2025.pdf"].document_id])
    show("other workspace (must be empty)", query="how many days to pay invoices", ws=OTHER)

    victim = records["leave_policy.txt"]
    before = store.count(WS)
    indexer.remove(victim)
    print(f"Deleted {victim.filename}: vectors {before} -> {store.count(WS)}")
    show("after delete", query="paid leave per year")
except AppError as exc:
    sys.exit(f"Error: {exc.message}")
