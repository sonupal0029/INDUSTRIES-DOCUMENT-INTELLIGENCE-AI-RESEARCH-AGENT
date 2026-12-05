"""Compares embedding models on the sample documents.

Usage (project root):
    python scripts/compare_embeddings.py                              # hashing model only
    python scripts/compare_embeddings.py sentence-transformers/all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5
Models after the first argument are downloaded from Hugging Face on first use
(needs: pip install -r backend/requirements-embeddings.txt).
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.errors import AppError  # noqa: E402
from app.document_processing.chunking import ChunkingConfig, chunk_document  # noqa: E402
from app.document_processing.registry import InMemoryDocumentRegistry  # noqa: E402
from app.document_processing.service import IngestionService  # noqa: E402
from app.embeddings.providers import HashingEmbedder, SentenceTransformerEmbedder  # noqa: E402
from app.embeddings.service import chunks_exceeding, embed_chunks, top_k  # noqa: E402

# Each query says which text SHOULD be found, so you can judge the result yourself.
QUERIES = [
    ("How many days do they have to pay invoices?", "payment clause (45 / 30 days)"),
    ("cancel the contract", "termination clause (note: the word 'cancel' never appears)"),
    ("Who is the customer on invoice INV-1001?", "invoice: Bill To Northwind Ltd"),
    ("how much annual leave do staff get", "leave policy (18 days) - 'staff'/'annual' not in text"),
]

folder = ROOT / "data" / "sample_documents"
service = IngestionService(InMemoryDocumentRegistry())
chunks = []
for path in sorted(folder.glob("*")):
    if path.suffix.lower() in {".pdf", ".docx", ".txt"} and "scanned" not in path.name:
        rec = service.ingest("demo", path.name, path.read_bytes())
        if rec.error:
            continue
        doc = service.registry.get_extraction("demo", rec.document_id)
        chunks += chunk_document(doc, document_id=rec.document_id, workspace_id="demo", document_name=path.name,
                                 config=ChunkingConfig("structure", 500, 80))
print(f"{len(chunks)} chunks from {len({c.document_id for c in chunks})} documents\n")

embedders = [HashingEmbedder(1024)]
for name in sys.argv[1:]:
    try:
        embedders.append(SentenceTransformerEmbedder(name))
    except AppError as exc:
        print(f"[skipped] {name}: {exc.message}\n")

for emb in embedders:
    t0 = time.perf_counter()
    matrix = embed_chunks(chunks, emb)
    secs = time.perf_counter() - t0
    print(f"=== {emb.name}   dimension={emb.dim}   max_tokens={emb.max_tokens}   "
          f"embedded {len(chunks)} chunks in {secs:.2f}s")
    too_long = chunks_exceeding(chunks, emb)
    if too_long:
        print(f"    WARNING: {len(too_long)} chunk(s) longer than the model limit (text past the limit is ignored)")
    for query, expected in QUERIES:
        print(f"  Q: {query}\n     expected: {expected}")
        for idx, score in top_k(emb.embed_query(query), matrix, 2):
            c = chunks[idx]
            print(f"     {score:.3f}  {c.document_name} p{c.page_number} [{c.section}] {c.text[:70]!r}")
    print()
