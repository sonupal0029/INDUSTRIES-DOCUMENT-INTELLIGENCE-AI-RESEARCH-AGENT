"""Shows how the three chunking strategies split a document, with real metadata.
Usage (project root):  python scripts/demo_chunking.py [file]   (default: the 2025 contract)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.document_processing.chunking import ChunkingConfig, chunk_document  # noqa: E402
from app.document_processing.registry import InMemoryDocumentRegistry  # noqa: E402
from app.document_processing.service import IngestionService  # noqa: E402

path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "sample_documents" / "vendor_agreement_2025.pdf"
service = IngestionService(InMemoryDocumentRegistry())
rec = service.ingest("demo", path.name, path.read_bytes())
doc = service.registry.get_extraction("demo", rec.document_id)
print(f"{path.name}: {doc.page_count} pages, {sum(len(p.text) for p in doc.pages)} characters")

for config in (ChunkingConfig("recursive", 220, 50), ChunkingConfig("token", 25, 5), ChunkingConfig("structure", 220, 50)):
    chunks = chunk_document(doc, document_id=rec.document_id, workspace_id="demo", document_name=path.name, config=config)
    print(f"\n--- {config.strategy}  size={config.size} overlap={config.overlap}  ->  {len(chunks)} chunks")
    for c in chunks:
        shown = c.text.replace("\n", " / ")
        print(f"  #{c.chunk_index} page {c.page_number} chars {c.char_start}-{c.char_end} words={c.token_count} "
              f"section={c.section!r}\n      {shown[:110]}{'...' if len(shown) > 110 else ''}")
