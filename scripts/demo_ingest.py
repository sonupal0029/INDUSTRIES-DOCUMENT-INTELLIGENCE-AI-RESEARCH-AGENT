"""Runs the ingestion service on every file in a folder and prints what was extracted.
Usage (project root):  python scripts/demo_ingest.py [folder]
"""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.errors import AppError  # noqa: E402
from app.document_processing.registry import InMemoryDocumentRegistry  # noqa: E402
from app.document_processing.service import IngestionService  # noqa: E402

logging.basicConfig(level=logging.WARNING)
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "sample_documents"
service = IngestionService(InMemoryDocumentRegistry())

for path in sorted(p for p in folder.iterdir() if p.is_file()):
    try:
        rec = service.ingest("demo-workspace", path.name, path.read_bytes())
    except AppError as exc:
        print(f"\n=== {path.name}\n  REJECTED: {exc.message}")
        continue
    print(f"\n=== {rec.filename}  [{rec.status.value}]  type={rec.file_type}  pages={rec.page_count}  "
          f"size={rec.size_bytes}B  sha256={rec.sha256[:12]}...")
    if rec.error:
        print(f"  ERROR: {rec.error}")
        continue
    m = rec.metadata
    print(f"  words={m['word_count']} tables={m['table_count']} ocr_pages={m['ocr_pages']} "
          f"extractor={m.get('extractor', '-')}")
    for page in service.registry.get_extraction("demo-workspace", rec.document_id).pages[:2]:
        preview = page.text[:160].replace("\n", " / ")
        print(f"  page {page.page_number}: {preview}")
