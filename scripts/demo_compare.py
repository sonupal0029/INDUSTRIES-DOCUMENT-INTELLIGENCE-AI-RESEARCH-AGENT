"""Phase 10 demo: compare two documents and print every change with the page of BOTH sides.

    python scripts/demo_compare.py                                   # 2025 vs 2026 vendor agreement
    python scripts/demo_compare.py --a my_old.pdf --b my_new.pdf     # your own files (.pdf .docx .txt)
    python scripts/demo_compare.py --all                             # also show unchanged clauses
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import Settings  # noqa: E402
from app.core.errors import AppError  # noqa: E402
from app.embeddings.providers import HashingEmbedder  # noqa: E402
from app.services.container import build_services  # noqa: E402
from app.vectorstore.memory_store import InMemoryVectorStore  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--a", default=str(ROOT / "data" / "sample_documents" / "vendor_agreement_2025.pdf"), help="the earlier document (before)")
ap.add_argument("--b", default=str(ROOT / "data" / "sample_documents" / "vendor_agreement_2026.docx"), help="the later document (after)")
ap.add_argument("--all", action="store_true", help="include unchanged clauses and fields")
args = ap.parse_args()

try:
    svc = build_services(Settings(ocr_enabled=False), store=InMemoryVectorStore(), embedder=HashingEmbedder(1024), use_llm_from_settings=False)
    ids = [svc.upload("demo", Path(p).name, Path(p).read_bytes()) for p in (args.a, args.b)]
    for rec in ids:
        if rec.error:
            sys.exit(f"Could not read {rec.filename}: {rec.error}")
    r = svc.compare("demo", ids[0].document_id, ids[1].document_id, include_unchanged=args.all)
except (AppError, OSError) as exc:
    sys.exit(f"Error: {getattr(exc, 'message', exc)}")

s = r.summary
print(f"A = {r.a.filename} ({r.a.clauses} clauses)   B = {r.b.filename} ({r.b.clauses} clauses)")
print(f"unchanged={s.unchanged}  modified={s.modified}  only in A (removed)={s.removed}  only in B (added)={s.added}  high priority={s.high_priority}\n")
for c in r.changes:
    where = " -> ".join(x for x in (f"A p.{c.a.page}" if c.a else None, f"B p.{c.b.page}" if c.b else None) if x)
    print(f"[{c.priority.upper():6}] {c.kind:9} {c.headline}   ({where})")
    for d in c.diff:
        print(f"           {d.op}: {d.old!r} -> {d.new!r}")
print("\nKey terms:")
for f in r.field_changes:
    print(f"  {f.field:22} {f.status:9} {f.before!r} -> {f.after!r}  (A p.{f.page_a}, B p.{f.page_b})")
for w in r.warnings:
    print(f"\nwarning: {w}")
