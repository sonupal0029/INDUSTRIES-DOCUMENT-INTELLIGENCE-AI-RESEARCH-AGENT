
"""Runs ingestion + Phase 4 analysis on every file in a folder and prints the results.
Usage (project root):  python scripts/demo_nlp.py [folder]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.errors import AppError  # noqa: E402
from app.document_processing.registry import InMemoryDocumentRegistry  # noqa: E402
from app.document_processing.service import IngestionService  # noqa: E402
from app.extraction.analysis import analyze_document  # noqa: E402
from app.extraction.keywords import most_similar_pairs  # noqa: E402


folder = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else ROOT / "data" / "sample_documents"
)

service = IngestionService(InMemoryDocumentRegistry())
names, texts = [], []

for path in sorted(p for p in folder.iterdir() if p.is_file()):
    try:
        rec = service.ingest("demo", path.name, path.read_bytes())
    except AppError as exc:
        print(f"\n=== {path.name}: REJECTED ({exc.message})")
        continue

    if rec.error:
        print(f"\n=== {path.name}: FAILED ({rec.error})")
        continue

    doc = service.registry.get_extraction("demo", rec.document_id)
    a = analyze_document(doc)

    names.append(path.name)
    texts.append(doc.full_text)

    print(
        f"\n=== {path.name}\n"
        f"  type: {a.classification.label} "
        f"(model probability {a.classification.confidence})"
    )

    print("  keywords:", ", ".join(k for k, _ in a.keywords[:6]))
    print(
        "  entities:",
        "; ".join(f"{e.label}:{e.text}" for e in a.entities[:8]),
    )

    if a.invoice:
        print(
            "  invoice JSON:\n"
            + json.dumps(
                a.invoice.model_dump(exclude_none=True),
                indent=2,
                default=str,
            )[:1800]
        )

    if a.contract:
        c = a.contract

        print(
            "  contract: parties =", [p.value for p in c.parties],
            "| effective =", c.effective_date and c.effective_date.value,
            "| expiry =", c.expiration_date and c.expiration_date.value,
        )

        print("  payment terms:")
        for i, p in enumerate(c.payment_terms, start=1):
            print(f"    [{i}] page {p.page}")
            print("        value:", p.value)
            print("        attributes:", p.attributes)

        print("  missing:", c.missing_fields)


if len(names) > 1:
    print("\nMost similar document pairs (TF-IDF cosine):")

    for a, b, s in most_similar_pairs(names, texts, 3):
        print(f"  {s:.3f}  {a}  <->  {b}")
