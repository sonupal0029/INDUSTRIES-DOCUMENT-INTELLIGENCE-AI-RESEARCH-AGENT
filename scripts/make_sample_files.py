"""Creates small SYNTHETIC sample documents in data/sample_documents (not real business data).
Run from the project root:  python scripts/make_sample_files.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from tests.helpers import make_docx, make_scanned_pdf, make_text_pdf, make_xlsx  # noqa: E402
from tests.sample_builders import CONTRACT_2025, CONTRACT_2026, make_invoice_pdf  # noqa: E402

out = ROOT / "data" / "sample_documents"
out.mkdir(parents=True, exist_ok=True)

(out / "vendor_agreement_2025.pdf").write_bytes(make_text_pdf(CONTRACT_2025))
(out / "vendor_agreement_2026.docx").write_bytes(make_docx(CONTRACT_2026, heading="Vendor Agreement 2026"))
(out / "invoice_INV-1001.pdf").write_bytes(make_invoice_pdf())   # needs reportlab (in requirements.txt)
(out / "expenses.xlsx").write_bytes(make_xlsx({
    "Q1": [["item", "cost"], ["Laptops", "250000"], ["Licenses", "40000"]],
    "Q2": [["item", "cost"], ["Training", "30000"]]}))
(out / "sales.csv").write_text("region,revenue\nNorth,120000\nSouth,98000\n", encoding="utf-8")
(out / "leave_policy.txt").write_text(
    "Leave Policy\n\nEmployees receive 18 days of paid leave per year.\n\n"
    "Requests must be approved by the line manager.\n", encoding="utf-8")
(out / "scanned_receipt.pdf").write_bytes(make_scanned_pdf("RECEIPT TOTAL 1250"))
print(f"Created {len(list(out.iterdir()))} files in {out}")
