"""Builds the SYNTHETIC invoice and contracts used by tests and the sample-data script."""
from __future__ import annotations

import io

INVOICE_HEADER = [
    "TAX INVOICE",
    "From: ABC Technologies",
    "Invoice No: INV-1001",
    "Invoice Date: 15 January 2026",
    "Due Date: 14 February 2026",
    "Bill To: Northwind Ltd",
    "Currency: INR",
]
INVOICE_ROWS = [["Description", "Qty", "Unit Price", "Amount"],
                ["Support plan", "2", "20,000.00", "40,000.00"],
                ["Setup fee", "1", "10,000.00", "10,000.00"]]
INVOICE_FOOTER = [
    "Subtotal: 50,000.00",
    "Tax (18%): 9,000.00",
    "Total: 59,000.00",
    "Payment Status: Unpaid",
    "Contact: accounts@abctech.example +91 98765 43210",
]


def make_invoice_pdf(header=INVOICE_HEADER, rows=INVOICE_ROWS, footer=INVOICE_FOOTER) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    story = [Paragraph(line, styles["Normal"]) for line in header] + [Spacer(1, 12)]
    table = Table(rows)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.8, colors.black)]))
    story += [table, Spacer(1, 12)] + [Paragraph(line, styles["Normal"]) for line in footer]
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4).build(story)
    return buf.getvalue()


CONTRACT_2025 = [
    "VENDOR AGREEMENT\nThis Agreement is made between ABC Technologies and Northwind Ltd.\nEffective Date: 1 January 2025.\n"
    "The initial term of this Agreement is for a period of one (1) year.\nExpiration Date: 31 December 2025.",
    "Payment Terms\nNorthwind Ltd shall pay all invoices within 45 days of receipt.\n"
    "Termination\nEither party may terminate this Agreement with 60 days written notice.\n"
    "Renewal\nThis Agreement renews automatically for successive one-year terms unless either party gives notice.\n"
    "Obligations\nABC Technologies shall deliver the services described in Schedule A.",
]
CONTRACT_2026 = [
    "This Agreement is made between ABC Technologies and Northwind Ltd. Effective Date: 1 January 2026.",
    "Northwind Ltd shall pay all invoices within 30 days of receipt.",
    "Either party may terminate this Agreement with 90 days written notice.",
    "ABC Technologies shall deliver the services described in Schedule A.",
]
