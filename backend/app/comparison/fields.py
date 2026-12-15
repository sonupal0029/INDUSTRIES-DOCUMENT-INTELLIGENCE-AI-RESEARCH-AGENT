"""Compare the STRUCTURED values that Phase 4 extracts (dates, parties, payment days, invoice totals, line items).

This is a second view next to the clause diff: it answers "which key terms differ?" in a fixed shape that a dashboard can show as a table.
Only contracts can be compared with contracts and invoices with invoices.
"""
from __future__ import annotations

from app.comparison.models import FieldChange
from app.extraction.schemas import DocumentAnalysis, ExtractedField

CONTRACT_SCALARS = ["effective_date", "expiration_date", "term"]
INVOICE_SCALARS = ["invoice_number", "vendor", "customer", "invoice_date", "due_date", "subtotal", "tax_amount", "total_amount", "currency", "payment_status"]


def _text(f: ExtractedField | None) -> str | None:
    return None if f is None or f.value is None else str(f.value)


def _change(field: str, before: str | None, after: str | None, fa: ExtractedField | None, fb: ExtractedField | None) -> FieldChange:
    status = "unchanged" if before == after else "added" if before is None else "removed" if after is None else "changed"
    return FieldChange(field=field, status=status, before=before, after=after, page_a=fa.page if fa else None, page_b=fb.page if fb else None,
                       evidence_a=fa.evidence if fa else None, evidence_b=fb.evidence if fb else None)


def _list(fields: list[ExtractedField], attr: str | None, suffix: str = "") -> tuple[str | None, ExtractedField | None]:
    """Summarise a list of extracted fields as one comparable string (e.g. all payment day-counts), plus the first item for page/evidence."""
    if not fields:
        return None, None
    vals = [str(f.attributes.get(attr)) + suffix if attr and f.attributes.get(attr) is not None else str(f.value) for f in fields]
    return "; ".join(sorted(vals)), fields[0]


def compare_fields(a: DocumentAnalysis, b: DocumentAnalysis) -> tuple[list[FieldChange], str | None]:
    """-> (changes incl. unchanged ones, warning or None)"""
    out: list[FieldChange] = []
    if a.contract and b.contract:
        ca, cb = a.contract, b.contract
        for name in CONTRACT_SCALARS:
            fa, fb = getattr(ca, name), getattr(cb, name)
            out.append(_change(name, _text(fa), _text(fb), fa, fb))
        pa, fpa = _list(ca.parties, None)
        pb, fpb = _list(cb.parties, None)
        out.append(_change("parties", pa, pb, fpa, fpb))
        for name, attr, suffix in [("payment_terms", "days", " days"), ("termination_clauses", "notice_days", " days notice"), ("renewal_clauses", None, "")]:
            va, fa = _list(getattr(ca, name), attr, suffix)
            vb, fb = _list(getattr(cb, name), attr, suffix)
            out.append(_change(name, va, vb, fa, fb))
        return out, None
    if a.invoice and b.invoice:
        ia, ib = a.invoice, b.invoice
        for name in INVOICE_SCALARS:
            fa, fb = getattr(ia, name), getattr(ib, name)
            out.append(_change(name, _text(fa), _text(fb), fa, fb))
        la = {i.description.strip().lower(): i for i in ia.line_items}
        lb = {i.description.strip().lower(): i for i in ib.line_items}
        for key in list(la) + [k for k in lb if k not in la]:
            fmt = lambda i: None if i is None else f"qty {i.quantity} x {i.unit_price} = {i.amount}"      # noqa: E731
            x, y = la.get(key), lb.get(key)
            out.append(FieldChange(field=f"line item: {key}", status="unchanged" if fmt(x) == fmt(y) else "added" if x is None else "removed" if y is None else "changed",
                                   before=fmt(x), after=fmt(y), page_a=x.page if x else None, page_b=y.page if y else None))
        return out, None
    ta = "contract" if a.contract else "invoice" if a.invoice else a.classification.label
    tb = "contract" if b.contract else "invoice" if b.invoice else b.classification.label
    return [], f"Key-term comparison needs two contracts or two invoices (these look like: {ta} and {tb}); only the clause comparison is shown."
