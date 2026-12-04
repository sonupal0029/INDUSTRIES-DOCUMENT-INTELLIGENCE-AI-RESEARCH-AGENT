"""Invoice information extraction (rule-based: labels, patterns, tables).

Every field records the page and the line it came from. A field that is not found is left
as None and listed in `missing_fields`; we never guess a value.
"""
from __future__ import annotations

import re
from collections import Counter

from app.document_processing.models import PageContent
from app.extraction.entities import CURRENCY_CODES, find_dates, find_money, parse_amount
from app.extraction.schemas import ExtractedField, InvoiceExtraction, LineItem

_SEP = r"\s*[:#\-]?\s*"


def _label(pattern: str) -> re.Pattern:
    # (?![A-Za-z]) stops "From" from matching the start of a word such as "Fromage"
    return re.compile(rf"^\s*(?:{pattern})(?![A-Za-z]){_SEP}(.*)$", re.IGNORECASE)


LABELS = {
    "invoice_number": _label(r"invoice\s*(?:no\.?|number|num|#|id)"),
    "invoice_date": _label(r"invoice\s*date|date\s*of\s*issue|issue\s*date"),
    "due_date": _label(r"due\s*date|payment\s*due(?:\s*date)?|due\s*on"),
    "vendor": _label(r"vendor|supplier|seller|billed\s*by|issued\s*by|from"),
    "customer": _label(r"bill(?:ed)?\s*to|customer|client|buyer|sold\s*to"),
    "subtotal": _label(r"sub\s*-?\s*total"),
    "tax": _label(r"(?:total\s*)?(?:tax|vat|gst|igst)(?:\s*\([^)]*\))?"),
    "total": _label(r"(?:grand\s*)?total(?:\s*(?:amount|due|payable))?|amount\s*due|balance\s*due"),
    "status": _label(r"payment\s*status|status"),
}
_STANDALONE_STATUS = re.compile(r"^\s*(PAID|UNPAID|OVERDUE|PARTIALLY PAID|PENDING)\s*$", re.IGNORECASE)
_ITEM_LINE = re.compile(r"^(?P<d>.+?)\s+(?P<q>\d+(?:\.\d+)?)\s+(?P<u>[\d,]+\.\d{2})\s+(?P<a>[\d,]+\.\d{2})$")


def _lines(pages: list[PageContent]):
    for p in pages:
        raw = p.text.split("\n")
        for i, line in enumerate(raw):
            if line.strip():
                nxt = next((l.strip() for l in raw[i + 1:i + 3] if l.strip()), "")
                yield p.page_number, line.strip(), nxt


def _find(pages, key: str, *, value_filter=None) -> ExtractedField | None:
    """First line that starts with the label. If the value is empty, use the next non-empty line."""
    rx = LABELS[key]
    for page, line, nxt in _lines(pages):
        m = rx.match(line)
        if not m:
            continue
        value = m.group(1).strip()
        evidence = line
        if not value and nxt and not any(r.match(nxt) for r in LABELS.values()):
            value, evidence = nxt, f"{line} / {nxt}"
        if not value or (value_filter and not value_filter(value)):
            continue
        return ExtractedField(value=value, confidence=0.9, page=page, evidence=evidence, method="label")
    return None


def _as_date(field: ExtractedField | None) -> ExtractedField | None:
    if field is None:
        return None
    dates = find_dates(str(field.value))
    if not dates:
        return None
    return field.model_copy(update={"value": dates[0][2]})


def _as_amount(field: ExtractedField | None) -> ExtractedField | None:
    if field is None:
        return None
    # take the LAST number on the line: "Tax (18%): 9,000.00" -> 9000.0, not 18
    nums = re.findall(r"\d[\d,]*(?:\.\d+)?", str(field.value))
    amount = parse_amount(nums[-1]) if nums else None
    return field.model_copy(update={"value": amount}) if amount is not None else None


def _detect_currency(pages: list[PageContent]) -> ExtractedField | None:
    counts: Counter[str] = Counter()
    first: dict[str, tuple[int, str]] = {}
    for p in pages:
        for s, e, _, cur in find_money(p.text):
            if cur:
                counts[cur] += 1
                first.setdefault(cur, (p.page_number, p.text[max(0, s - 20):e + 5].strip()))
        for m in re.finditer(r"(?:currency|amounts? in)\s*[:\-]?\s*(INR|USD|EUR|GBP|Rs\.?|₹|\$|€|£)", p.text, re.IGNORECASE):
            cur = CURRENCY_CODES.get(m.group(1).lower())
            if cur:
                return ExtractedField(value=cur, confidence=0.95, page=p.page_number, evidence=m.group(0), method="label")
    if not counts:
        return None
    cur, n = counts.most_common(1)[0]
    page, ev = first[cur]
    return ExtractedField(value=cur, confidence=min(0.9, 0.6 + 0.1 * n), page=page, evidence=ev, method="pattern")


def _line_items(pages: list[PageContent]) -> list[LineItem]:
    items: list[LineItem] = []
    for p in pages:  # 1) tables with a recognisable header row
        for table in p.tables:
            header_idx = next((i for i, row in enumerate(table)
                               if any(re.search(r"descr|item|service", c, re.I) for c in row)
                               and any(re.search(r"amount|total|price|rate", c, re.I) for c in row)), None)
            if header_idx is None:
                continue
            header = [c.lower() for c in table[header_idx]]

            def col(*names):
                return next((i for i, h in enumerate(header) if any(n in h for n in names)), None)

            d, q, u, a = col("descr", "item", "service"), col("qty", "quantity"), col("unit", "rate", "price"), col("amount", "total")
            for row in table[header_idx + 1:]:
                if d is None or d >= len(row) or not row[d].strip() or re.match(r"(sub)?total|tax|vat|gst", row[d].strip(), re.I):
                    continue
                num = lambda idx: parse_amount(row[idx]) if idx is not None and idx < len(row) else None
                items.append(LineItem(description=row[d].strip(), quantity=num(q), unit_price=num(u), amount=num(a),
                                      page=p.page_number, confidence=0.85))
    if items:
        return items
    for p in pages:  # 2) fallback: text lines shaped like "Description  qty  unit  amount"
        for line in p.text.split("\n"):
            m = _ITEM_LINE.match(line.strip())
            if m:
                items.append(LineItem(description=m["d"].strip(), quantity=float(m["q"]), unit_price=parse_amount(m["u"]),
                                      amount=parse_amount(m["a"]), page=p.page_number, confidence=0.6))
    return items


def extract_invoice(pages: list[PageContent]) -> InvoiceExtraction:
    result = InvoiceExtraction()
    result.invoice_number = _find(pages, "invoice_number")
    result.invoice_date = _as_date(_find(pages, "invoice_date", value_filter=lambda v: bool(find_dates(v))))
    result.due_date = _as_date(_find(pages, "due_date", value_filter=lambda v: bool(find_dates(v))))
    result.vendor = _find(pages, "vendor")
    result.customer = _find(pages, "customer")
    result.subtotal = _as_amount(_find(pages, "subtotal"))
    result.tax_amount = _as_amount(_find(pages, "tax", value_filter=lambda v: bool(re.search(r"\d", v))))
    result.total_amount = _as_amount(_find(pages, "total", value_filter=lambda v: bool(re.search(r"\d", v))))
    result.currency = _detect_currency(pages)

    status = _find(pages, "status", value_filter=lambda v: v.upper() in {"PAID", "UNPAID", "OVERDUE", "PENDING", "PARTIALLY PAID"})
    if status is None:  # a standalone stamp such as "PAID"
        for page, line, _ in _lines(pages):
            if _STANDALONE_STATUS.match(line):
                status = ExtractedField(value=line.strip().upper(), confidence=0.7, page=page, evidence=line, method="pattern")
                break
    if status:
        status.value = str(status.value).upper()
    result.payment_status = status

    if result.vendor is None and pages:  # weak fallback: first line of page 1 (never "INVOICE" itself)
        first = next((l.strip() for l in pages[0].text.split("\n") if l.strip()), "")
        looks_like_name = (first and len(first) < 80 and not re.search(r"\d", first)
                           and not re.search(r"\b(invoice|receipt|bill|total|date|no\.?|number)\b", first, re.I))
        if looks_like_name:
            result.vendor = ExtractedField(value=first, confidence=0.4, page=pages[0].page_number, evidence=first, method="heuristic")
            result.warnings.append("vendor was guessed from the first line (low confidence)")

    result.line_items = _line_items(pages)

    required = ["invoice_number", "vendor", "customer", "invoice_date", "due_date", "tax_amount", "total_amount", "currency"]
    result.missing_fields = [f for f in required if getattr(result, f) is None]
    if not result.line_items:
        result.missing_fields.append("line_items")

    # deterministic cross-checks (plain arithmetic, no AI)
    sub, tax, tot = (getattr(result, k).value if getattr(result, k) else None for k in ("subtotal", "tax_amount", "total_amount"))
    if None not in (sub, tax, tot) and abs(sub + tax - tot) > 0.01:
        result.warnings.append(f"subtotal + tax = {round(sub + tax, 2)} but total = {tot}")
    amounts = [i.amount for i in result.line_items if i.amount is not None]
    if sub is not None and amounts and abs(sum(amounts) - sub) > 0.01:
        result.warnings.append(f"line items add up to {round(sum(amounts), 2)} but subtotal = {sub}")
    if result.invoice_date and result.due_date and str(result.due_date.value) < str(result.invoice_date.value):
        result.warnings.append("due date is earlier than invoice date")
    return result
