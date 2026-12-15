"""Turn analysed documents / a comparison into a Report. Every fact has a page reference; nothing is generated from thin air.

Content rules:
 * values come from the Phase 4 extractors (with page + evidence) and the Phase 10 comparison engine;
 * a value that could not be found is LISTED as not found, never guessed;
 * the only generated prose is the optional LLM summary, which is verified sentence by sentence (see agents/summarizing.py).
"""
from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from datetime import datetime, timezone

from app.agents.summarizing import summarize_records
from app.document_processing.models import DocumentStatus
from app.extraction.schemas import DocumentAnalysis, ExtractedField
from app.reports.models import Block, Report, Section, SourceCollector, refs

MAX_DOCS = 5
LOW_CONFIDENCE = 0.6
INVOICE_FIELDS = ["invoice_number", "vendor", "customer", "invoice_date", "due_date", "subtotal", "tax_amount", "total_amount", "currency", "payment_status"]
CONTRACT_SCALARS = ["effective_date", "expiration_date", "term"]
CONTRACT_LISTS = ["parties", "payment_terms", "termination_clauses", "renewal_clauses", "obligations"]
ENTITY_LABELS = ["ORG", "PERSON", "DATE", "MONEY", "INVOICE_ID", "CONTRACT_ID", "EMAIL", "PHONE"]


def S(heading: str, blocks: list[Block]) -> Section:
    return Section(heading=heading, blocks=blocks)


def _title(name: str) -> str:
    return name.replace("_", " ")


def _label(field_name: str) -> str:
    return field_name.replace("_", " ").capitalize()


def _now(now: datetime | None) -> datetime:
    return now or datetime.now(timezone.utc)


def _field_row(sc: SourceCollector, doc: str, label: str, f: ExtractedField, extra: str = "") -> tuple[list[str], list[int]]:
    n = sc.add(doc, f.page, f.evidence or str(f.value))
    return [label, f"{f.value}{extra}", str(f.page or "-"), f"{f.confidence:.2f}"], refs(n)


def _key_facts(sc: SourceCollector, doc: str, a: DocumentAnalysis) -> list[Block]:
    rows, row_refs, missing, low = [], [], [], []
    if a.invoice:
        fields = [(n, getattr(a.invoice, n)) for n in INVOICE_FIELDS]
        lists = []
    elif a.contract:
        fields = [(n, getattr(a.contract, n)) for n in CONTRACT_SCALARS]
        lists = [(n, getattr(a.contract, n)) for n in CONTRACT_LISTS]
    else:
        return [Block(kind="note", text=f"Structured key facts are available for invoices and contracts; this document looks like '{a.classification.label}'.")]
    for name, f in fields:
        if f is None or f.value is None:
            missing.append(_label(name))
            continue
        r, rr = _field_row(sc, doc, _label(name), f)
        rows.append(r), row_refs.append(rr)
        if f.confidence < LOW_CONFIDENCE:
            low.append(_label(name))
    for name, items in lists:
        items = [f for f in items if f.value is not None]
        if not items:
            missing.append(_label(name))
        for f in items[:5]:
            r, rr = _field_row(sc, doc, _label(name), f)
            rows.append(r), row_refs.append(rr)
            if f.confidence < LOW_CONFIDENCE:
                low.append(_label(name))
    blocks = [Block(kind="table", headers=["Field", "Value", "Page", "Confidence"], rows=rows, row_refs=row_refs)] if rows else []
    if a.invoice and a.invoice.line_items:
        li = a.invoice.line_items
        lrefs = [refs(sc.add(doc, i.page, f"{i.description} {i.quantity} {i.unit_price} {i.amount}")) for i in li]
        blocks.append(Block(kind="table", headers=["Line item", "Qty", "Unit price", "Amount"],
                            rows=[[i.description, str(i.quantity), str(i.unit_price), str(i.amount)] for i in li], row_refs=lrefs))
    if missing:
        blocks.append(Block(kind="note", text="Not found in the document: " + ", ".join(missing) + "."))
    if low:
        blocks.append(Block(kind="note", text="Low-confidence values (please check against the page): " + ", ".join(sorted(set(low))) + "."))
    return blocks


def _entities(sc: SourceCollector, doc: str, a: DocumentAnalysis, per_label: int = 6) -> list[Block]:
    by = defaultdict(dict)                              # label -> text -> first entity
    for e in a.entities:
        by[e.label].setdefault(e.text, e)
    rows, row_refs = [], []
    for label in ENTITY_LABELS:
        for e in list(by.get(label, {}).values())[:per_label]:
            rows.append([label, e.text, str(e.page), f"{e.confidence:.2f}"])
            row_refs.append(refs(sc.add(doc, e.page, e.text)))
    return [Block(kind="table", headers=["Type", "Text", "Page", "Confidence"], rows=rows, row_refs=row_refs)] if rows else []


def _remap(text: str, label_to_n: dict[str, int | None]) -> tuple[str, list[int]]:
    """Replace the summary's own [S1] labels with report source numbers [n]."""
    used: list[int] = []

    def sub(m: re.Match) -> str:
        n = label_to_n.get(f"S{m.group(1)}")
        if n:
            used.append(n)
            return f"[{n}]"
        return ""

    return re.sub(r"\[S(\d+)\]", sub, text), sorted(set(used))


async def build_document_report(svc, workspace_id: str, document_ids: list[str], *, now: datetime | None = None) -> Report:
    from app.core.errors import ValidationFailure

    ids = list(dict.fromkeys(document_ids))
    if not ids:
        raise ValidationFailure("Choose at least one document for the report.")
    if len(ids) > MAX_DOCS:
        raise ValidationFailure(f"A report can cover at most {MAX_DOCS} documents.")
    records = [await asyncio.to_thread(svc.get_document, workspace_id, d) for d in ids]
    bad = [r.filename for r in records if r.status not in (DocumentStatus.INDEXED, DocumentStatus.EXTRACTED)]
    if bad:
        raise ValidationFailure("These documents have no readable text yet: " + ", ".join(bad))
    from app.extraction.analysis import analyze_document

    sc, sections, warnings = SourceCollector(), [], []
    if len(records) > 1:
        sections.append(S("Documents covered", [Block(kind="table", headers=["File", "Type", "Pages"],
                                                            rows=[[r.filename, r.doc_type or "-", str(r.page_count or "-")] for r in records])]))
    for r in records:
        extracted = svc.registry.get_extraction(workspace_id, r.document_id)
        a = await asyncio.to_thread(analyze_document, extracted)
        name, prefix = r.filename, (f"{_title(r.filename)}: " if len(records) > 1 else "")
        sections.append(S(f"{prefix}Overview", [Block(kind="table", headers=["Property", "Value"], rows=[
            ["File", r.filename], ["Type", f"{a.classification.label} (confidence {a.classification.confidence:.2f})"],
            ["Pages", str(extracted.page_count)], ["Size", f"{r.size_bytes:,} bytes"], ["Uploaded", r.uploaded_at.strftime("%Y-%m-%d %H:%M UTC")]])]))
        sections.append(S(f"{prefix}Key facts", _key_facts(sc, name, a)))
        ent = _entities(sc, name, a)
        if ent:
            sections.append(S(f"{prefix}Entities found", ent))
        if a.keywords:
            sections.append(S(f"{prefix}Frequent terms", [Block(kind="paragraph", text=", ".join(k for k, _ in a.keywords[:10]) + ".")]))
        summary = await summarize_records(svc, workspace_id, [r])
        if summary.found:
            label_to_n = {c["label"]: sc.add(c["document_name"], c["page"], c["excerpt"]) for c in summary.citations}
            text, used = _remap(summary.answer, label_to_n)
            sections.append(S(f"{prefix}Summary", [Block(kind="paragraph", text=text, refs=used)]
                                    + ([Block(kind="note", text=w) for w in summary.warnings])))
        quality = list(extracted.warnings) + [f"Page {p.page_number} was read with OCR; check it against the original." for p in extracted.pages if p.ocr_used]
        if any(getattr(p, "logical", False) for p in extracted.pages):
            quality.append("Page numbers are our own grouping of the text (this file type has no fixed pages).")
        if quality:
            sections.append(S(f"{prefix}Data quality", [Block(kind="bullets", items=quality)]))
        warnings += [f"{r.filename}: {w}" for w in a.invoice.warnings] if a.invoice else []
        warnings += [f"{r.filename}: {w}" for w in a.contract.warnings] if a.contract else []
    title = f"Document report: {_title(records[0].filename)}" if len(records) == 1 else f"Document report: {len(records)} documents"
    return Report(kind="document", title=title, generated_at=_now(now), sections=sections, sources=sc.sources, warnings=warnings, document_ids=ids)


def build_comparison_report(result, *, now: datetime | None = None, max_changes: int = 40) -> Report:
    """`result` is a ComparisonResult (Phase 10)."""
    sc, sections = SourceCollector(), []
    s = result.summary
    sections.append(S("Summary", [
        Block(kind="paragraph", text=(f"{result.a.filename} (A, before) was compared with {result.b.filename} (B, after). "
                                      f"{s.unchanged} clause(s) are unchanged, {s.modified} modified, {s.removed} exist only in A and {s.added} only in B. "
                                      f"{s.high_priority} change(s) are marked high priority for review."))]))
    if result.field_changes:
        rows, rr = [], []
        for f in result.field_changes:
            rows.append([_label(f.field), f.status, f.before or "-", f.after or "-", str(f.page_a or "-"), str(f.page_b or "-")])
            rr.append(refs(sc.add(result.a.filename, f.page_a, f.evidence_a or f.before), sc.add(result.b.filename, f.page_b, f.evidence_b or f.after)))
        sections.append(S("Key terms compared", [Block(kind="table", headers=["Term", "Status", "A (before)", "B (after)", "Page A", "Page B"], rows=rows, row_refs=rr)]))
    changes = [c for c in result.changes if c.kind != "unchanged"]
    for title, wanted in (("High-priority changes", "high"), ("Other changes", None)):
        group = [c for c in changes if (c.priority == "high") == (wanted == "high")][:max_changes]
        if not group:
            continue
        rows, rr = [], []
        for c in group:
            rows.append([c.priority, c.topic.replace("_", " "), c.headline, c.a.text if c.a else "-", c.b.text if c.b else "-",
                         f"{c.a.page if c.a else '-'} / {c.b.page if c.b else '-'}"])
            rr.append(refs(sc.add(result.a.filename, c.a.page, c.a.text) if c.a else None, sc.add(result.b.filename, c.b.page, c.b.text) if c.b else None))
        sections.append(S(title, [Block(kind="table", headers=["Priority", "Topic", "Change", "A (before)", "B (after)", "Page A / B"], rows=rows, row_refs=rr)]))
    if s.modified + s.added + s.removed == 0:
        sections.append(S("Result", [Block(kind="paragraph", text="No differences were found between the two documents.")]))
    hidden = len(changes) - sum(len(b.rows) for sec in sections if sec.heading in ("High-priority changes", "Other changes") for b in sec.blocks)
    notes = list(result.warnings) + ([f"{hidden} further change(s) are not shown in this report."] if hidden > 0 else [])
    notes.append("Priority tells you how urgently to look at a change. It does not say whether the change is good or bad, and wording changes that "
                 "reverse a meaning without a number or negation can be rated lower than they deserve.")
    sections.append(S("Notes", [Block(kind="bullets", items=notes)]))
    return Report(kind="comparison", title=f"Comparison report: {_title(result.a.filename)} vs {_title(result.b.filename)}", generated_at=_now(now),
                  sections=sections, sources=sc.sources, warnings=[], document_ids=[result.a.document_id, result.b.document_id])
