import io
import re
from datetime import datetime, timezone

import pdfplumber
import pytest

from app.core.config import Settings
from app.core.errors import NotFoundError, ValidationFailure
from app.embeddings.providers import HashingEmbedder
from app.reports import render as R
from app.reports.builder import MAX_DOCS, build_comparison_report, build_document_report
from app.reports.models import Block, Report, Section, SourceCollector
from app.services.container import build_services
from app.vectorstore.memory_store import InMemoryVectorStore
from tests.conftest import POLICY, run
from tests.helpers import make_docx, make_text_pdf
from tests.sample_builders import CONTRACT_2025, CONTRACT_2026, make_invoice_pdf
from tests.test_rag_citations_pipeline import FakeLLM

NOW = datetime(2026, 1, 2, 3, 4, tzinfo=timezone.utc)
HOSTILE = ["Notes", "Click <script>alert(1)</script> now & <b>bold</b> | pipe | cells.", "Price is 5 > 3 and \x07bell char stays out of files."]


def make(llm=None):
    s = build_services(Settings(ocr_enabled=False), store=InMemoryVectorStore(), embedder=HashingEmbedder(1024), llm=llm, use_llm_from_settings=False)
    ids = {}
    for ws, name, data in [("w1", "vendor_agreement_2025.pdf", make_text_pdf(CONTRACT_2025)),
                           ("w1", "vendor_agreement_2026.docx", make_docx(CONTRACT_2026, heading="Vendor Agreement 2026")),
                           ("w1", "invoice_INV-1001.pdf", make_invoice_pdf()), ("w1", "leave_policy.docx", make_docx(POLICY)),
                           ("w1", "hostile.txt", "\n".join(HOSTILE).encode()), ("w2", "other.docx", make_docx(["Secret", "Other company pays suppliers within 90 days."]))]:
        ids[name] = s.upload(ws, name, data).document_id
    return s, ids


@pytest.fixture(scope="module")
def env():
    return make()


def doc_report(env, *names):
    s, ids = env
    return run(build_document_report(s, "w1", [ids[n] for n in names], now=NOW))


def cmp_report(env):
    s, ids = env
    return build_comparison_report(s.compare("w1", ids["vendor_agreement_2025.pdf"], ids["vendor_agreement_2026.docx"]), now=NOW)


def tables(report):
    return [(sec.heading, b) for sec in report.sections for b in sec.blocks if b.kind == "table"]


def all_refs(report):
    out = set()
    for sec in report.sections:
        for b in sec.blocks:
            out |= set(b.refs) | {n for rr in b.row_refs for n in rr}
    return out


# ------------------------------------------------------------------ model
def test_source_collector_dedupes_and_ignores_empty():
    sc = SourceCollector()
    a = sc.add("a.pdf", 1, "Total: 59,000.00")
    assert sc.add("a.pdf", 1, "Total:  59,000.00") == a and sc.add("a.pdf", 2, "Total: 59,000.00") != a and sc.add("a.pdf", 1, "   ") is None
    assert [s.n for s in sc.sources] == [1, 2]


# ------------------------------------------------------------------ document report content
def test_invoice_report_facts_have_pages_and_real_evidence(env):
    r = doc_report(env, "invoice_INV-1001.pdf")
    facts = next(b for h, b in tables(r) if h == "Key facts" and b.headers[0] == "Field")
    row = next(x for x in facts.rows if x[0] == "Total amount")
    assert row[1:3] == ["59000.0", "1"]
    src = {s.n: s for s in r.sources}[facts.row_refs[facts.rows.index(row)][0]]
    assert (src.document, src.page, src.excerpt) == ("invoice_INV-1001.pdf", 1, "Total: 59,000.00")        # the exact words on the page
    items = next(b for _, b in tables(r) if b.headers[0] == "Line item")
    assert [x[0] for x in items.rows] == ["Support plan", "Setup fee"] and all(items.row_refs)
    assert r.title == "Document report: invoice INV-1001.pdf" and r.generated_at == NOW


def test_every_reference_resolves_and_every_fact_row_has_one(env):
    for names in (("invoice_INV-1001.pdf",), ("vendor_agreement_2025.pdf",), ("vendor_agreement_2026.docx", "leave_policy.docx")):
        r = doc_report(env, *names)
        numbers = {s.n for s in r.sources}
        assert numbers == set(range(1, len(numbers) + 1)) and all_refs(r) <= numbers
        for h, b in tables(r):
            if b.headers[0] in ("Field", "Line item"):
                assert len(b.row_refs) == len(b.rows) and all(b.row_refs)


def test_missing_values_are_listed_not_invented(env):
    r = doc_report(env, "vendor_agreement_2026.docx")
    notes = " ".join(b.text for sec in r.sections for b in sec.blocks if b.kind == "note")
    assert "Not found in the document:" in notes and "Expiration date" in notes and "Term" in notes
    facts = next(b for h, b in tables(r) if b.headers[0] == "Field")
    assert not any(row[0] == "Expiration date" for row in facts.rows)


def test_non_invoice_non_contract_gets_an_honest_note(env):
    r = doc_report(env, "leave_policy.docx")
    key = next(sec for sec in r.sections if sec.heading == "Key facts")
    assert key.blocks[0].kind == "note" and "invoices and contracts" in key.blocks[0].text


def test_multi_document_report_and_limits(env):
    r = doc_report(env, "invoice_INV-1001.pdf", "vendor_agreement_2025.pdf")
    assert r.title == "Document report: 2 documents" and r.sections[0].heading == "Documents covered"
    assert any(sec.heading.startswith("invoice INV-1001.pdf: ") for sec in r.sections)
    s, ids = env
    with pytest.raises(ValidationFailure):
        run(build_document_report(s, "w1", []))
    with pytest.raises(ValidationFailure, match=str(MAX_DOCS)):
        run(build_document_report(s, "w1", list(ids.values())[:MAX_DOCS] + ["x"]))


def test_report_cannot_use_another_workspaces_document(env):
    s, ids = env
    with pytest.raises(NotFoundError):
        run(build_document_report(s, "w2", [ids["invoice_INV-1001.pdf"]]))
    with pytest.raises(NotFoundError):
        run(s.build_report("w1", "document", [ids["other.docx"]]))


def test_extractive_summary_refs_point_to_real_pages(env):
    r = doc_report(env, "vendor_agreement_2025.pdf")
    summary = next(sec for sec in r.sections if sec.heading == "Summary")
    para = summary.blocks[0]
    assert "[S" not in para.text and set(re.findall(r"\[(\d+)\]", para.text)) == {str(n) for n in para.refs}
    assert {r.sources[n - 1].page for n in para.refs} == {1, 2}
    assert any("No LLM" in b.text for b in summary.blocks if b.kind == "note")


def test_llm_summary_is_verified_and_remapped():
    s, ids = make(FakeLLM("This Agreement is made between ABC Technologies and Northwind Ltd [S1]. The vendor pays a 10 percent penalty [S1]."))
    r = run(build_document_report(s, "w1", [ids["vendor_agreement_2026.docx"]], now=NOW))
    summary = next(sec for sec in r.sections if sec.heading == "Summary")
    text = summary.blocks[0].text
    assert "ABC Technologies" in text and "penalty" not in text and "[S" not in text and summary.blocks[0].refs
    assert any("removed 1" in b.text for b in summary.blocks if b.kind == "note")


# ------------------------------------------------------------------ comparison report
def test_comparison_report_content(env):
    r = cmp_report(env)
    heads = [sec.heading for sec in r.sections]
    assert heads == ["Summary", "Key terms compared", "High-priority changes", "Notes"]
    high = next(b for h, b in tables(r) if h == "High-priority changes")
    pay = next(row for row in high.rows if row[1] == "payment")
    assert pay[2] == "Payment: days 45 → 30" and pay[5] == "2 / 1" and "45 days" in pay[3] and "30 days" in pay[4]
    refs_of_pay = high.row_refs[high.rows.index(pay)]
    assert {r.sources[n - 1].document for n in refs_of_pay} == {"vendor_agreement_2025.pdf", "vendor_agreement_2026.docx"}
    notes = next(sec for sec in r.sections if sec.heading == "Notes").blocks[0].items
    assert any("does not say whether the change is good or bad" in n for n in notes)
    assert all_refs(r) <= {s.n for s in r.sources}


def test_comparison_report_when_nothing_differs():
    s = build_services(Settings(ocr_enabled=False), store=InMemoryVectorStore(), embedder=HashingEmbedder(1024), use_llm_from_settings=False)
    text = "Leave Policy\nEmployees receive 18 days of paid leave per year.\nLeave requests must be approved by the manager."
    a = s.upload("w", "old.txt", text.encode()).document_id
    b = s.upload("w", "new.docx", make_docx(text.split("\n"))).document_id
    r = run(s.build_report("w", "comparison", [a, b]))
    assert any(sec.heading == "Result" and "No differences" in sec.blocks[0].text for sec in r.sections)


def test_report_kind_validation(env):
    s, ids = env
    with pytest.raises(ValidationFailure):
        run(s.build_report("w1", "comparison", [ids["invoice_INV-1001.pdf"]]))
    with pytest.raises(ValidationFailure):
        run(s.build_report("w1", "poem", [ids["invoice_INV-1001.pdf"]]))


# ------------------------------------------------------------------ rendering: security
def hostile_report(env):
    return doc_report(env, "hostile.txt")


def test_html_escapes_document_text_and_forbids_scripts(env):
    h = R.render_html(hostile_report(env))
    assert "<script>alert(1)</script>" not in h and "&lt;script&gt;" in h and "<b>bold</b>" not in h
    assert "Content-Security-Policy" in h and "default-src 'none'" in h
    assert not re.search(r"(src|href)=[\"']https?://", h) and "\x07" not in h


def test_html_title_is_escaped():
    rep = Report(kind="document", title="<img src=x onerror=alert(1)>", generated_at=NOW, sections=[], sources=[])
    assert "<img" not in R.render_html(rep) and "&lt;img" in R.render_html(rep)


def test_markdown_escapes_html_and_pipes(env):
    md = R.render_markdown(hostile_report(env))
    assert "<script>" not in md and "&lt;script&gt;" in md and "\x07" not in md
    for line in md.splitlines():
        if line.startswith("| ") and "pipe" in line:
            assert "\\|" in line


def test_pdf_survives_markup_and_control_characters_and_shows_them_literally(env):
    data, warnings = R.render_pdf(hostile_report(env))
    assert data.startswith(b"%PDF")
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        text = "\n".join(p.extract_text() or "" for p in pdf.pages)
    assert "<script>alert(1)</script>" in text and "<b>bold</b>" in text      # shown as text, not interpreted
    assert "\x07" not in text


# ------------------------------------------------------------------ rendering: content and layout
def pdf_text(data):
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return "\n".join(p.extract_text() or "" for p in pdf.pages), len(pdf.pages)


def test_pdf_contains_the_report(env):
    data, _ = R.render_pdf(doc_report(env, "invoice_INV-1001.pdf"))
    text, pages = pdf_text(data)
    assert "Document report: invoice INV-1001.pdf" in text and "59000.0" in text and "Total: 59,000.00" in text
    assert "Sources" in text and "Check important facts against the cited pages" in text and pages >= 1


def test_all_formats_say_the_same_facts(env):
    rep = cmp_report(env)
    html_, md = R.render_html(rep), R.render_markdown(rep)
    pdf, _ = pdf_text(R.render_pdf(rep)[0])
    for needle in ("Payment: days 45 → 30", "Termination: days 60 → 90"):
        assert needle.replace("→", "→") in html_ and needle in md
    assert "Payment: days 45" in pdf and "vendor_agreement_2026.docx" in pdf
    assert len(re.findall(r'<li id="s\d+"', html_)) == len(rep.sources) == len(re.findall(r"^\d+\. \*\*", md, re.M))


def test_json_format_roundtrips(env):
    rep = cmp_report(env)
    out = R.render(rep, "json")
    assert out.media_type == "application/json" and Report.model_validate_json(out.content) == rep


def test_column_widths_never_split_a_word_and_fit_the_page():
    heads = ["Term", "Status", "A (before)", "B (after)"]
    rows = [["Renewal clauses", "removed", "This Agreement renews automatically for successive terms " * 3, "-"]]
    widths = R._col_widths(heads, rows, None, 480.0)
    assert abs(sum(widths) - 480.0) < 0.01 and all(w > 0 for w in widths)
    for w, col in zip(widths, zip(heads, *rows)):
        assert w >= max(len(word) for text in col for word in text.split()) * 5.4 + 11.9
    many = R._col_widths([f"column{i}" for i in range(14)], [["x" * 20] * 14], None, 480.0)
    assert abs(sum(many) - 480.0) < 0.01                                     # too many columns: shrink, never overflow


def test_unicode_text_in_pdf_when_a_unicode_font_exists():
    regular, _, unicode_font = R._register_font()
    if not unicode_font:
        pytest.skip("no Unicode TrueType font on this machine")
    rep = Report(kind="document", title="Unicode", generated_at=NOW, sources=[],
                 sections=[Section(heading="Prices", blocks=[Block(kind="paragraph", text="Total ₹59,000 – café – naïve – 日本")])])
    data, warnings = R.render_pdf(rep)
    text, _ = pdf_text(data)
    assert warnings == [] and "₹59,000" in text and "café" in text


def test_font_fallback_warns_instead_of_failing_silently(monkeypatch):
    monkeypatch.setattr(R, "_register_font", lambda: ("Helvetica", "Helvetica-Bold", False))
    rep = Report(kind="document", title="Fallback", generated_at=NOW, sources=[],
                 sections=[Section(heading="Prices", blocks=[Block(kind="paragraph", text="Total ₹59,000")])])
    data, warnings = R.render_pdf(rep)
    assert data.startswith(b"%PDF") and len(warnings) == 1 and "REPORT_FONT" in warnings[0]


def test_filename_and_format_dispatch():
    assert R.safe_filename("Comparison report: A vs B (2025)!", "pdf") == "comparison-report-a-vs-b-2025.pdf"
    assert R.safe_filename("../../etc/passwd\r\n", "html") == "etc-passwd.html" and R.safe_filename("日本", "md") == "report.md"
    with pytest.raises(ValidationFailure, match="Unknown report format"):
        R.render(Report(kind="document", title="t", generated_at=NOW, sections=[], sources=[]), "docx")
    assert R.render(Report(kind="document", title="t", generated_at=NOW, sections=[], sources=[]), "pdf").media_type == "application/pdf"


# ------------------------------------------------------------------ agent
def agent(env, q, **kw):
    return run(env[0].run_agent("w1", q, **kw))


def test_agent_builds_a_document_report(env):
    r = agent(env, "Generate a report on vendor_agreement_2025")
    assert r.intent == "report" and r.mode == "report" and r.found and [t["node"] for t in r.trace] == ["router", "report"]
    assert r.data["report_request"]["kind"] == "document" and len(r.data["report_request"]["document_ids"]) == 1
    assert r.data["report"]["title"] == "Document report: vendor agreement 2025.pdf" and "POST /api/v1/reports" in r.answer
    assert r.citations and all(c.page for c in r.citations)


def test_agent_builds_a_comparison_report_when_asked_to_compare(env):
    r = agent(env, "Create a comparison report for the 2025 and 2026 agreements")
    req = r.data["report_request"]
    assert req["kind"] == "comparison" and len(req["document_ids"]) == 2 and r.data["report"]["title"].startswith("Comparison report:")


def test_agent_asks_when_it_cannot_tell_what_to_report_on(env):
    assert agent(env, "Generate a report on vendor risk").mode == "needs_input"
    assert agent(env, "Create a comparison report for the leave policy").mode == "needs_input"


def test_agent_report_for_two_named_documents(env):
    r = agent(env, "Generate a report on invoice INV-1001 and the leave policy")
    assert r.found and len(r.data["report_request"]["document_ids"]) == 2


def test_renderers_strip_control_characters_directly():
    """Independent of what the extractor already removed: the renderers must cope with raw hostile text."""
    evil = "Bell\x07 and null\x00 and <script>x</script> & \x1b[31m escape"
    rep = Report(kind="document", title=evil, generated_at=NOW, sources=[],
                 sections=[Section(heading=evil, blocks=[Block(kind="paragraph", text=evil), Block(kind="bullets", items=[evil]),
                                                        Block(kind="table", headers=[evil], rows=[[evil]], row_refs=[[]])])])
    for fmt in ("html", "md", "pdf"):
        out = R.render(rep, fmt)
        raw = out.content if fmt != "pdf" else pdf_text(out.content)[0].encode()
        assert b"\x07" not in raw and b"\x00" not in raw and b"\x1b" not in raw, fmt
        if fmt != "pdf":
            assert b"<script>" not in raw, fmt


def test_markdown_table_cells_cannot_break_the_table():
    rep = Report(kind="document", title="t", generated_at=NOW, sources=[],
                 sections=[Section(heading="h", blocks=[Block(kind="table", headers=["Field", "Value"], rows=[["a|b", "line1\nline2 | x"]], row_refs=[[]])])])
    md = R.render_markdown(rep)
    row = next(line for line in md.splitlines() if line.startswith("| a"))
    assert row == "| a\\|b | line1 line2 \\| x |"
    assert len(re.split(r"(?<!\\)\|", row.strip("|"))) == 2                      # still exactly two columns
