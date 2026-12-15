import time

import pytest

from app.agents.router import resolve_compare_targets
from app.comparison.aligner import align
from app.comparison.diffing import meaning_flags, normalize, priority, topic_of, value_changes, word_diff
from app.comparison.engine import compare_documents
from app.comparison.models import Clause
from app.comparison.segmenter import segment
from app.core.config import Settings
from app.core.errors import NotFoundError, ValidationFailure
from app.document_processing.models import ExtractedDocument, PageContent
from app.embeddings.providers import HashingEmbedder
from app.extraction.analysis import analyze_document
from app.services.container import build_services
from app.vectorstore.memory_store import InMemoryVectorStore
from tests.conftest import POLICY, run
from tests.helpers import make_docx, make_text_pdf
from tests.sample_builders import CONTRACT_2025, CONTRACT_2026, INVOICE_ROWS, make_invoice_pdf


def doc(*pages):
    return ExtractedDocument(pages=[PageContent(page_number=i + 1, text=t) for i, t in enumerate(pages)])


def cmp(a, b, **kw):
    return compare_documents(a, b, ("a", "A.pdf"), ("b", "B.pdf"), analyze_document(a), analyze_document(b), **kw)


def clauses(*texts):
    return [Clause(index=i, page=1, text=t) for i, t in enumerate(texts)]


# ------------------------------------------------------------------ segmenter
def test_headings_become_sections_and_carry_over_pages():
    cl, trunc = segment(doc("Payment Terms\nVendor shall pay all invoices within 30 days.", "Vendor shall also pay interest on late invoices.\nTermination\nEither party may terminate with notice."))
    assert not trunc and [(c.page, c.section) for c in cl] == [(1, "Payment Terms"), (2, "Payment Terms"), (2, "Termination")]
    assert all("Termination" != c.text for c in cl)                       # headings are labels, not clauses


def test_short_fragments_dropped_unless_they_carry_a_figure():
    cl, _ = segment(doc("Page one\nTotal: 59,000.00\nSee attached.\nVendor shall pay all invoices within 30 days."))
    assert [c.text for c in cl] == ["Total: 59,000.00", "Vendor shall pay all invoices within 30 days."]


def test_segment_truncates_at_the_limit():
    cl, trunc = segment(doc("\n".join(f"Clause number {i} says something specific." for i in range(10))), max_clauses=4)
    assert len(cl) == 4 and trunc


# ------------------------------------------------------------------ aligner
def test_identical_clauses_pair_in_any_order():
    a = clauses("The vendor shall deliver the services.", "The customer shall pay all fees promptly.")
    b = clauses("The customer shall pay all fees promptly.", "The vendor shall deliver the services.")
    assert [(i, j, s) for i, j, s in align(a, b)] == [(0, 1, 1.0), (1, 0, 1.0)]


def test_duplicate_sentences_pair_one_to_one():
    same = "The vendor shall deliver the services described in Schedule A."
    pairs = align(clauses(same, same), clauses(same))
    assert len(pairs) == 1                                                # the second copy has no partner: it is 'removed'


def test_similar_clause_is_paired_unrelated_is_not():
    a = clauses("Northwind Ltd shall pay all invoices within 45 days of receipt.", "Birds sing in the morning near the old oak tree.")
    b = clauses("Northwind Ltd shall pay all invoices within 30 days of receipt.", "The quarterly budget was approved by the finance committee.")
    pairs = align(a, b)
    assert [(i, j) for i, j, _ in pairs] == [(0, 0)] and 0.5 < pairs[0][2] < 1.0


def test_negated_clause_still_pairs_with_its_original():
    pairs = align(clauses("Vendor shall pay invoices within 30 days."), clauses("Vendor shall not pay invoices within 30 days."))
    assert len(pairs) == 1 and pairs[0][2] > 0.9


def test_empty_sides():
    assert align([], clauses("Some clause with enough words here.")) == []
    assert align(clauses("Some clause with enough words here."), []) == []
    assert align(clauses("the of and to"), clauses("is it by on")) == []  # nothing usable: no crash


# ------------------------------------------------------------------ diffing
def test_value_changes_numbers_units_and_dates():
    assert [(v.kind, v.unit, v.before, v.after) for v in value_changes("pay within 45 days of receipt", "pay within 30 days of receipt")] == [("number", "days", "45", "30")]
    assert [(v.kind, v.before, v.after) for v in value_changes("Effective Date: 1 January 2025.", "Effective Date: 1 January 2026.")] == [("date", "2025-01-01", "2026-01-01")]
    assert value_changes("Fee is 20,000.00 per year", "Fee is 25,000.00 per year")[0].after == "25000.00"
    assert [v.unit for v in value_changes("late fee of 5 % per month", "late fee of 8 % per month")] == ["%"]
    assert value_changes("pay within 45 days", "pay within 45 days") == []


def test_dates_are_not_double_counted_as_numbers():
    ch = value_changes("Effective Date: 1 January 2025.", "Effective Date: 1 January 2026.")
    assert len(ch) == 1 and ch[0].kind == "date"


def test_word_diff_ops():
    ops = word_diff("Either party may terminate with 60 days written notice.", "Either party may terminate with 90 days written notice.")
    assert [(o.op, o.old, o.new) for o in ops] == [("replace", "60", "90")]
    assert [(o.op, o.old, o.new) for o in word_diff("Pay fees.", "Pay all fees.")] == [("insert", "", "all")]


def test_meaning_flags():
    assert meaning_flags("Vendor shall pay.", "Vendor shall not pay.") == ["negation_changed"]
    assert meaning_flags("Vendor shall pay.", "Vendor may pay.") == ["obligation_strength_changed"]
    assert meaning_flags("Vendor shall pay.", "Vendor must pay.") == []


def test_topics_and_priority_rules():
    assert topic_of("Northwind Ltd shall pay all invoices within 45 days of receipt.") == "payment"
    assert topic_of("Either party may terminate this Agreement with 60 days written notice.") == "termination"
    assert topic_of("Birds sing near the tree.") == "other"
    assert priority("modified", "other", 0.8, [object()], []) == "high"
    assert priority("removed", "payment", None, [], []) == "high" and priority("removed", "other", None, [], []) == "medium"
    assert priority("modified", "other", 0.95, [], []) == "low" and priority("modified", "other", 0.75, [], []) == "medium"


def test_normalize_ignores_case_and_punctuation():
    assert normalize("# The Vendor shall PAY, promptly.") == normalize("the vendor shall pay promptly")


# ------------------------------------------------------------------ engine (documents built from text)
def test_identical_documents_have_no_changes():
    d = doc("Vendor shall pay all invoices within 30 days.\nEither party may terminate with 60 days notice.")
    r = cmp(d, d)
    assert r.changes == [] and r.summary.unchanged == 2 and r.summary.unchanged_share_of_a == 1.0 and r.summary.high_priority == 0


def test_reordered_clauses_are_not_changes():
    lines = ["The vendor shall deliver the services described in Schedule A.", "The customer shall pay all fees within 30 days.", "Either party may terminate with 60 days notice."]
    r = cmp(doc("\n".join(lines)), doc("\n".join(reversed(lines))))
    assert r.changes == [] and r.summary.unchanged == 3


def test_negation_flip_is_high_priority_with_no_number_change():
    r = cmp(doc("Vendor shall pay invoices within 30 days."), doc("Vendor shall not pay invoices within 30 days."))
    c = r.changes[0]
    assert (c.kind, c.priority, c.flags, c.value_changes) == ("modified", "high", ["negation_changed"], []) and "reversed" in c.headline


def test_obligation_strength_change_is_high_priority():
    c = cmp(doc("Vendor shall pay invoices within 30 days."), doc("Vendor may pay invoices within 30 days.")).changes[0]
    assert c.priority == "high" and c.flags == ["obligation_strength_changed"]


def test_wording_change_without_signals_is_medium_not_hidden():
    c = cmp(doc("The Supplier will deliver the goods promptly after receiving the order."),
            doc("The Supplier will deliver the goods quickly after receiving the order.")).changes[0]
    assert c.priority == "medium" and c.value_changes == [] and c.flags == []


def test_known_limitation_antonym_swap_is_only_medium():
    """Honest limit: 'perform' -> 'avoid' reverses the duty but has no number/negation signal, so it is not marked high."""
    c = cmp(doc("The contractor shall perform the maintenance work every month."), doc("The contractor shall avoid the maintenance work every month.")).changes[0]
    assert c.priority != "high"


def test_include_unchanged_lists_them():
    d = doc("Vendor shall pay all invoices within 30 days.")
    r = cmp(d, d, include_unchanged=True)
    assert [c.kind for c in r.changes] == ["unchanged"] and r.summary.unchanged == 1 and r.summary.high_priority == 0


def test_added_and_removed_clauses_and_sorting():
    a = doc("Vendor shall pay all invoices within 30 days.\nThe vendor shall deliver the services described in Schedule A.")
    b = doc("Vendor shall pay all invoices within 45 days.\nEach party shall keep the other party's information confidential at all times.")
    r = cmp(a, b)
    assert (r.summary.modified, r.summary.added, r.summary.removed) == (1, 1, 1)
    assert [c.priority for c in r.changes] == sorted([c.priority for c in r.changes], key=["high", "medium", "low"].index)   # high first
    assert {c.kind for c in r.changes} == {"modified", "added", "removed"}


def test_swapping_documents_reverses_the_story():
    a = doc("Vendor shall pay all invoices within 30 days.\nThe vendor shall deliver the services described in Schedule A.")
    b = doc("Vendor shall pay all invoices within 45 days.")
    fwd, rev = cmp(a, b), cmp(b, a)
    assert (fwd.summary.removed, fwd.summary.added) == (1, 0) and (rev.summary.removed, rev.summary.added) == (0, 1)
    f = next(c for c in fwd.changes if c.kind == "modified").value_changes[0]
    r = next(c for c in rev.changes if c.kind == "modified").value_changes[0]
    assert (f.before, f.after) == ("30", "45") and (r.before, r.after) == ("45", "30")


def test_section_move_only_counts_when_both_documents_use_the_section_names():
    a = doc("Payment\nVendor shall pay all invoices within 30 days.\nTermination\nEither party may terminate with 60 days notice.")
    b = doc("Payment\nEither party may terminate with 60 days notice.\nTermination\nVendor shall pay all invoices within 30 days.")
    r = cmp(a, b)
    assert r.summary.unchanged == 2 and any("different section heading" in w for w in r.warnings)
    assert not any("different section" in w for w in cmp(doc("Payment Terms\nVendor shall pay all invoices within 30 days."), doc("Agreement\nVendor shall pay all invoices within 30 days.")).warnings)


def test_truncation_and_empty_document_warnings():
    big = doc("\n".join(f"Clause number {i} says something specific." for i in range(10)))
    assert any("only the first 3" in w for w in cmp(big, big, max_clauses=3).warnings)
    assert any("No comparable text" in w for w in cmp(doc("hi"), big).warnings)


def test_many_clauses_are_compared_quickly_and_exactly():
    lines = [f"Clause number {i} requires the party {['alpha', 'beta', 'gamma', 'delta'][i % 4]} to perform task {i * 7} within {i % 90 + 1} days of notice." for i in range(1500)]
    edited = list(lines)
    for k in (10, 500, 1400):
        edited[k] = edited[k].replace("perform", "avoid")
    started = time.perf_counter()
    r = cmp(doc("\n".join(lines)), doc("\n".join(edited)))
    assert time.perf_counter() - started < 15                              # measured ~0.1 s here; the bound only guards against a quadratic blow-up
    assert (r.summary.unchanged, r.summary.modified, r.summary.added, r.summary.removed) == (1497, 3, 0, 0)


# ------------------------------------------------------------------ through the service (real files)
def make():
    s = build_services(Settings(ocr_enabled=False), store=InMemoryVectorStore(), embedder=HashingEmbedder(1024), use_llm_from_settings=False)
    ids = {}
    for ws, name, data in [("w1", "vendor_agreement_2025.pdf", make_text_pdf(CONTRACT_2025)),
                           ("w1", "vendor_agreement_2026.docx", make_docx(CONTRACT_2026, heading="Vendor Agreement 2026")),
                           ("w1", "invoice_INV-1001.pdf", make_invoice_pdf()),
                           ("w1", "invoice_INV-1002.pdf", make_invoice_pdf(rows=[INVOICE_ROWS[0], ["Support plan", "2", "25,000.00", "50,000.00"], INVOICE_ROWS[2]],
                                                                          footer=["Subtotal: 60,000.00", "Tax (18%): 10,800.00", "Total: 70,800.00", "Payment Status: Paid"])),
                           ("w1", "leave_policy.docx", make_docx(POLICY)),
                           ("w2", "other.docx", make_docx(["Secret", "Other company pays suppliers within 90 days."]))]:
        ids[name] = s.upload(ws, name, data).document_id
    return s, ids


@pytest.fixture(scope="module")
def env():
    return make()


def test_sample_contracts_match_the_known_differences(env):
    s, ids = env
    r = s.compare("w1", ids["vendor_agreement_2025.pdf"], ids["vendor_agreement_2026.docx"])
    assert (r.summary.unchanged, r.summary.modified, r.summary.removed, r.summary.added) == (2, 3, 3, 0)
    by = {c.topic + ":" + c.kind: c for c in r.changes}
    pay = next(c for c in r.changes if c.topic == "payment")
    assert [(v.before, v.after, v.unit) for v in pay.value_changes] == [("45", "30", "days")] and (pay.a.page, pay.b.page) == (2, 1)
    term = next(c for c in r.changes if c.topic == "termination")
    assert [(v.before, v.after) for v in term.value_changes] == [("60", "90")]
    assert any(c.value_changes and c.value_changes[0].kind == "date" and c.value_changes[0].after == "2026-01-01" for c in r.changes)
    removed = {c.a.text for c in r.changes if c.kind == "removed"}
    assert any("Expiration Date" in t for t in removed) and any("renews automatically" in t for t in removed) and any("initial term" in t for t in removed)
    assert all(c.priority == "high" for c in r.changes) and not by.get("obligations:modified")      # the unchanged Schedule A clause is not reported


def test_sample_contract_key_terms(env):
    s, ids = env
    r = s.compare("w1", ids["vendor_agreement_2025.pdf"], ids["vendor_agreement_2026.docx"])
    f = {x.field: x for x in r.field_changes}
    assert (f["effective_date"].status, f["effective_date"].before, f["effective_date"].after) == ("changed", "2025-01-01", "2026-01-01")
    assert (f["payment_terms"].before, f["payment_terms"].after, f["payment_terms"].page_a, f["payment_terms"].page_b) == ("45 days", "30 days", 2, 1)
    assert (f["termination_clauses"].before, f["termination_clauses"].after) == ("60 days notice", "90 days notice")
    assert f["expiration_date"].status == "removed" and f["renewal_clauses"].status == "removed" and "parties" not in f   # parties unchanged -> hidden
    assert "parties" in {x.field for x in s.compare("w1", ids["vendor_agreement_2025.pdf"], ids["vendor_agreement_2026.docx"], include_unchanged=True).field_changes}


def test_invoices_compare_totals_and_line_items(env):
    s, ids = env
    r = s.compare("w1", ids["invoice_INV-1001.pdf"], ids["invoice_INV-1002.pdf"])
    f = {x.field: x for x in r.field_changes}
    assert (f["total_amount"].before, f["total_amount"].after) == ("59000.0", "70800.0") and f["payment_status"].after == "PAID"
    assert f["line item: support plan"].status == "changed" and "line item: setup fee" not in f


def test_different_kinds_warn(env):
    s, ids = env
    r = s.compare("w1", ids["invoice_INV-1001.pdf"], ids["leave_policy.docx"])
    assert any("different in kind" in w for w in r.warnings) and any("Key-term comparison" in w for w in r.warnings) and r.field_changes == []


def test_service_validation_and_isolation(env):
    s, ids = env
    a, b = ids["vendor_agreement_2025.pdf"], ids["vendor_agreement_2026.docx"]
    with pytest.raises(ValidationFailure):
        s.compare("w1", a, a)
    with pytest.raises(NotFoundError):
        s.compare("w1", a, "no-such-id")
    with pytest.raises(NotFoundError):
        s.compare("w2", a, b)                                              # another workspace cannot compare w1's documents
    with pytest.raises(NotFoundError):
        s.compare("w1", a, ids["other.docx"])                              # ... nor mix in a foreign document


# ------------------------------------------------------------------ agent: which two documents?
KNOWN = {"d1": "vendor_agreement_2025.pdf", "d2": "vendor_agreement_2026.docx", "d3": "invoice_INV-1001.pdf", "d4": "leave_policy.txt"}


@pytest.mark.parametrize("q,expected", [
    ("Compare the 2025 and 2026 agreements", ["d1", "d2"]),
    ("Compare the 2026 and 2025 agreements", ["d2", "d1"]),                  # order follows the question
    ("What changed between vendor_agreement_2026 and vendor_agreement_2025?", ["d2", "d1"]),
    ("compare the agreements", ["d1", "d2"]),
    ("difference between invoice_INV-1001 and the leave policy", ["d3", "d4"]),
])
def test_compare_targets(q, expected):
    assert resolve_compare_targets(q, KNOWN) == (expected, None)


def test_compare_targets_ask_when_unclear():
    ids, note = resolve_compare_targets("compare the leave policy", KNOWN)
    assert ids == [] and "need two documents" in note and "invoice_INV-1001.pdf" in note
    three = {**KNOWN, "d5": "vendor_agreement_2027.pdf"}
    ids, note = resolve_compare_targets("compare the agreements", three)
    assert ids == [] and "equally well" in note


def agent(s, q, **kw):
    return run(s.run_agent("w1", q, **kw))


def test_agent_compare_answer_with_citations_on_both_sides(env):
    s, _ = env
    r = agent(s, "Compare the 2025 and 2026 agreements")
    assert r.intent == "compare" and r.mode == "comparison" and r.found and [t["node"] for t in r.trace] == ["router", "compare"]
    assert "vendor_agreement_2025.pdf (A) with vendor_agreement_2026.docx (B)" in r.answer and "days 45 → 30" in r.answer and "days 60 → 90" in r.answer
    pay = [c for c in r.citations if "45 days" in c.excerpt or "30 days" in c.excerpt]
    assert {(c.document_name, c.page) for c in pay} == {("vendor_agreement_2025.pdf", 2), ("vendor_agreement_2026.docx", 1)}
    assert r.data["comparison"]["summary"]["modified"] == 3


def test_agent_direction_follows_the_question(env):
    s, _ = env
    assert "days 30 → 45" in agent(s, "Compare the 2026 and 2025 agreements").answer


def test_agent_asks_instead_of_guessing(env):
    s, _ = env
    r = agent(s, "compare the leave policy")
    assert r.mode == "needs_input" and not r.found and r.citations == []


def test_agent_accepts_two_explicit_documents_and_flags_unlike_documents(env):
    s, ids = env
    r = agent(s, "what differs?", document_ids=[ids["invoice_INV-1001.pdf"], ids["leave_policy.docx"]])
    assert r.mode == "comparison" and r.answer.splitlines()[0].startswith("Note: these documents look different in kind")


def test_agent_reports_no_differences():
    s = build_services(Settings(ocr_enabled=False), store=InMemoryVectorStore(), embedder=HashingEmbedder(1024), use_llm_from_settings=False)
    text = "Leave Policy\nEmployees receive 18 days of paid leave per year.\nLeave requests must be approved by the manager."
    s.upload("w1", "policy_old.txt", text.encode())
    s.upload("w1", "policy_new.docx", make_docx(text.split("\n")))          # same words, different file format and bytes
    r = run(s.run_agent("w1", "compare policy old and policy new"))
    assert r.mode == "comparison" and r.found and "No differences found" in r.answer and r.data["comparison"]["summary"]["unchanged"] == 2


def test_comparison_ignores_version_title_but_keeps_contract_clauses():
    a = doc(
        "Test document for Enterprise Document Intelligence — Version A\n"
        "Payment Terms\n"
        "The customer must pay each invoice within 30 days of the invoice date."
    )
    b = doc(
        "Test document for Enterprise Document Intelligence — Version B\n"
        "Payment Terms\n"
        "The customer must pay each invoice within 45 days of the invoice date."
    )

    clauses_a, _ = segment(a)
    clauses_b, _ = segment(b)

    assert len(clauses_a) == 1
    assert len(clauses_b) == 1
    assert clauses_a[0].section == "Payment Terms"
    assert clauses_b[0].section == "Payment Terms"

    result = cmp(a, b)
    assert result.summary.modified == 1
    assert result.summary.unchanged == 0
    assert all("Version" not in change.a.text + change.b.text for change in result.changes)
