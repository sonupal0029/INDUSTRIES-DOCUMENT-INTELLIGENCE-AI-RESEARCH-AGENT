import pytest

from app.document_processing.loaders.docx_loader import load_docx
from app.document_processing.loaders.pdf_loader import load_pdf
from app.document_processing.models import PageContent
from app.extraction.analysis import analyze_document
from app.extraction.classifier import DocumentClassifier
from app.extraction.contract import extract_contract
from app.extraction.entities import extract_entities, find_dates, find_money, parse_amount
from app.extraction.invoice import extract_invoice
from app.extraction.keywords import document_keywords, most_similar_pairs, similarity_matrix
from tests.helpers import make_docx, make_text_pdf
from tests.sample_builders import CONTRACT_2025, CONTRACT_2026, make_invoice_pdf


def page(text, n=1, tables=None):
    return PageContent(page_number=n, text=text, tables=tables or [])


# ---------------- dates / money / entities ----------------
@pytest.mark.parametrize("text,iso", [
    ("1 January 2025", "2025-01-01"), ("January 1, 2025", "2025-01-01"), ("1st Jan 2025", "2025-01-01"),
    ("2026-02-14", "2026-02-14"), ("14/02/2026", "2026-02-14"), ("02/14/2026", "2026-02-14"),
])
def test_date_formats(text, iso):
    assert find_dates(text)[0][2] == iso


def test_numeric_date_dayfirst_vs_monthfirst():
    assert find_dates("04/05/2026", dayfirst=True)[0][2] == "2026-05-04"
    assert find_dates("04/05/2026", dayfirst=False)[0][2] == "2026-04-05"


def test_invalid_dates_are_ignored():
    assert find_dates("31 February 2025") == [] and find_dates("2025-13-40") == []


def test_money_formats():
    got = {(a, c) for _, _, a, c in find_money("INR 50,000 then $1,200.50 and Rs. 5000 and 750 EUR and ₹1,18,000.25")}
    assert got == {(50000.0, "INR"), (1200.5, "USD"), (5000.0, "INR"), (750.0, "EUR"), (118000.25, "INR")}


def test_parse_amount():
    assert parse_amount("1,18,000.50") == 118000.5 and parse_amount("abc") is None


def test_entities_email_phone_ids_org_person():
    text = ("Contact Dr. Asha Rao at asha.rao@abctech.example or +91 98765 43210. INV-1001 relates to CNT-77/A. "
            "ABC Technologies and Northwind Ltd. signed on 15 January 2026 for INR 59,000.")
    ents = {(e.label, e.text) for e in extract_entities([page(text)])}
    assert ("EMAIL", "asha.rao@abctech.example") in ents
    assert any(l == "PHONE" and "98765" in t for l, t in ents)
    assert ("INVOICE_ID", "INV-1001") in ents and any(l == "CONTRACT_ID" for l, _ in ents)
    assert ("ORG", "ABC Technologies") in ents and any(l == "ORG" and "Northwind" in t for l, t in ents)
    assert any(l == "PERSON" and "Asha Rao" in t for l, t in ents)
    assert ("DATE", "15 January 2026") in ents and any(l == "MONEY" for l, _ in ents)


def test_amount_digits_are_not_reported_as_phone_numbers():
    labels = [e.label for e in extract_entities([page("Total INR 1234567890.00 due 2026-01-15")])]
    assert "PHONE" not in labels


def test_entities_keep_page_and_offsets():
    ents = extract_entities([page("nothing", 1), page("write to a@b.co now", 2)])
    e = next(e for e in ents if e.label == "EMAIL")
    assert e.page == 2 and "write to a@b.co now"[e.start:e.end] == "a@b.co"


# ---------------- keywords / similarity ----------------
def test_keywords_prefer_distinctive_terms():
    kws = [k for k, _ in document_keywords(["payment terms invoices payable net days", "termination notice written notice party"], 8)]
    words = " ".join(kws).split()
    assert len(words) == len(set(words))  # no word repeated across keywords
    assert any("payment" in k or "invoices" in k for k in kws) and any("notice" in k or "termination" in k for k in kws)


def test_similarity_orders_related_documents_first():
    texts = ["invoice payment due total tax amount", "invoice payment total tax due date amount",
             "research paper abstract experiments dataset results"]
    sim = similarity_matrix(texts)
    assert sim[0, 1] > sim[0, 2] and abs(sim[0, 0] - 1.0) < 1e-6
    assert most_similar_pairs(["a", "b", "c"], texts, 1)[0][:2] == ("a", "b")


# ---------------- classifier ----------------
def test_classifier_on_clearly_different_texts():
    clf = DocumentClassifier()
    assert clf.predict("Invoice No INV-9 bill to customer subtotal tax total amount due").label == "invoice"
    assert clf.predict("This Agreement between the parties; either party may terminate; effective date; renewal").label == "contract"
    assert clf.predict("Employees must comply with this policy; leave requests approved by the manager").label == "policy"
    assert clf.predict("   ").label == "other"


# ---------------- invoice ----------------
@pytest.fixture(scope="module")
def invoice_pages():
    return load_pdf(make_invoice_pdf(), ocr_enabled=False).pages


def test_invoice_fields(invoice_pages):
    inv = extract_invoice(invoice_pages)
    assert inv.invoice_number.value == "INV-1001"
    assert inv.vendor.value == "ABC Technologies" and inv.customer.value == "Northwind Ltd"
    assert inv.invoice_date.value == "2026-01-15" and inv.due_date.value == "2026-02-14"
    assert inv.subtotal.value == 50000.0 and inv.tax_amount.value == 9000.0 and inv.total_amount.value == 59000.0
    assert inv.currency.value == "INR" and inv.payment_status.value == "UNPAID"
    assert inv.warnings == [] and inv.missing_fields == []


def test_invoice_line_items_from_table(invoice_pages):
    items = extract_invoice(invoice_pages).line_items
    assert [(i.description, i.quantity, i.unit_price, i.amount) for i in items] == [
        ("Support plan", 2.0, 20000.0, 40000.0), ("Setup fee", 1.0, 10000.0, 10000.0)]


def test_invoice_evidence_points_to_source_text(invoice_pages):
    inv = extract_invoice(invoice_pages)
    assert inv.invoice_number.page == 1 and "INV-1001" in inv.invoice_number.evidence


def test_invoice_arithmetic_mismatch_is_flagged():
    pages = [page("Invoice No: A-1\nSubtotal: 100.00\nTax: 18.00\nTotal: 200.00\nCurrency: USD")]
    assert any("subtotal + tax" in w for w in extract_invoice(pages).warnings)


def test_missing_fields_are_none_not_guessed():
    inv = extract_invoice([page("Some random text without invoice fields")])
    assert inv.invoice_number is None and inv.total_amount is None and "invoice_number" in inv.missing_fields


def test_payment_status_only_when_explicit():
    assert extract_invoice([page("Invoice No: 1\nTotal: 5.00")]).payment_status is None
    assert extract_invoice([page("Invoice No: 1\nPAID")]).payment_status.value == "PAID"


def test_vendor_guess_is_low_confidence_and_warned():
    inv = extract_invoice([page("Acme Traders\nInvoice No: 5\nTotal: 5.00")])
    assert inv.vendor.value == "Acme Traders" and inv.vendor.confidence < 0.5 and inv.warnings


# ---------------- contract ----------------
def test_contract_2025_fields():
    c = extract_contract(load_pdf(make_text_pdf(CONTRACT_2025), ocr_enabled=False).pages)
    assert [p.value for p in c.parties] == ["ABC Technologies", "Northwind Ltd"]
    assert c.effective_date.value == "2025-01-01" and c.expiration_date.value == "2025-12-31"
    assert c.term and "year" in c.term.value
    assert [p.attributes["days"] for p in c.payment_terms] == [45] and c.payment_terms[0].page == 2
    assert c.termination_clauses[0].attributes["notice_days"] == 60
    assert c.renewal_clauses[0].attributes["automatic"] is True
    assert any("Schedule A" in o.value for o in c.obligations)


def test_termination_notice_is_not_mistaken_for_payment_term():
    c = extract_contract([page("Either party may terminate this Agreement with 60 days written notice.")])
    assert c.payment_terms == [] and len(c.termination_clauses) == 1


def test_contract_from_docx_and_missing_fields_listed():
    c = extract_contract(load_docx(make_docx(CONTRACT_2026)).pages)
    assert c.effective_date.value == "2026-01-01" and c.payment_terms[0].attributes["days"] == 30
    assert "expiration_date" in c.missing_fields and "renewal_clauses" in c.missing_fields


def test_payment_terms_over_30_days_can_be_filtered_in_python():
    c = extract_contract(load_pdf(make_text_pdf(CONTRACT_2025), ocr_enabled=False).pages)
    assert [p for p in c.payment_terms if p.attributes["days"] > 30]


# ---------------- end to end ----------------
def test_analyze_document_routes_by_type():
    inv = analyze_document(load_pdf(make_invoice_pdf(), ocr_enabled=False))
    assert inv.classification.label == "invoice" and inv.invoice and inv.contract is None
    con = analyze_document(load_pdf(make_text_pdf(CONTRACT_2025), ocr_enabled=False))
    assert con.classification.label == "contract" and con.contract and con.invoice is None
    assert inv.keywords and inv.entities


def test_organisation_never_spans_a_line_break():
    ents = [e.text for e in extract_entities([page("Payment Terms\nNorthwind Ltd shall pay.")]) if e.label == "ORG"]
    assert ents == ["Northwind Ltd"]


def test_very_short_text_is_classified_as_other_not_forced():
    assert DocumentClassifier().predict("RECEIPT TOTAL 1250").label == "other"
