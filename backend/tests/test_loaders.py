import shutil

import pytest

from app.core.errors import ProcessingError
from app.document_processing.loaders.docx_loader import load_docx
from app.document_processing.loaders.pdf_loader import load_pdf
from app.document_processing.loaders.tabular_loader import load_csv, load_xlsx
from app.document_processing.loaders.text_loader import load_txt
from tests.helpers import make_docx, make_scanned_pdf, make_table_pdf, make_text_pdf, make_xlsx


# ---------- TXT ----------
def test_txt_utf8_and_cp1252():
    assert "café" in load_txt("café\n\nsecond".encode("utf-8")).full_text
    assert "café" in load_txt("café".encode("cp1252")).full_text


def test_txt_long_text_is_split_into_logical_pages():
    doc = load_txt(("paragraph " * 80 + "\n\n") * 10 and "\n\n".join(["word " * 100] * 20).encode())
    assert doc.page_count > 1 and all(p.logical for p in doc.pages)


def test_txt_empty_raises():
    with pytest.raises(ProcessingError):
        load_txt(b"   \n\n  ")


# ---------- CSV / XLSX ----------
def test_csv_preserves_values_as_written():
    doc = load_csv(b"id,amount\n007,1e3\n008,2.50\n")
    assert "id=007" in doc.pages[0].text and "amount=1e3" in doc.pages[0].text
    assert doc.pages[0].tables[0][0] == ["id", "amount"]


def test_csv_paginates_every_40_rows():
    rows = "\n".join(f"{i},x" for i in range(100))
    assert load_csv(("a,b\n" + rows).encode()).page_count == 3


def test_csv_semicolon_delimiter_detected():
    assert "b=2" in load_csv(b"a;b\n1;2\n").pages[0].text


def test_xlsx_each_sheet_becomes_pages():
    data = make_xlsx({"Q1": [["item", "cost"], ["pens", "10"]], "Q2": [["item", "cost"], ["ink", "25"]]})
    doc = load_xlsx(data)
    assert doc.page_count == 2
    assert "[sheet Q1]" in doc.pages[0].text and "item=ink" in doc.pages[1].text
    assert doc.metadata["sheets"] == ["Q1", "Q2"]


# ---------- DOCX ----------
def test_docx_text_heading_and_table_in_order():
    data = make_docx(["First paragraph.", "Second paragraph."], table=[["Item", "Price"], ["Pen", "10"]],
                     heading="Agreement")
    doc = load_docx(data)
    text = doc.full_text
    assert text.index("# Agreement") < text.index("First paragraph.") < text.index("Item | Price")
    assert doc.pages[0].tables == [[["Item", "Price"], ["Pen", "10"]]]


def test_docx_explicit_page_break_makes_two_pages():
    doc = load_docx(make_docx(["Page one text.", "Page two text."], page_break_after=0))
    assert doc.page_count == 2
    assert "Page one" in doc.pages[0].text and "Page two" in doc.pages[1].text


def test_docx_garbage_raises():
    with pytest.raises(ProcessingError):
        load_docx(b"PK\x03\x04 not really")


# ---------- PDF ----------
def test_pdf_text_pages_keep_their_numbers():
    doc = load_pdf(make_text_pdf(["Alpha page one", "Beta page two", "Gamma page three"]), ocr_enabled=False)
    assert doc.page_count == 3
    assert "Alpha" in doc.pages[0].text and "Gamma" in doc.pages[2].text
    assert not any(p.ocr_used for p in doc.pages)


def test_pdf_table_extraction():
    pytest.importorskip("reportlab")  # only used to draw a ruled table for the test
    doc = load_pdf(make_table_pdf([["Item", "Qty", "Price"], ["Pen", "2", "10.00"], ["Ink", "1", "25.00"]]),
                   ocr_enabled=False)
    assert doc.pages[0].tables, "expected a table"
    assert doc.pages[0].tables[0][1] == ["Pen", "2", "10.00"]


def test_pdf_corrupt_raises():
    with pytest.raises(ProcessingError):
        load_pdf(b"%PDF-1.4 broken", ocr_enabled=False)


tesseract_missing = shutil.which("tesseract") is None


@pytest.mark.skipif(tesseract_missing, reason="Tesseract not installed")
def test_scanned_pdf_uses_ocr():
    doc = load_pdf(make_scanned_pdf("INVOICE TOTAL 5000"), ocr_enabled=True)
    assert doc.pages[0].ocr_used
    assert "INVOICE" in doc.pages[0].text.upper() and "5000" in doc.pages[0].text


def test_scanned_pdf_without_ocr_warns_instead_of_crashing():
    doc = load_pdf(make_scanned_pdf("INVOICE TOTAL 5000"), ocr_enabled=True, tesseract_cmd="/nonexistent/tesseract")
    assert doc.pages[0].text.strip() == "" and any("OCR is unavailable" in w for w in doc.warnings)
