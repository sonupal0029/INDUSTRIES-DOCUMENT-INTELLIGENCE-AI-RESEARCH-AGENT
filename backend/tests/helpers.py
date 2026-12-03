"""Builds small test files in memory. Uses PyMuPDF for PDFs when installed, else reportlab."""
from __future__ import annotations

import io

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None


def _font(size: int):
    from PIL import ImageFont

    for name in ("arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/google-fonts/ofl/opensans/OpenSans[wdth,wght].ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def make_text_pdf(pages: list[str]) -> bytes:
    """One PDF page per string; each string may contain newlines."""
    if fitz:
        doc = fitz.open()
        for text in pages:
            doc.new_page().insert_text((72, 72), text, fontsize=12)
        data = doc.tobytes()
        doc.close()
        return data
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text in pages:
        y = 780
        for line in text.split("\n"):
            c.drawString(72, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


def make_table_pdf(rows: list[list[str]]) -> bytes:
    """A PDF page with a ruled table (lines around every cell) that pdfplumber can detect."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle

    buf = io.BytesIO()
    table = Table(rows)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.8, colors.black)]))
    SimpleDocTemplate(buf, pagesize=A4).build([table])
    return buf.getvalue()


def make_scanned_pdf(text: str) -> bytes:
    """A PDF whose only content is a picture of text (what a scanner produces)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1400, 260), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 80), text, fill="black", font=_font(64))
    png = io.BytesIO()
    img.save(png, format="PNG")
    if fitz:
        doc = fitz.open()
        page = doc.new_page(width=700, height=130)
        page.insert_image(page.rect, stream=png.getvalue())
        data = doc.tobytes()
        doc.close()
        return data
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(700, 130))
    c.drawImage(ImageReader(io.BytesIO(png.getvalue())), 0, 0, width=700, height=130)
    c.save()
    return buf.getvalue()


def make_docx(paragraphs: list[str], table: list[list[str]] | None = None, page_break_after: int | None = None,
              heading: str | None = None) -> bytes:
    import docx

    d = docx.Document()
    if heading:
        d.add_heading(heading, level=1)
    for i, p in enumerate(paragraphs):
        d.add_paragraph(p)
        if page_break_after is not None and i == page_break_after:
            d.add_page_break()
    if table:
        t = d.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, val in enumerate(row):
                t.cell(r, c).text = val
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def make_xlsx(sheets: dict[str, list[list[str]]]) -> bytes:
    import openpyxl

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
