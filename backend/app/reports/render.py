"""Render a Report as HTML, Markdown, PDF or JSON.

SECURITY: every word in a report comes from an uploaded document and must be treated as hostile. HTML output escapes all text and carries a
Content-Security-Policy that forbids scripts; Markdown escapes `<`, `>`, `&` and table pipes; PDF text is XML-escaped before it reaches
ReportLab (which parses a small markup language) and control characters are removed.
"""
from __future__ import annotations

import html
import io
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from xml.sax.saxutils import escape as xml_escape

from app.core.errors import ValidationFailure
from app.reports.models import Block, Report

DISCLAIMER = "Generated automatically from the uploaded documents. Check important facts against the cited pages."
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class Rendered:
    content: bytes
    media_type: str
    extension: str
    warnings: list[str] = field(default_factory=list)


def _clean(text: str) -> str:
    return _CONTROL.sub("", text)


def ref_text(numbers: list[int]) -> str:
    return "".join(f"[{n}]" for n in numbers)


def safe_filename(title: str, extension: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] or "report"
    return f"{slug}.{extension}"


# ------------------------------------------------------------------------------------------- HTML
_CSS = """body{font:15px/1.5 -apple-system,Segoe UI,Roboto,Arial,sans-serif;color:#1d2330;max-width:980px;margin:32px auto;padding:0 20px}
h1{font-size:26px;margin-bottom:4px}h2{font-size:19px;margin-top:30px;border-bottom:1px solid #d9dde5;padding-bottom:4px}
.meta{color:#5b6475;font-size:13px}table{border-collapse:collapse;width:100%;margin:10px 0;font-size:13.5px}
th{background:#eef1f6;text-align:left}th,td{border:1px solid #d9dde5;padding:6px 8px;vertical-align:top}
.note{background:#fff8e6;border-left:4px solid #e0a800;padding:6px 10px;margin:10px 0;font-size:13.5px}
sup a{text-decoration:none;color:#2455c3}ol.sources li{margin:6px 0;font-size:13px}.warn{color:#9a3412}
footer{margin-top:40px;font-size:12px;color:#5b6475}@media print{body{margin:0}}"""


def _h(text: str) -> str:
    return html.escape(_clean(text), quote=True)


def _refs_html(numbers: list[int]) -> str:
    return "".join(f'<sup><a href="#s{n}">[{n}]</a></sup>' for n in numbers)


def _block_html(b: Block) -> str:
    if b.kind == "paragraph":
        return f"<p>{_h(b.text)} {_refs_html(b.refs)}</p>"
    if b.kind == "note":
        return f'<div class="note">{_h(b.text)}</div>'
    if b.kind == "bullets":
        return "<ul>" + "".join(f"<li>{_h(i)}</li>" for i in b.items) + "</ul>" + (_refs_html(b.refs) if b.refs else "")
    has_refs = any(b.row_refs)
    head = "".join(f"<th>{_h(c)}</th>" for c in b.headers) + ("<th>Sources</th>" if has_refs else "")
    body = ""
    for i, row in enumerate(b.rows):
        cells = "".join(f"<td>{_h(c)}</td>" for c in row)
        if has_refs:
            cells += f"<td>{_refs_html(b.row_refs[i]) if i < len(b.row_refs) else ''}</td>"
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(report: Report) -> str:
    parts = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">',
             '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:">',
             f"<title>{_h(report.title)}</title><style>{_CSS}</style></head><body>",
             f"<h1>{_h(report.title)}</h1><div class=\"meta\">Generated {report.generated_at:%Y-%m-%d %H:%M} UTC</div>"]
    for w in report.warnings:
        parts.append(f'<div class="note warn">{_h(w)}</div>')
    for sec in report.sections:
        parts.append(f"<h2>{_h(sec.heading)}</h2>" + "".join(_block_html(b) for b in sec.blocks))
    if report.sources:
        parts.append("<h2>Sources</h2><ol class=\"sources\">")
        for s in report.sources:
            page = f", page {s.page}" if s.page else ""
            parts.append(f'<li id="s{s.n}" value="{s.n}"><strong>{_h(s.document)}</strong>{page}: &ldquo;{_h(s.excerpt)}&rdquo;</li>')
        parts.append("</ol>")
    parts.append(f"<footer>{_h(DISCLAIMER)}</footer></body></html>")
    return "".join(parts)


# ------------------------------------------------------------------------------------------- Markdown
def _md(text: str) -> str:
    return _clean(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _cell(text: str) -> str:
    return _md(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(report: Report) -> str:
    out = [f"# {_md(report.title)}", "", f"*Generated {report.generated_at:%Y-%m-%d %H:%M} UTC*", ""]
    out += [f"> **Warning:** {_md(w)}" for w in report.warnings]
    for sec in report.sections:
        out += [f"## {_md(sec.heading)}", ""]
        for b in sec.blocks:
            if b.kind == "paragraph":
                out += [f"{_md(b.text)} {ref_text(b.refs)}".strip(), ""]
            elif b.kind == "note":
                out += [f"> {_md(b.text)}", ""]
            elif b.kind == "bullets":
                out += [f"- {_md(i)}" for i in b.items] + [""]
            else:
                has_refs = any(b.row_refs)
                heads = list(b.headers) + (["Sources"] if has_refs else [])
                out += ["| " + " | ".join(_cell(h) for h in heads) + " |", "|" + "---|" * len(heads)]
                for i, row in enumerate(b.rows):
                    cells = [_cell(c) for c in row] + ([ref_text(b.row_refs[i]) if i < len(b.row_refs) else ""] if has_refs else [])
                    out.append("| " + " | ".join(cells) + " |")
                out.append("")
    if report.sources:
        out += ["## Sources", ""]
        out += [f"{s.n}. **{_md(s.document)}**{f', page {s.page}' if s.page else ''}: “{_md(s.excerpt)}”" for s in report.sources] + [""]
    out += ["---", f"*{DISCLAIMER}*", ""]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------- PDF
_FONT_CANDIDATES = [   # (regular, bold)
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
]


@lru_cache(maxsize=1)
def _register_font() -> tuple[str, str, bool]:
    """-> (regular name, bold name, is_unicode). Falls back to the built-in Helvetica, which only covers Western European text."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    extra = os.environ.get("REPORT_FONT")                 # optional: path to your own .ttf (regular; bold = same file)
    candidates = ([(extra, extra)] if extra else []) + _FONT_CANDIDATES
    for regular, bold in candidates:
        if regular and os.path.exists(regular):
            pdfmetrics.registerFont(TTFont("ReportFont", regular))
            pdfmetrics.registerFont(TTFont("ReportFont-Bold", bold if os.path.exists(bold) else regular))
            pdfmetrics.registerFontFamily("ReportFont", normal="ReportFont", bold="ReportFont-Bold", italic="ReportFont", boldItalic="ReportFont-Bold")
            return "ReportFont", "ReportFont-Bold", True
    return "Helvetica", "Helvetica-Bold", False


def _col_widths(heads: list[str], rows: list[list[str]], row_refs: list[list[int]] | None, total: float) -> list[float]:
    """Column widths in points. Every column is at least as wide as its longest WORD (so words never break in the middle);
    the remaining width is shared in proportion to how much more text a column wants."""
    pt = 5.4                                         # width of one character at 8 pt, generous for wide fonts such as DejaVu
    cols = [[h] + [r[k] for r in rows] for k, h in enumerate(heads[:len(rows[0])] if rows else heads)]
    if row_refs is not None:
        cols.append(["Src"] + [" ".join(f"[{n}]" for n in refs) for refs in row_refs])
    minimum = [max((len(w) for text in col for w in text.split()), default=3) * pt + 12 for col in cols]
    desired = [min(max(len(text) for text in col), 60) * pt + 12 for col in cols]
    if sum(minimum) >= total:                        # very many columns: shrink evenly rather than overflow the page
        return [total * m / sum(minimum) for m in minimum]
    spare, want = total - sum(minimum), [max(d - m, 0) for d, m in zip(desired, minimum)]
    if sum(want) == 0:
        return [m + spare / len(minimum) for m in minimum]
    return [m + spare * w / sum(want) for m, w in zip(minimum, want)]


def render_pdf(report: Report) -> tuple[bytes, list[str]]:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    regular, bold, unicode_font = _register_font()
    warnings: list[str] = []
    replaced = False

    def t(text: str) -> str:
        nonlocal replaced
        text = _clean(text)
        if not unicode_font:
            safe = text.encode("latin-1", "replace").decode("latin-1")
            replaced = replaced or safe != text
            text = safe
        return xml_escape(text)

    base = ParagraphStyle("base", fontName=regular, fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=base, fontSize=8.5, leading=11)
    cell = ParagraphStyle("cell", parent=base, fontSize=8, leading=10)
    head = ParagraphStyle("head", parent=cell, fontName=bold, textColor=colors.HexColor("#1d2330"))
    h1 = ParagraphStyle("h1", parent=base, fontName=bold, fontSize=17, leading=21, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=base, fontName=bold, fontSize=12.5, leading=16, spaceBefore=12, spaceAfter=4)
    note = ParagraphStyle("note", parent=base, fontSize=8.5, backColor=colors.HexColor("#fff8e6"), borderPadding=4, spaceBefore=4, spaceAfter=6)
    width = A4[0] - 36 * mm
    story = [Paragraph(t(report.title), h1), Paragraph(f"Generated {report.generated_at:%Y-%m-%d %H:%M} UTC", small), Spacer(1, 6)]
    story += [Paragraph("Warning: " + t(w), note) for w in report.warnings]
    for sec in report.sections:
        story.append(Paragraph(t(sec.heading), h2))
        for b in sec.blocks:
            if b.kind == "paragraph":
                story.append(Paragraph(t(b.text) + (" " + ref_text(b.refs) if b.refs else ""), base))
            elif b.kind == "note":
                story.append(Paragraph(t(b.text), note))
            elif b.kind == "bullets":
                story.append(ListFlowable([ListItem(Paragraph(t(i), base)) for i in b.items], bulletType="bullet", start="•", leftIndent=12))
            else:
                has_refs = any(b.row_refs)
                heads = list(b.headers) + (["Src"] if has_refs else [])
                data = [[Paragraph(t(h), head) for h in heads]]
                for i, row in enumerate(b.rows):
                    cells = [Paragraph(t(c), cell) for c in row]
                    if has_refs:
                        cells.append(Paragraph(" ".join(f"[{n}]" for n in b.row_refs[i]) if i < len(b.row_refs) else "", cell))
                    data.append(cells)
                tbl = Table(data, colWidths=_col_widths(heads, b.rows, b.row_refs if has_refs else None, width), repeatRows=1)
                tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9ced8")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef1f6")),
                                         ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
                story += [tbl, Spacer(1, 6)]
    if report.sources:
        story.append(Paragraph("Sources", h2))
        for s in report.sources:
            page = f", page {s.page}" if s.page else ""
            story.append(Paragraph(f"<b>[{s.n}]</b> {t(s.document)}{page}: \u201c{t(s.excerpt)}\u201d", small))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(regular, 7.5)
        canvas.setFillColor(colors.HexColor("#5b6475"))
        canvas.drawString(18 * mm, 10 * mm, _clean(DISCLAIMER).encode("latin-1", "replace").decode("latin-1") if not unicode_font else _clean(DISCLAIMER))
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title=_clean(report.title)[:200], author="Enterprise Document Intelligence").build(story, onFirstPage=footer, onLaterPages=footer)
    if replaced:
        warnings.append("No Unicode font was found, so some characters were replaced by '?' in the PDF. Set REPORT_FONT to the path of a .ttf font "
                        "(for example C:\\Windows\\Fonts\\arial.ttf) or use the HTML/Markdown format.")
    return buf.getvalue(), warnings


# ------------------------------------------------------------------------------------------- dispatcher
FORMATS = ("html", "pdf", "md", "json")


def render(report: Report, fmt: str) -> Rendered:
    if fmt == "html":
        return Rendered(render_html(report).encode("utf-8"), "text/html; charset=utf-8", "html")
    if fmt == "md":
        return Rendered(render_markdown(report).encode("utf-8"), "text/markdown; charset=utf-8", "md")
    if fmt == "json":
        return Rendered(report.model_dump_json(indent=2).encode("utf-8"), "application/json", "json")
    if fmt == "pdf":
        data, warnings = render_pdf(report)
        return Rendered(data, "application/pdf", "pdf", warnings)
    raise ValidationFailure(f"Unknown report format '{fmt}'. Use one of: {', '.join(FORMATS)}.")
