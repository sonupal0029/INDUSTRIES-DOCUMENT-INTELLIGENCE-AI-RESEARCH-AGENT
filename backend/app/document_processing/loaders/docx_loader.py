"""DOCX loader: reads paragraphs and tables in their original order."""
from __future__ import annotations

import io

from app.core.errors import ProcessingError
from app.document_processing.loaders.common import LOGICAL_PAGE_CHARS, paginate
from app.document_processing.models import ExtractedDocument, PageContent


def load_docx(data: bytes) -> ExtractedDocument:
    import docx
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise ProcessingError(f"The DOCX file could not be read: {exc}") from exc

    # Each entry: (lines of text, tables) for one page, split at explicit page breaks.
    page_lines: list[list[str]] = [[]]
    page_tables: list[list[list[list[str]]]] = [[]]
    explicit_breaks = False

    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            para = Paragraph(child, document)
            text = para.text.strip()
            if text:
                style = (para.style.name if para.style is not None else "") or ""
                is_heading = style.lower().startswith("heading") or style.lower() == "title"
                page_lines[-1].append(("# " if is_heading else "") + text)
            if any(br.get(qn("w:type")) == "page" for br in child.iter(qn("w:br"))):
                explicit_breaks = True
                page_lines.append([])
                page_tables.append([])
        elif child.tag == qn("w:tbl"):
            rows = [[cell.text.strip() for cell in row.cells] for row in Table(child, document).rows]
            page_tables[-1].append(rows)
            page_lines[-1].extend(" | ".join(r) for r in rows)

    warnings = ["DOCX files have no fixed page numbers: pages are logical groupings."]
    if explicit_breaks:
        pages = [PageContent(page_number=n, text="\n".join(lines), tables=page_tables[n - 1], logical=True)
                 for n, lines in enumerate(page_lines, start=1) if lines]
        for n, p in enumerate(pages, start=1):  # renumber after dropping empty pages
            p.page_number = n
    else:
        pages = paginate(page_lines[0], LOGICAL_PAGE_CHARS)
        if pages:
            pages[0].tables = page_tables[0]  # tables stay attached to the first logical page
    props = document.core_properties
    metadata = {k: str(v) for k, v in {"title": props.title, "author": props.author,
                                       "created": props.created}.items() if v}
    return ExtractedDocument(pages=pages, metadata=metadata, warnings=warnings)
