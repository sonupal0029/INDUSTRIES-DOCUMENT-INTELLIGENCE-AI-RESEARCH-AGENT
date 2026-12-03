"""CSV and Excel loaders. Rows become readable text ("column=value") in pages of 40 rows."""
from __future__ import annotations

import io

from app.core.errors import ProcessingError
from app.document_processing.models import ExtractedDocument, PageContent

ROWS_PER_PAGE = 40


def _frame_to_pages(frame, label: str) -> list[PageContent]:
    columns = [str(c) for c in frame.columns]
    pages: list[PageContent] = []
    for start in range(0, max(len(frame), 1), ROWS_PER_PAGE):
        block = frame.iloc[start:start + ROWS_PER_PAGE]
        lines = [f"[{label}] columns: {', '.join(columns)}"]
        for position, row in zip(block.index, block.values.tolist()):
            cells = "; ".join(f"{c}={v}" for c, v in zip(columns, row) if str(v).strip())
            lines.append(f"row {position + 2}: {cells}")  # +2: header is row 1, index starts at 0
        pages.append(PageContent(page_number=0, text="\n".join(lines),
                                 tables=[[columns] + block.values.tolist()], logical=True))
    return pages


def _number(pages: list[PageContent]) -> list[PageContent]:
    for i, p in enumerate(pages, start=1):
        p.page_number = i
    return pages


def load_csv(data: bytes) -> ExtractedDocument:
    import pandas as pd

    try:
        # dtype=str keeps values exactly as written (no 007 -> 7, no 1e3 surprises).
        frame = pd.read_csv(io.BytesIO(data), sep=None, engine="python", dtype=str,
                            keep_default_na=False, encoding_errors="replace")
    except Exception as exc:
        raise ProcessingError(f"The CSV file could not be parsed: {exc}") from exc
    if frame.empty and len(frame.columns) == 0:
        raise ProcessingError("The CSV file is empty.")
    return ExtractedDocument(pages=_number(_frame_to_pages(frame, "csv")),
                             metadata={"rows": len(frame), "columns": [str(c) for c in frame.columns]},
                             warnings=["CSV files have no pages: each page holds up to 40 rows."])


def load_xlsx(data: bytes) -> ExtractedDocument:
    import pandas as pd

    try:
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=str, keep_default_na=False, engine="openpyxl")
    except Exception as exc:
        raise ProcessingError(f"The Excel file could not be read: {exc}") from exc
    pages: list[PageContent] = []
    for name, frame in sheets.items():
        pages.extend(_frame_to_pages(frame, f"sheet {name}"))
    if not pages:
        raise ProcessingError("The Excel file has no sheets.")
    return ExtractedDocument(pages=_number(pages), metadata={"sheets": list(sheets.keys())},
                             warnings=["Excel files have no pages: each page holds up to 40 rows of one sheet."])
