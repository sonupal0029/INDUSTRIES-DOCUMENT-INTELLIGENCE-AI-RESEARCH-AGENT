"""PDF loader.

Text comes from PyMuPDF (fast). If PyMuPDF is missing we fall back to pdfplumber so the
loader still works. Tables always come from pdfplumber, which detects ruled tables well.
Pages with almost no text are treated as scanned images and sent to OCR.
"""
from __future__ import annotations

import io
import logging

from app.core.errors import OCRUnavailable, ProcessingError
from app.document_processing.models import ExtractedDocument, PageContent
from app.document_processing.ocr import ocr_image

log = logging.getLogger(__name__)


class _FitzBackend:
    name = "pymupdf"

    def __init__(self, data: bytes):
        import fitz  # PyMuPDF

        self.doc = fitz.open(stream=data, filetype="pdf")
        if self.doc.needs_pass:
            raise ProcessingError("The PDF is password protected.")

    @property
    def page_count(self) -> int:
        return self.doc.page_count

    def text(self, i: int) -> str:
        return self.doc[i].get_text("text")

    def image(self, i: int):
        from PIL import Image

        pix = self.doc[i].get_pixmap(dpi=200)
        return Image.open(io.BytesIO(pix.tobytes("png")))

    def metadata(self) -> dict:
        return {k: v for k, v in (self.doc.metadata or {}).items() if v}

    def close(self) -> None:
        self.doc.close()


class _PlumberBackend:
    name = "pdfplumber"

    def __init__(self, data: bytes):
        import pdfplumber

        try:
            self.pdf = pdfplumber.open(io.BytesIO(data))
        except Exception as exc:  # pdfminer raises many different error types
            raise ProcessingError(f"The PDF could not be opened: {exc}") from exc

    @property
    def page_count(self) -> int:
        return len(self.pdf.pages)

    def text(self, i: int) -> str:
        return self.pdf.pages[i].extract_text() or ""

    def image(self, i: int):
        return self.pdf.pages[i].to_image(resolution=200).original

    def metadata(self) -> dict:
        return {k: str(v) for k, v in (self.pdf.metadata or {}).items() if v}

    def close(self) -> None:
        self.pdf.close()


def _open_backend(data: bytes):
    try:
        return _FitzBackend(data)
    except ImportError:
        return _PlumberBackend(data)
    except ProcessingError:
        raise
    except Exception as exc:
        raise ProcessingError(f"The PDF could not be opened: {exc}") from exc


def _extract_tables(data: bytes, warnings: list[str]) -> dict[int, list[list[list[str]]]]:
    """Best-effort table extraction. Failure here never fails the document."""
    out: dict[int, list] = {}
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for i, page in enumerate(pdf.pages):
                tables = []
                for t in page.extract_tables():
                    rows = [[(c or "").strip() for c in row] for row in t if any((c or "").strip() for c in row)]
                    if rows:
                        tables.append(rows)
                if tables:
                    out[i] = tables
    except ImportError:
        warnings.append("pdfplumber not installed: tables were not extracted.")
    except Exception as exc:
        warnings.append(f"Table extraction failed: {exc}")
    return out


def load_pdf(data: bytes, *, ocr_enabled: bool = True, ocr_min_chars: int = 40,
             ocr_language: str = "eng", tesseract_cmd: str | None = None) -> ExtractedDocument:
    backend = _open_backend(data)
    warnings: list[str] = []
    pages: list[PageContent] = []
    try:
        if backend.page_count == 0:
            raise ProcessingError("The PDF has no pages.")
        tables = _extract_tables(data, warnings)
        ocr_failed_reason: str | None = None
        for i in range(backend.page_count):
            text = backend.text(i)
            used_ocr = False
            if ocr_enabled and len(text.strip()) < ocr_min_chars and ocr_failed_reason is None:
                try:
                    text = ocr_image(backend.image(i), ocr_language, tesseract_cmd)
                    used_ocr = True
                except OCRUnavailable as exc:
                    ocr_failed_reason = exc.message  # do not retry on every page
                    warnings.append(f"Page {i + 1} looks scanned but OCR is unavailable: {exc.message}")
            pages.append(PageContent(page_number=i + 1, text=text, tables=tables.get(i, []), ocr_used=used_ocr))
        metadata = backend.metadata()
        metadata["extractor"] = backend.name
        return ExtractedDocument(pages=pages, metadata=metadata, warnings=warnings)
    finally:
        backend.close()
