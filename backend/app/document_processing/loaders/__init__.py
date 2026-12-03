"""Dispatcher: pick the loader that matches the file type."""
from __future__ import annotations

from app.core.config import Settings
from app.core.errors import ValidationFailure
from app.document_processing.loaders.docx_loader import load_docx
from app.document_processing.loaders.pdf_loader import load_pdf
from app.document_processing.loaders.tabular_loader import load_csv, load_xlsx
from app.document_processing.loaders.text_loader import load_txt
from app.document_processing.models import ExtractedDocument


def load_document(extension: str, data: bytes, settings: Settings) -> ExtractedDocument:
    if extension == "pdf":
        return load_pdf(data, ocr_enabled=settings.ocr_enabled, ocr_min_chars=settings.ocr_min_chars,
                        ocr_language=settings.ocr_language, tesseract_cmd=settings.tesseract_cmd)
    if extension == "docx":
        return load_docx(data)
    if extension == "txt":
        return load_txt(data)
    if extension == "csv":
        return load_csv(data)
    if extension == "xlsx":
        return load_xlsx(data)
    raise ValidationFailure(f"Unsupported file type: .{extension}")
