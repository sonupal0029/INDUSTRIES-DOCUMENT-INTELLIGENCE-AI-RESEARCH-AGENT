"""IngestionService: validate -> de-duplicate -> extract -> clean -> record status."""
from __future__ import annotations

import logging

from app.core.config import Settings, get_settings
from app.core.errors import AppError, DuplicateDocument, ProcessingError
from app.document_processing.cleaning import clean_document
from app.document_processing.loaders import load_document
from app.document_processing.models import DocumentRecord, DocumentStatus, ExtractedDocument
from app.db.ports import DocumentRegistry
from app.document_processing.validation import validate_upload

log = logging.getLogger(__name__)


def build_metadata(extracted: ExtractedDocument) -> dict:
    """Facts about the document computed from what we extracted (not guessed)."""
    text = extracted.full_text
    return {
        **extracted.metadata,
        "page_count": extracted.page_count,
        "word_count": len(text.split()),
        "char_count": len(text),
        "table_count": sum(len(p.tables) for p in extracted.pages),
        "ocr_pages": [p.page_number for p in extracted.pages if p.ocr_used],
        "empty_pages": [p.page_number for p in extracted.pages if not p.text.strip()],
        "logical_pages": any(p.logical for p in extracted.pages),
        "warnings": extracted.warnings,
    }


class IngestionService:
    def __init__(self, registry: DocumentRegistry, settings: Settings | None = None):
        self.registry = registry
        self.settings = settings or get_settings()

    def ingest(self, workspace_id: str, filename: str, data: bytes) -> DocumentRecord:
        """Process one file. Validation problems and duplicates raise; extraction problems
        are stored on the record (status=failed, error=...) so the UI can show them."""
        s = self.settings
        valid = validate_upload(filename, data, s.allowed_extensions, s.max_upload_bytes)
        existing = self.registry.find_by_hash(workspace_id, valid.sha256)
        if existing:
            raise DuplicateDocument(
                f"This file was already uploaded as '{existing.filename}'.",
                existing.document_id,
            )

        record = DocumentRecord(
            workspace_id=workspace_id,
            filename=valid.filename,
            file_type=valid.extension,
            size_bytes=valid.size_bytes,
            sha256=valid.sha256,
        )
        self.registry.add(record)

        record.status = DocumentStatus.PROCESSING
        self.registry.update(record)

        try:
            extracted = clean_document(load_document(valid.extension, data, s))
            if not extracted.full_text.strip():
                raise ProcessingError(
                    "No text could be extracted. If this is a scanned document, "
                    "install Tesseract and set TESSERACT_CMD."
                )

            record.page_count = extracted.page_count
            record.metadata = build_metadata(extracted)
            self.registry.save_extraction(record.document_id, extracted)
            record.status = DocumentStatus.EXTRACTED

        except AppError as exc:
            record.status = DocumentStatus.FAILED
            record.error = exc.message
            log.warning("Extraction failed for %s: %s", valid.filename, exc.message)

        except Exception as exc:  # never let one bad file crash the service
            record.status = DocumentStatus.FAILED
            record.error = f"Unexpected error: {type(exc).__name__}"
            log.exception("Unexpected failure while processing %s", valid.filename)

        self.registry.update(record)
        return record
