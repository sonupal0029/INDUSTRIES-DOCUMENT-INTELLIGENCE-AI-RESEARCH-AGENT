"""SQL implementations of the three storage ports (see ports.py). They return COPIES (plain pydantic objects), never ORM rows."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import delete, func, literal_column, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.errors import DuplicateDocument
from app.db.models import DocumentRow, HistoryRow, PageRow, ReportRow
from app.db.ports import HistoryEntry, ReportSummary
from app.db.sanitize import strip_nul
from app.document_processing.models import DocumentRecord, DocumentStatus, ExtractedDocument, PageContent
from app.reports.models import Report


def _row_values(r: DocumentRecord) -> dict:
    return dict(
        document_id=r.document_id, workspace_id=strip_nul(r.workspace_id), filename=strip_nul(r.filename)[:255], file_type=r.file_type,
        size_bytes=r.size_bytes, sha256=r.sha256, status=r.status.value, page_count=r.page_count, chunk_count=r.chunk_count,
        doc_type=r.doc_type, error=strip_nul(r.error), index_fingerprint=r.index_fingerprint, meta=strip_nul(r.metadata),
        uploaded_at=r.uploaded_at)


def _to_record(row: DocumentRow) -> DocumentRecord:
    return DocumentRecord(
        document_id=row.document_id, workspace_id=row.workspace_id, filename=row.filename, file_type=row.file_type,
        size_bytes=row.size_bytes, sha256=row.sha256, status=DocumentStatus(row.status), uploaded_at=row.uploaded_at,
        page_count=row.page_count, metadata=row.meta or {}, error=row.error, index_fingerprint=row.index_fingerprint,
        chunk_count=row.chunk_count, doc_type=row.doc_type)


class SqlDocumentRegistry:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def _duplicate(self, record: DocumentRecord) -> DuplicateDocument | None:
        existing = self.find_by_hash(record.workspace_id, record.sha256)
        if existing and existing.document_id != record.document_id:
            return DuplicateDocument(f"This file was already uploaded as '{existing.filename}'.", existing.document_id)
        return None

    def add(self, record: DocumentRecord) -> None:
        try:
            with self._sf.begin() as s:
                s.add(DocumentRow(**_row_values(record)))
        except IntegrityError:                      # the UNIQUE constraint decides, so two simultaneous uploads cannot both win
            dup = self._duplicate(record)
            if dup:
                raise dup from None
            raise

    def update(self, record: DocumentRecord) -> None:
        try:
            with self._sf.begin() as s:
                row = s.get(DocumentRow, record.document_id)
                if row is None:
                    raise KeyError(record.document_id)
                if row.workspace_id != record.workspace_id:
                    raise ValueError("A document cannot be moved to another workspace.")
                for key, value in _row_values(record).items():
                    setattr(row, key, value)
        except IntegrityError:
            dup = self._duplicate(record)
            if dup:
                raise dup from None
            raise

    def find_by_hash(self, workspace_id: str, sha256: str) -> DocumentRecord | None:
        with self._sf() as s:
            row = s.scalars(select(DocumentRow).where(DocumentRow.workspace_id == workspace_id, DocumentRow.sha256 == sha256)).first()
            return _to_record(row) if row else None

    def get(self, workspace_id: str, document_id: str) -> DocumentRecord | None:
        with self._sf() as s:
            row = s.scalars(select(DocumentRow).where(DocumentRow.workspace_id == workspace_id, DocumentRow.document_id == document_id)).first()
            return _to_record(row) if row else None

    def list(self, workspace_id: str) -> list[DocumentRecord]:
        with self._sf() as s:
            rows = s.scalars(select(DocumentRow).where(DocumentRow.workspace_id == workspace_id).order_by(DocumentRow.uploaded_at, DocumentRow.document_id))
            return [_to_record(r) for r in rows]

    def list_all(self) -> list[DocumentRecord]:
        with self._sf() as s:
            return [_to_record(r) for r in s.scalars(select(DocumentRow).order_by(DocumentRow.uploaded_at, DocumentRow.document_id))]

    def save_extraction(self, document_id: str, extracted: ExtractedDocument) -> None:
        with self._sf.begin() as s:
            row = s.get(DocumentRow, document_id)
            if row is None:
                raise KeyError(document_id)
            s.execute(delete(PageRow).where(PageRow.document_id == document_id))     # replace, never append
            s.add_all(PageRow(document_id=document_id, position=i, page_number=p.page_number, text=strip_nul(p.text),
                              tables=strip_nul(p.tables), ocr_used=p.ocr_used, logical=p.logical)
                      for i, p in enumerate(extracted.pages))
            row.extraction_meta = strip_nul({"metadata": extracted.metadata, "warnings": extracted.warnings})

    def get_extraction(self, workspace_id: str, document_id: str) -> ExtractedDocument | None:
        with self._sf() as s:
            row = s.scalars(select(DocumentRow).where(DocumentRow.workspace_id == workspace_id, DocumentRow.document_id == document_id)).first()
            if row is None or row.extraction_meta is None:
                return None
            pages = s.scalars(select(PageRow).where(PageRow.document_id == document_id).order_by(PageRow.position)).all()
            return ExtractedDocument(
                pages=[PageContent(page_number=p.page_number, text=p.text, tables=p.tables or [], ocr_used=p.ocr_used, logical=p.logical) for p in pages],
                metadata=row.extraction_meta.get("metadata", {}), warnings=row.extraction_meta.get("warnings", []))

    def delete(self, workspace_id: str, document_id: str) -> bool:
        with self._sf.begin() as s:
            row = s.scalars(select(DocumentRow).where(DocumentRow.workspace_id == workspace_id, DocumentRow.document_id == document_id)).first()
            if row is None:
                return False
            s.execute(delete(PageRow).where(PageRow.document_id == document_id))     # explicit: do not rely on ON DELETE CASCADE alone
            s.delete(row)
            return True


class SqlReportStore:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def save(self, workspace_id: str, report: Report) -> str:
        report_id = str(uuid.uuid4())
        with self._sf.begin() as s:
            s.add(ReportRow(report_id=report_id, workspace_id=workspace_id, kind=report.kind, title=strip_nul(report.title)[:300],
                            created_at=report.generated_at, source_count=len(report.sources),
                            body=strip_nul(report.model_dump(mode="json"))))
        return report_id

    def get(self, workspace_id: str, report_id: str) -> Report | None:
        with self._sf() as s:
            row = s.scalars(select(ReportRow).where(ReportRow.workspace_id == workspace_id, ReportRow.report_id == report_id)).first()
            return Report.model_validate(row.body) if row else None

    def list(self, workspace_id: str, limit: int = 50) -> list[ReportSummary]:
        with self._sf() as s:
            rows = s.scalars(select(ReportRow).where(ReportRow.workspace_id == workspace_id).order_by(ReportRow.created_at.desc()).limit(limit))
            return [ReportSummary(report_id=r.report_id, kind=r.kind, title=r.title, created_at=r.created_at, sources=r.source_count) for r in rows]

    def delete(self, workspace_id: str, report_id: str) -> bool:
        with self._sf.begin() as s:
            return s.execute(delete(ReportRow).where(ReportRow.workspace_id == workspace_id, ReportRow.report_id == report_id)).rowcount > 0


class SqlHistoryStore:
    def __init__(self, session_factory: sessionmaker[Session], max_per_workspace: int = 1000) -> None:
        self._sf = session_factory
        self._max = max_per_workspace

    def add(self, workspace_id: str, entry: HistoryEntry) -> str:
        entry_id = str(uuid.uuid4())
        with self._sf.begin() as s:
            s.add(HistoryRow(entry_id=entry_id, workspace_id=workspace_id, created_at=datetime.now(timezone.utc), question=strip_nul(entry.question),
                             intent=entry.intent, answer=strip_nul(entry.answer), found=entry.found, mode=entry.mode,
                             citations=strip_nul(entry.citations), caveats=strip_nul(entry.caveats)))
            s.flush()
            count = s.scalar(select(func.count()).select_from(HistoryRow).where(HistoryRow.workspace_id == workspace_id)) or 0
            if count > self._max:                  # keep the table bounded like the in-memory store: drop the oldest entries
                old = s.scalars(select(HistoryRow.entry_id).where(HistoryRow.workspace_id == workspace_id)
                                .order_by(HistoryRow.created_at).limit(count - self._max)).all()
                s.execute(delete(HistoryRow).where(HistoryRow.entry_id.in_(old)))
        return entry_id

    def list(self, workspace_id: str, limit: int = 50, offset: int = 0) -> list[HistoryEntry]:
        with self._sf() as s:
            query = select(HistoryRow).where(
                HistoryRow.workspace_id == workspace_id
            )

            if s.get_bind().dialect.name == "sqlite":
                query = query.order_by(
                    HistoryRow.created_at.desc(),
                    literal_column("rowid").desc(),
                )
            else:
                query = query.order_by(
                    HistoryRow.created_at.desc(),
                    HistoryRow.entry_id,
                )

            rows = s.scalars(query.limit(limit).offset(offset))
            return [
                HistoryEntry(
                    entry_id=r.entry_id,
                    workspace_id=r.workspace_id,
                    created_at=r.created_at,
                    question=r.question,
                    intent=r.intent,
                    answer=r.answer,
                    found=r.found,
                    mode=r.mode,
                    citations=r.citations or [],
                    caveats=r.caveats or [],
                )
                for r in rows
            ]
    def clear(self, workspace_id: str) -> int:
        with self._sf.begin() as s:
            return s.execute(delete(HistoryRow).where(HistoryRow.workspace_id == workspace_id)).rowcount or 0
