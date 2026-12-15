"""SQLAlchemy 2.0 table definitions. These classes are the ONE place that describes the database layout;
Alembic compares them with the real database to create migrations (see alembic/versions)."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, BigInteger, Boolean, CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator

# JSONB on PostgreSQL (indexable, binary), plain JSON on SQLite.
JsonType = JSON().with_variant(JSONB(), "postgresql")


class UtcDateTime(TypeDecorator):
    """Always timezone-aware UTC in Python. PostgreSQL keeps the zone itself; SQLite drops it, so we put it back when reading."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect):
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)

    def process_result_value(self, value: datetime | None, dialect):
        if value is None:
            return None
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


class Base(DeclarativeBase):
    pass


STATUSES = ("uploaded", "processing", "extracted", "indexed", "failed")


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("workspace_id", "sha256", name="uq_documents_workspace_sha"),     # one copy of a file per workspace
        CheckConstraint("status IN ('" + "','".join(STATUSES) + "')", name="ck_documents_status"),
        Index("ix_documents_workspace_uploaded", "workspace_id", "uploaded_at"),
    )

    document_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(16), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    page_count: Mapped[int | None] = mapped_column(Integer)
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    doc_type: Mapped[str | None] = mapped_column(String(32))
    error: Mapped[str | None] = mapped_column(Text)
    index_fingerprint: Mapped[str | None] = mapped_column(String(128))
    meta: Mapped[dict] = mapped_column("metadata", JsonType, nullable=False, default=dict)       # attribute `metadata` is reserved by SQLAlchemy
    extraction_meta: Mapped[dict | None] = mapped_column(JsonType)                                # None = no extraction saved yet
    uploaded_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False)


class PageRow(Base):
    __tablename__ = "document_pages"

    document_id: Mapped[str] = mapped_column(String(36), ForeignKey("documents.document_id", ondelete="CASCADE"), primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)                # reading order inside the document
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    tables: Mapped[list] = mapped_column(JsonType, nullable=False, default=list)
    ocr_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    logical: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class ReportRow(Base):
    __tablename__ = "reports"
    __table_args__ = (Index("ix_reports_workspace_created", "workspace_id", "created_at"),)

    report_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False)
    source_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    body: Mapped[dict] = mapped_column(JsonType, nullable=False)


class HistoryRow(Base):
    __tablename__ = "qa_history"
    __table_args__ = (Index("ix_history_workspace_created", "workspace_id", "created_at"),)

    entry_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime, nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[str] = mapped_column(String(32), nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    found: Mapped[bool] = mapped_column(Boolean, nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    citations: Mapped[list] = mapped_column(JsonType, nullable=False, default=list)
    caveats: Mapped[list] = mapped_column(JsonType, nullable=False, default=list)
