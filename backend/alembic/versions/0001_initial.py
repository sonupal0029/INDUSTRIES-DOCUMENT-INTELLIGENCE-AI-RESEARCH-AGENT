"""initial schema: documents, document_pages, reports, qa_history

Revision ID: 0001_initial
Revises:
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
STATUSES = ("uploaded", "processing", "extracted", "indexed", "failed")


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column("document_id", sa.String(36), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("file_type", sa.String(16), nullable=False),
        sa.Column("size_bytes", sa.BigInteger, nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("page_count", sa.Integer),
        sa.Column("chunk_count", sa.Integer),
        sa.Column("doc_type", sa.String(32)),
        sa.Column("error", sa.Text),
        sa.Column("index_fingerprint", sa.String(128)),
        sa.Column("metadata", JSON, nullable=False),
        sa.Column("extraction_meta", JSON),
        sa.Column("uploaded_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("workspace_id", "sha256", name="uq_documents_workspace_sha"),
        sa.CheckConstraint("status IN ('" + "','".join(STATUSES) + "')", name="ck_documents_status"),
    )
    op.create_index("ix_documents_workspace_uploaded", "documents", ["workspace_id", "uploaded_at"])

    op.create_table(
        "document_pages",
        sa.Column("document_id", sa.String(36), sa.ForeignKey("documents.document_id", ondelete="CASCADE"), primary_key=True),
        sa.Column("position", sa.Integer, primary_key=True),
        sa.Column("page_number", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("tables", JSON, nullable=False),
        sa.Column("ocr_used", sa.Boolean, nullable=False),
        sa.Column("logical", sa.Boolean, nullable=False),
    )

    op.create_table(
        "reports",
        sa.Column("report_id", sa.String(36), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("title", sa.String(300), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source_count", sa.Integer, nullable=False),
        sa.Column("body", JSON, nullable=False),
    )
    op.create_index("ix_reports_workspace_created", "reports", ["workspace_id", "created_at"])

    op.create_table(
        "qa_history",
        sa.Column("entry_id", sa.String(36), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("question", sa.Text, nullable=False),
        sa.Column("intent", sa.String(32), nullable=False),
        sa.Column("answer", sa.Text, nullable=False),
        sa.Column("found", sa.Boolean, nullable=False),
        sa.Column("mode", sa.String(32), nullable=False),
        sa.Column("citations", JSON, nullable=False),
        sa.Column("caveats", JSON, nullable=False),
    )
    op.create_index("ix_history_workspace_created", "qa_history", ["workspace_id", "created_at"])


def downgrade() -> None:
    op.drop_table("qa_history")
    op.drop_table("reports")
    op.drop_table("document_pages")
    op.drop_table("documents")
