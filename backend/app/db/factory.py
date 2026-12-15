"""Build SQL stores lazily, only when a database is configured."""
from __future__ import annotations

import logging

from app.core.config import Settings
from app.core.errors import DependencyMissing

log = logging.getLogger(__name__)


def current_revision(engine) -> str | None:
    """Return the Alembic revision stored in the database, if present."""
    from sqlalchemy import inspect, text

    if "alembic_version" not in inspect(engine).get_table_names():
        return None

    with engine.connect() as conn:
        return conn.execute(text("SELECT version_num FROM alembic_version")).scalar()


def ensure_schema(engine) -> None:
    """Create SQLite tables directly; require migrations for other databases."""
    from app.db.models import Base
    from app.db.session import EXPECTED_REVISION

    if engine.dialect.name == "sqlite":
        Base.metadata.create_all(engine)
        return

    rev = current_revision(engine)
    if rev != EXPECTED_REVISION:
        raise DependencyMissing(
            f"The database schema is at revision {rev!r}, this version of the "
            f"application needs {EXPECTED_REVISION!r}. Run: alembic upgrade head"
        )


def build_persistence(settings: Settings):
    """Construct SQL-backed document, report, and history stores."""
    from app.db.session import make_engine, make_session_factory
    from app.db.sql import SqlDocumentRegistry, SqlHistoryStore, SqlReportStore

    engine = make_engine(settings.database_url, settings.db_pool_size)
    ensure_schema(engine)
    session_factory = make_session_factory(engine)

    log.info("Persistence: %s database", engine.dialect.name)
    return (
        SqlDocumentRegistry(session_factory),
        SqlReportStore(session_factory),
        SqlHistoryStore(session_factory),
    )
