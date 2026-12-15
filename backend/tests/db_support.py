"""Helpers for tests that need a real SQL database. SQLite always (if SQLAlchemy is installed); PostgreSQL when TEST_DATABASE_URL is set."""
import importlib.util
import os

import pytest

HAS_SQLALCHEMY = importlib.util.find_spec("sqlalchemy") is not None
HAS_ALEMBIC = importlib.util.find_spec("alembic") is not None
PG_URL = os.environ.get("TEST_DATABASE_URL")

needs_sqlalchemy = pytest.mark.skipif(not HAS_SQLALCHEMY, reason="sqlalchemy is not installed")
needs_alembic = pytest.mark.skipif(not (HAS_SQLALCHEMY and HAS_ALEMBIC), reason="sqlalchemy/alembic are not installed")


def sql_backends():
    """pytest params: sqlite, plus postgres when TEST_DATABASE_URL is set (it must point at a database whose name contains 'test')."""
    params = [pytest.param("sqlite", marks=needs_sqlalchemy, id="sqlite")]
    params.append(pytest.param("postgres", marks=pytest.mark.skipif(not (HAS_SQLALCHEMY and PG_URL), reason="TEST_DATABASE_URL not set"), id="postgres"))
    return params


def fresh_sql(backend: str, tmp_path=None):
    """Return (engine, session_factory) with EMPTY tables. Refuses to wipe a PostgreSQL database that does not look like a test database."""
    from app.db.models import Base
    from app.db.session import make_engine, make_session_factory

    if backend == "sqlite":
        engine = make_engine("sqlite://")
    else:
        assert "test" in PG_URL.rsplit("/", 1)[-1].lower(), "TEST_DATABASE_URL must point at a database with 'test' in its name: tables are dropped!"
        engine = make_engine(PG_URL)
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return engine, make_session_factory(engine)
