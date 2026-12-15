"""The Alembic migration must produce exactly the schema the models describe (no 'drift'), on SQLite and on PostgreSQL."""
from pathlib import Path

import pytest

from tests.db_support import PG_URL, HAS_ALEMBIC, HAS_SQLALCHEMY, needs_alembic

pytestmark = needs_alembic
BACKEND = Path(__file__).resolve().parents[1]


def alembic_config(url: str):
    from alembic.config import Config

    cfg = Config(str(BACKEND / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


@pytest.fixture(params=[pytest.param("sqlite", id="sqlite"),
                        pytest.param("postgres", id="postgres", marks=pytest.mark.skipif(not (HAS_SQLALCHEMY and PG_URL), reason="TEST_DATABASE_URL not set"))])
def target(request, tmp_path):
    """A database with NO tables at all. Returns (url, engine)."""
    from sqlalchemy import text
    from sqlalchemy.engine import make_url

    from app.db.session import make_engine, normalize_url

    if request.param == "sqlite":
        url = f"sqlite:///{tmp_path / 'mig.db'}"
    else:
        assert "test" in (make_url(PG_URL).database or "").lower()
        url = PG_URL
    engine = make_engine(url)
    if request.param == "postgres":
        with engine.begin() as c:
            c.execute(text("DROP SCHEMA public CASCADE"))
            c.execute(text("CREATE SCHEMA public"))
    yield url, engine
    engine.dispose()


def test_expected_revision_is_the_newest_migration():
    from alembic.script import ScriptDirectory

    from app.db.session import EXPECTED_REVISION

    script = ScriptDirectory.from_config(alembic_config("sqlite://"))
    assert script.get_heads() == [EXPECTED_REVISION]


def test_upgrade_creates_exactly_the_schema_of_the_models(target):
    from alembic import command
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from app.db.models import Base

    url, engine = target
    command.upgrade(alembic_config(url), "head")
    with engine.connect() as conn:
        ctx = MigrationContext.configure(conn, opts={"compare_type": True})
        diff = compare_metadata(ctx, Base.metadata)
    assert diff == [], f"models and migration disagree: {diff}"


def test_downgrade_removes_everything_and_upgrade_is_repeatable(target):
    from alembic import command
    from sqlalchemy import inspect

    url, engine = target
    cfg = alembic_config(url)
    command.upgrade(cfg, "head")
    assert {"documents", "document_pages", "reports", "qa_history"} <= set(inspect(engine).get_table_names())
    command.downgrade(cfg, "base")
    assert not ({"documents", "document_pages", "reports", "qa_history"} & set(inspect(engine).get_table_names()))
    command.upgrade(cfg, "head")
    assert "documents" in inspect(engine).get_table_names()


def test_migrated_database_works_with_the_real_registry(target):
    from alembic import command

    from app.db.session import make_session_factory
    from app.db.sql import SqlDocumentRegistry
    from tests.registry_contract import extraction, rec

    url, engine = target
    command.upgrade(alembic_config(url), "head")
    reg = SqlDocumentRegistry(make_session_factory(engine))
    r = rec()
    reg.add(r)
    reg.save_extraction(r.document_id, extraction())
    assert reg.get_extraction("w1", r.document_id).pages[0].tables
    assert reg.delete("w1", r.document_id) and reg.get_extraction("w1", r.document_id) is None


def test_application_refuses_an_unmigrated_postgres_database(target):
    from alembic import command

    from app.core.config import Settings
    from app.core.errors import DependencyMissing
    from app.db.factory import build_persistence

    url, engine = target
    settings = Settings(database_url=url)
    if engine.dialect.name == "sqlite":
        build_persistence(settings)                         # SQLite is convenience mode: tables are created for you
        return
    with pytest.raises(DependencyMissing, match="alembic upgrade head"):
        build_persistence(settings)                         # PostgreSQL: must be migrated first
    command.upgrade(alembic_config(url), "head")
    build_persistence(settings)                             # now it starts


def test_offline_sql_for_postgres_is_generated_without_a_connection(capsys):
    from alembic import command

    command.upgrade(alembic_config("postgresql://u:p@nowhere.invalid:5432/x"), "head", sql=True)
    sql = capsys.readouterr().out
    assert "CREATE TABLE documents" in sql and "JSONB" in sql and "uq_documents_workspace_sha" in sql and "ON DELETE CASCADE" in sql
