"""Alembic environment. The URL comes from DATABASE_URL (environment or .env) - never from a file in git."""
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Engine

from app.core.config import get_settings
from app.db.models import Base
from app.db.session import make_engine, normalize_url

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _url() -> str:
    url = config.get_main_option("sqlalchemy.url") or get_settings().database_url      # tests may inject a URL; normally it is DATABASE_URL
    if not url:
        raise SystemExit("DATABASE_URL is not set. Put it in .env, e.g. DATABASE_URL=postgresql://user:password@localhost:5432/edi")
    return normalize_url(url)


def run_migrations_offline() -> None:
    """Emit the SQL as text (alembic upgrade head --sql) without connecting."""
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True, dialect_opts={"paramstyle": "named"}, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine: Engine = make_engine(_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata, compare_type=True,
                          render_as_batch=connection.dialect.name == "sqlite")        # SQLite cannot ALTER most things: batch mode copies the table
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
