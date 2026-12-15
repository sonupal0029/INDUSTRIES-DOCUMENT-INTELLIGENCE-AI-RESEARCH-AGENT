"""Container start-up: pre-flight checks -> wait for the database -> apply migrations -> run the API.

Written in Python (not a shell script) so it behaves the same whatever line endings Windows Git gave the file.
Environment: PREFLIGHT=off skips the checks (not recommended); PORT (default 8000); WEB_CONCURRENCY must stay 1 - see the README."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def wait_for_database(url: str, timeout_s: float = 60.0, connect=None, sleep=time.sleep, clock=time.monotonic) -> None:
    """The database container may be 'started' but not yet accepting connections. Retry, then give up with a clear message."""
    if connect is None:
        from app.db.session import make_engine

        def connect():
            engine = make_engine(url, 1)
            try:
                with engine.connect():
                    pass
            finally:
                engine.dispose()
    deadline, last = clock() + timeout_s, None
    while True:
        try:
            connect()
            return
        except Exception as exc:
            last = exc
            if clock() >= deadline:
                raise SystemExit(f"Database not reachable after {timeout_s:.0f}s: {type(last).__name__}") from last      # the message must not echo the URL (it holds the password)
            sleep(2)


def run_migrations(url: str | None = None) -> None:
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(HERE / "alembic.ini"))
    cfg.set_main_option("script_location", str(HERE / "alembic"))
    if url:
        cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    command.upgrade(cfg, "head")


def main(env=os.environ, execvp=os.execvp) -> int:
    from app.core.config import get_settings
    from app.core.preflight import check, errors

    settings = get_settings()
    if env.get("PREFLIGHT", "strict").lower() != "off":
        problems = check(settings)
        for p in problems:
            print(p, file=sys.stderr)
        if errors(problems):
            print("Refusing to start: fix the errors above (or set PREFLIGHT=off to override at your own risk).", file=sys.stderr)
            return 1
    if env.get("WEB_CONCURRENCY", "1") != "1":
        print("[ERROR] WEB_CONCURRENCY must be 1: the in-memory search index and rate limiter are per process.", file=sys.stderr)
        return 1
    if settings.database_url and not settings.database_url.startswith("sqlite"):
        wait_for_database(settings.database_url)
        run_migrations()
    port = env.get("PORT", "8000")
    execvp("uvicorn", ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", port,
                       "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header"])
    return 0                                           # only reached by a fake execvp in tests


if __name__ == "__main__":
    sys.exit(main())
