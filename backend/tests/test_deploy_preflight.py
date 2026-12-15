"""Phase 15: pre-flight checks and the container entrypoint (everything that can be tested without a Docker daemon)."""
import sqlite3

import pytest

import docker_entrypoint as ep
from app.core.config import Settings
from app.core.preflight import check, errors

GOOD = dict(api_keys="k" * 32 + ":acme", database_url="postgresql://u:pw@db/edi", cors_origins="https://docs.example.com", ocr_enabled=False)


def msgs(s, **kw):
    return [str(p) for p in check(s, which=lambda name: kw.get("tesseract"))]


def test_a_correct_production_config_has_no_problems():
    assert check(Settings(**GOOD)) == []


@pytest.mark.parametrize("change, fragment", [
    ({"api_keys": ""}, "API_KEYS is empty"),
    ({"api_keys": "short:acme"}, "malformed"),
    ({"api_keys": "nokey"}, "malformed"),
    ({"allow_anonymous_dev": True}, "ALLOW_ANONYMOUS_DEV"),
    ({"database_url": None}, "DATABASE_URL is empty"),
    ({"llm_provider": "openai", "llm_model": "m"}, "needs LLM_API_KEY"),
    ({"llm_provider": "ollama"}, "LLM_MODEL is empty"),
    ({"vector_backend": "qdrant", "qdrant_url": ""}, "QDRANT_URL"),
])
def test_each_dangerous_setting_is_an_error(change, fragment):
    problems = check(Settings(**{**GOOD, **change}))
    assert any(fragment in p.message and p.severity == "error" for p in problems), [str(p) for p in problems]


@pytest.mark.parametrize("change, fragment", [
    ({"api_keys": "k" * 18 + ":acme"}, "shorter than"),
    ({"cors_origins": "*"}, "'*'"),
    ({"cors_origins": "http://app.example.com"}, "https://"),
    ({"database_url": "sqlite:///./x.db"}, "SQLite"),
    ({"rate_limit_per_minute": 0}, "RATE_LIMIT"),
    ({"ocr_enabled": True}, "Tesseract"),
])
def test_softer_problems_are_warnings_not_errors(change, fragment):
    problems = check(Settings(**{**GOOD, **change}), which=lambda n: None)
    hit = [p for p in problems if fragment in p.message]
    assert hit and all(p.severity == "warning" for p in hit)
    assert errors(problems) == []


def test_localhost_http_origin_and_installed_tesseract_are_fine():
    assert check(Settings(**{**GOOD, "cors_origins": "http://localhost:8080", "ocr_enabled": True}), which=lambda n: "/usr/bin/tesseract") == []


def test_secrets_never_appear_in_problem_messages():
    s = Settings(**{**GOOD, "api_keys": "SECRETSECRETSECRET:bad ws", "llm_provider": "openai", "llm_api_key": None})
    assert "SECRETSECRET" not in " ".join(msgs(s))


# ---------------------------------------------------------------- entrypoint
class FakeExec:
    def __init__(self):
        self.calls = []

    def __call__(self, prog, argv):
        self.calls.append((prog, argv))


def patch_settings(monkeypatch, **kw):
    s = Settings(**{**GOOD, "database_url": "sqlite:///x.db", **kw})
    monkeypatch.setattr("app.core.config.get_settings", lambda: s)
    return s


def test_main_launches_uvicorn_single_worker_with_proxy_headers(monkeypatch):
    patch_settings(monkeypatch)
    ex = FakeExec()
    assert ep.main({"PORT": "9000"}, ex) == 0
    prog, argv = ex.calls[0]
    assert prog == "uvicorn" and "--factory" in argv and "app.main:create_app" in argv and argv[argv.index("--port") + 1] == "9000"
    assert "--proxy-headers" in argv and "--workers" not in argv


def test_main_refuses_to_start_on_an_unsafe_config(monkeypatch, capsys):
    patch_settings(monkeypatch, api_keys="")
    ex = FakeExec()
    assert ep.main({}, ex) == 1 and ex.calls == []
    assert "Refusing to start" in capsys.readouterr().err


def test_preflight_off_is_an_explicit_override(monkeypatch):
    patch_settings(monkeypatch, api_keys="")
    ex = FakeExec()
    assert ep.main({"PREFLIGHT": "off"}, ex) == 0 and ex.calls


def test_more_than_one_worker_is_refused(monkeypatch, capsys):
    patch_settings(monkeypatch)
    ex = FakeExec()
    assert ep.main({"WEB_CONCURRENCY": "4"}, ex) == 1 and ex.calls == [] and "WEB_CONCURRENCY" in capsys.readouterr().err


def test_postgres_url_triggers_wait_then_migrate_in_that_order(monkeypatch):
    patch_settings(monkeypatch, database_url="postgresql://u:pw@db/edi")
    order = []
    monkeypatch.setattr(ep, "wait_for_database", lambda url: order.append("wait"))
    monkeypatch.setattr(ep, "run_migrations", lambda url=None: order.append("migrate"))
    ex = FakeExec()
    ep.main({}, ex)
    assert order == ["wait", "migrate"] and ex.calls


def test_sqlite_url_skips_wait_and_alembic(monkeypatch):
    patch_settings(monkeypatch, database_url="sqlite:///x.db")
    monkeypatch.setattr(ep, "wait_for_database", lambda url: pytest.fail("must not wait"))
    monkeypatch.setattr(ep, "run_migrations", lambda url=None: pytest.fail("must not migrate"))
    ep.main({}, FakeExec())


def test_wait_for_database_retries_then_succeeds():
    attempts, slept = [], []
    def connect():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("not yet")
    t = [0.0]
    ep.wait_for_database("x", 60, connect, sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)), clock=lambda: t[0])
    assert len(attempts) == 3 and slept == [2, 2]


def test_wait_for_database_gives_up_without_leaking_the_password():
    t = [0.0]
    def connect():
        raise ConnectionError("password=hunter2 refused")
    with pytest.raises(SystemExit) as e:
        ep.wait_for_database("postgresql://u:hunter2@db/x", 5, connect, sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0])
    assert "not reachable" in str(e.value) and "hunter2" not in str(e.value) and "ConnectionError" in str(e.value)


def test_real_wait_connects_to_a_real_sqlite_file(tmp_path):
    ep.wait_for_database(f"sqlite:///{tmp_path / 'ok.db'}", 5)


def test_run_migrations_really_creates_the_schema(tmp_path):
    db = tmp_path / "m.db"
    ep.run_migrations(f"sqlite:///{db}")
    tables = {r[0] for r in sqlite3.connect(db).execute("select name from sqlite_master")}
    assert {"alembic_version", "documents", "document_pages", "reports", "qa_history"} <= tables
    ep.run_migrations(f"sqlite:///{db}")                      # running twice (every container restart) is harmless
