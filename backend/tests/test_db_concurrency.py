"""The claim 'the database constraint is the real lock' tested with real threads: N simultaneous uploads of ONE file -> exactly one wins."""
import threading

import pytest

from app.core.errors import DuplicateDocument
from tests.db_support import PG_URL, HAS_SQLALCHEMY, needs_sqlalchemy
from tests.registry_contract import rec


def make(backend, tmp_path):
    from app.db.models import Base
    from app.db.session import make_engine, make_session_factory
    from app.db.sql import SqlDocumentRegistry

    if backend == "sqlite":
        engine = make_engine(f"sqlite:///{tmp_path / 'c.db'}")
    else:
        engine = make_engine(PG_URL, pool_size=10)
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return engine, SqlDocumentRegistry(make_session_factory(engine))


@pytest.mark.parametrize("backend", [pytest.param("sqlite", marks=needs_sqlalchemy),
                                     pytest.param("postgres", marks=pytest.mark.skipif(not (HAS_SQLALCHEMY and PG_URL), reason="TEST_DATABASE_URL not set"))])
def test_simultaneous_uploads_of_the_same_file_only_one_wins(backend, tmp_path):
    engine, reg = make(backend, tmp_path)
    n, barrier, results = 8, threading.Barrier(8), []

    def worker(i):
        barrier.wait()                                       # everybody starts at the same instant
        try:
            reg.add(rec("w1", f"copy{i}.pdf", "a" * 64))
            results.append("ok")
        except DuplicateDocument as exc:
            results.append(("dup", exc.existing_document_id))
        except Exception as exc:                             # SQLite may report 'database is locked' under contention: not a duplicate, not a win
            results.append(("error", type(exc).__name__))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    [t.start() for t in threads], [t.join() for t in threads]
    wins = results.count("ok")
    stored = reg.list("w1")
    assert len(stored) == 1, results                        # never two copies, whatever else happened
    if backend == "postgres":
        assert wins == 1 and all(r[0] == "dup" and r[1] == stored[0].document_id for r in results if r != "ok"), results
    else:
        assert wins == 1 and all(r == "ok" or r[0] in ("dup", "error") for r in results), results
    engine.dispose()
