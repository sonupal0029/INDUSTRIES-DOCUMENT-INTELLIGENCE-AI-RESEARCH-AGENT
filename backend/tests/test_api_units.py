"""Framework-free parts of the API layer (these run without FastAPI)."""
import pytest

from app.api.errors import error_payload, internal_error_payload, status_for
from app.api.uploads import read_limited
from app.core import errors as E
from tests.conftest import run


@pytest.mark.parametrize("exc,code", [
    (E.AuthenticationError("x"), 401), (E.NotFoundError("x"), 404), (E.DuplicateDocument("x", "id1"), 409),
    (E.ValidationFailure("x"), 422), (E.ProcessingError("x"), 422), (E.RateLimitExceeded("x", 5), 429),
    (E.ProviderError("x"), 502), (E.VectorStoreError("x"), 503), (E.EmbeddingUnavailable("x"), 503),
    (E.OCRUnavailable("x"), 503), (E.AppError("x"), 400)])
def test_status_mapping(exc, code):
    assert status_for(exc) == code


def test_payload_extras():
    code, body, headers = error_payload(E.DuplicateDocument("dup", "id1"), "rid")
    assert (code, body["existing_document_id"], body["request_id"], body["error"]) == (409, "id1", "rid", "DuplicateDocument")
    assert error_payload(E.RateLimitExceeded("slow", 7), None)[2] == {"Retry-After": "7"}
    assert "WWW-Authenticate" in error_payload(E.AuthenticationError("no"), None)[2]


def test_internal_error_reveals_nothing():
    body = internal_error_payload("rid")
    assert set(body) == {"error", "detail", "request_id"} and "Traceback" not in str(body)


class Reader:
    def __init__(self, data):
        self.data, self.pos, self.reads = data, 0, 0

    async def read(self, size=-1):
        self.reads += 1
        chunk, self.pos = self.data[self.pos:self.pos + size], self.pos + size
        return chunk


def test_read_limited_returns_small_files():
    assert run(read_limited(Reader(b"x" * 2500), 10_000, chunk_size=1000)) == b"x" * 2500


def test_read_limited_stops_early_on_huge_files():
    r = Reader(b"x" * 1_000_000)
    with pytest.raises(E.ValidationFailure, match="too large"):
        run(read_limited(r, 3000, chunk_size=1000))
    assert r.reads == 4                       # stopped after 4 KB, did not read the whole megabyte


def test_exactly_at_limit_is_allowed():
    assert len(run(read_limited(Reader(b"x" * 3000), 3000, chunk_size=1000))) == 3000
