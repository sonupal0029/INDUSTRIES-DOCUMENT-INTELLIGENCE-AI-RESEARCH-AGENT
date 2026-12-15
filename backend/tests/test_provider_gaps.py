"""Phase 14 coverage gap-fillers: the HTTP layer and the neural-embedder wrapper, tested with fakes (no network, no model download)."""
import asyncio
import functools
import sys
import types

import numpy as np
import pytest

httpx = pytest.importorskip("httpx")

from app.core.config import Settings
from app.embeddings.providers import EmbeddingUnavailable, HashingEmbedder, SentenceTransformerEmbedder, build_embedder
from app.llm.providers import HttpxPoster, ProviderError


def sync(fn):
    @functools.wraps(fn)
    def run(*a, **k):
        return asyncio.run(fn(*a, **k))
    return run


REAL_CLIENT = httpx.AsyncClient


def patch_client(monkeypatch, handler):
    real = REAL_CLIENT
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


@sync
async def test_post_json_returns_status_and_body(monkeypatch):
    seen = {}
    def handler(req):
        seen["auth"], seen["body"] = req.headers.get("x-test"), req.content
        return httpx.Response(200, json={"ok": True})
    patch_client(monkeypatch, handler)
    status, data = await HttpxPoster().post_json("https://x.test/a", {"x-test": "1"}, {"q": 1}, 5)
    assert (status, data) == (200, {"ok": True}) and seen["auth"] == "1" and b'"q"' in seen["body"]


@sync
async def test_post_json_non_json_body_becomes_an_error_dict(monkeypatch):
    patch_client(monkeypatch, lambda req: httpx.Response(502, text="<html>bad gateway</html>"))
    status, data = await HttpxPoster().post_json("https://x.test/a", {}, {}, 5)
    assert status == 502 and "bad gateway" in data["error"]


@sync
async def test_post_json_network_failure_is_a_provider_error_without_leaking_details(monkeypatch):
    def boom(req):
        raise httpx.ConnectError("secret-host-detail")
    patch_client(monkeypatch, boom)
    with pytest.raises(ProviderError) as e:
        await HttpxPoster().post_json("https://x.test/a", {"Authorization": "Bearer sk-secret"}, {}, 5)
    assert "ConnectError" in str(e.value) and "sk-secret" not in str(e.value)


@sync
async def test_stream_lines_yields_lines_and_raises_on_http_error(monkeypatch):
    patch_client(monkeypatch, lambda req: httpx.Response(200, text="data: a\n\ndata: b\n"))
    assert [l async for l in HttpxPoster().stream_lines("https://x.test/s", {}, {}, 5)] == ["data: a", "", "data: b"]
    patch_client(monkeypatch, lambda req: httpx.Response(429, text="slow down"))
    with pytest.raises(ProviderError, match="HTTP 429"):
        [l async for l in HttpxPoster().stream_lines("https://x.test/s", {}, {}, 5)]


def test_missing_httpx_gives_an_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "httpx", None)
    with pytest.raises(ProviderError, match="pip install httpx"):
        HttpxPoster._httpx()


class FakeST:
    def __init__(self, name, device=None):
        self.name, self.encoded = name, []
        self.tokenizer = types.SimpleNamespace(encode=lambda t, add_special_tokens=False: t.split())
        self.max_seq_length = 256

    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar):
        self.encoded.extend(texts)
        return [[float(len(t)), 0, 0, 0] for t in texts]


def install_fake(monkeypatch, cls=FakeST):
    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = cls
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)


def test_sentence_transformer_wrapper_applies_prefixes_and_shapes(monkeypatch):
    install_fake(monkeypatch)
    e = SentenceTransformerEmbedder("fake-model", query_prefix="query: ", document_prefix="passage: ")
    assert e.dim == 4 and e.max_tokens == 256 and e.name == "fake-model"
    docs = e.embed_documents(["aa", "bbb"])
    assert docs.shape == (2, 4) and docs.dtype == np.float32
    q = e.embed_query("cc")
    assert q.shape == (4,)
    assert e._model.encoded == ["passage: aa", "passage: bbb", "query: cc"]        # e5/bge-style prefixes reach the model
    assert e.embed_documents([]).shape == (0, 4) and e.token_count("one two three") == 3


def test_missing_package_and_failed_model_load_are_clear_errors(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingUnavailable, match="not installed"):
        SentenceTransformerEmbedder("m")
    class Broken(FakeST):
        def __init__(self, name, device=None):
            raise OSError("no internet")
    install_fake(monkeypatch, Broken)
    with pytest.raises(EmbeddingUnavailable, match="Could not load model 'm'"):
        SentenceTransformerEmbedder("m")


def test_build_embedder_chooses_by_provider(monkeypatch):
    assert isinstance(build_embedder(Settings(embedding_provider="local-hashing", embedding_dim=64)), HashingEmbedder)
    install_fake(monkeypatch)
    assert isinstance(build_embedder(Settings(embedding_provider="sentence-transformers", embedding_model="fake")), SentenceTransformerEmbedder)
    assert HashingEmbedder(64).token_count("x") is None
