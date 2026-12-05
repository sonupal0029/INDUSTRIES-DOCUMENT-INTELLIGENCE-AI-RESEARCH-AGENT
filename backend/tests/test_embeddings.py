import numpy as np
import pytest

from app.core.config import Settings
from app.core.errors import EmbeddingUnavailable
from app.document_processing.chunking import ChunkingConfig, chunk_document
from app.document_processing.models import Chunk, ExtractedDocument, PageContent
from app.embeddings.providers import Embedder, HashingEmbedder, SentenceTransformerEmbedder, build_embedder
from app.embeddings.service import (IndexingConfig, chunks_exceeding, cosine_similarity, embed_chunks, needs_reindex,
                                    prepare_points, top_k)


@pytest.fixture(scope="module")
def emb():
    return HashingEmbedder(512)


def test_shape_dtype_and_unit_length(emb):
    v = emb.embed_documents(["Invoices are payable within 45 days.", "Either party may terminate."])
    assert v.shape == (2, 512) and v.dtype == np.float32 and emb.dim == 512
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_deterministic(emb):
    t = ["Payment terms are net 30."]
    assert np.array_equal(emb.embed_documents(t), emb.embed_documents(t))


def test_similar_text_scores_higher_than_unrelated(emb):
    q = emb.embed_query("when must invoices be paid")
    related = emb.embed_documents(["Invoices must be paid within 45 days."])[0]
    unrelated = emb.embed_documents(["The leave policy gives 18 days of holiday per year."])[0]
    assert cosine_similarity(q, related) > cosine_similarity(q, unrelated)


def test_hashing_embedder_is_lexical_not_semantic(emb):
    """Documents the limitation: a synonym with no shared words scores zero."""
    q = emb.embed_query("cancel the contract")
    d = emb.embed_documents(["Either party may terminate this Agreement."])[0]
    assert cosine_similarity(q, d) == 0.0


def test_empty_input_and_empty_text(emb):
    assert emb.embed_documents([]).shape == (0, 512)
    assert not np.any(emb.embed_documents([""])[0])


def test_cosine_similarity_basics():
    a = np.array([1.0, 0.0])
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, np.array([0.0, 1.0])) == 0.0
    assert cosine_similarity(a, np.zeros(2)) == 0.0
    assert cosine_similarity(a, -a) == pytest.approx(-1.0)


def test_top_k_orders_by_similarity():
    m = np.array([[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]])
    assert [i for i, _ in top_k(np.array([1.0, 0.1]), m, 2)] == [0, 1]
    assert top_k(np.array([1.0, 0.0]), np.zeros((0, 2))) == []


def _chunks():
    d = ExtractedDocument(pages=[PageContent(page_number=1, text="Payment Terms\nPay within 45 days.\nTermination\nGive 60 days notice."),
                                 PageContent(page_number=2, text="   ")])
    return chunk_document(d, document_id="d1", workspace_id="w1", document_name="c.pdf", config=ChunkingConfig("structure", 400, 50))


def test_embed_chunks_batches_and_matches_chunk_count(emb):
    chunks = _chunks()
    assert embed_chunks(chunks, emb, batch_size=1).shape == (len(chunks), 512)
    assert embed_chunks([], emb).shape == (0, 512)


def test_embedding_uses_context_header(emb):
    c = _chunks()[0]
    with_ctx = embed_chunks([c], emb)[0]
    without = emb.embed_documents([c.text])[0]
    assert not np.array_equal(with_ctx, without)


def test_prepare_points_have_ids_vectors_and_filterable_payload(emb):
    chunks = _chunks()
    pts = prepare_points(chunks, embed_chunks(chunks, emb))
    assert len(pts) == len(chunks)
    p = pts[0]
    assert p.id == chunks[0].chunk_id and len(p.vector) == 512
    assert {"workspace_id", "document_id", "page_number", "text", "section"} <= p.payload.keys()


def test_prepare_points_skips_zero_vectors_and_checks_lengths():
    c = Chunk(chunk_id="1", document_id="d", workspace_id="w", document_name="a", chunk_index=0, page_number=1,
              char_start=0, char_end=1, text="x")
    assert prepare_points([c], np.zeros((1, 4), dtype=np.float32)) == []
    with pytest.raises(ValueError):
        prepare_points([c], np.zeros((2, 4)))


def test_reindex_detected_when_chunking_or_model_changes():
    base = IndexingConfig(ChunkingConfig("structure", 900, 120), "local-hashing-1024", 1024)
    assert not needs_reindex(base.fingerprint, base)
    assert needs_reindex(None, base)
    assert needs_reindex(base.fingerprint, IndexingConfig(ChunkingConfig("structure", 600, 120), "local-hashing-1024", 1024))
    assert needs_reindex(base.fingerprint, IndexingConfig(base.chunking, "all-MiniLM-L6-v2", 384))


class FakeLimitedEmbedder(Embedder):
    name, dim, max_tokens = "fake", 2, 5

    def embed_documents(self, texts):
        return np.ones((len(texts), 2), dtype=np.float32)

    def token_count(self, text):
        return len(text.split())


def test_chunks_exceeding_model_limit_are_reported():
    d = ExtractedDocument(pages=[PageContent(page_number=1, text="one two three four five six seven eight nine ten")])
    chunks = chunk_document(d, document_id="d", workspace_id="w", document_name="a", config=ChunkingConfig("recursive", 1000, 0))
    flagged = chunks_exceeding(chunks, FakeLimitedEmbedder())
    assert len(flagged) == 1 and flagged[0][1] > 5
    assert chunks_exceeding(chunks, HashingEmbedder(8)) == []        # no limit known -> nothing flagged


def test_factory_and_missing_neural_package_message():
    assert isinstance(build_embedder(Settings()), HashingEmbedder)
    try:
        import sentence_transformers  # noqa: F401
        pytest.skip("sentence-transformers is installed")
    except ImportError:
        with pytest.raises(EmbeddingUnavailable, match="requirements-embeddings"):
            SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
