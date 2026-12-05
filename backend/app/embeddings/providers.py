"""Embedding models behind one interface.

* HashingEmbedder (default): scikit-learn HashingVectorizer over word 1-2 grams.
  Works offline with no download. It is LEXICAL: it matches shared words, it does NOT
  understand meaning ("cancel" and "terminate" look unrelated to it).
* SentenceTransformerEmbedder: a real neural model (semantic). Needs
  `pip install -r backend/requirements-embeddings.txt` and downloads the model once.

Both return float32 vectors with unit length, so cosine similarity = dot product.
"""
from __future__ import annotations

import abc

import numpy as np

from app.core.config import Settings
from app.core.errors import EmbeddingUnavailable


class Embedder(abc.ABC):
    name: str
    dim: int
    max_tokens: int | None = None          # model input limit, if known

    @abc.abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dim)."""

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def token_count(self, text: str) -> int | None:
        """Real token count under this model's tokenizer (None if not available)."""
        return None


class HashingEmbedder(Embedder):
    def __init__(self, dim: int = 1024):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dim = dim
        self.name = f"local-hashing-{dim}"
        self._vec = HashingVectorizer(n_features=dim, ngram_range=(1, 2), alternate_sign=False,
                                      norm="l2", stop_words="english", lowercase=True)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._vec.transform(texts).toarray().astype(np.float32)


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str, *, device: str | None = None, batch_size: int = 32,
                 query_prefix: str = "", document_prefix: str = ""):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingUnavailable("sentence-transformers is not installed. Run: "
                                       "pip install -r backend/requirements-embeddings.txt") from exc
        try:
            self._model = SentenceTransformer(model_name, device=device)
        except Exception as exc:  # no internet on first use, wrong model name...
            raise EmbeddingUnavailable(f"Could not load model '{model_name}': {exc}") from exc
        self.name, self.batch_size = model_name, batch_size
        self.query_prefix, self.document_prefix = query_prefix, document_prefix   # e5/bge models need these
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.max_tokens = int(self._model.max_seq_length)

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = self._model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                  show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.query_prefix + text])[0]

    def token_count(self, text: str) -> int:
        return len(self._model.tokenizer.encode(text, add_special_tokens=False))


def build_embedder(s: Settings) -> Embedder:
    if s.embedding_provider == "local-hashing":
        return HashingEmbedder(s.embedding_dim)
    return SentenceTransformerEmbedder(s.embedding_model)
