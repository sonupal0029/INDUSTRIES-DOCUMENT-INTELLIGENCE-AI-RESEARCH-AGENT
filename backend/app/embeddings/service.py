"""Embedding chunks and preparing them for the vector database (Phase 6)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from app.document_processing.chunking import ChunkingConfig
from app.document_processing.models import Chunk
from app.embeddings.providers import Embedder


@dataclass(frozen=True)
class IndexingConfig:
    """Everything that decides what the index looks like. If any part changes, existing
    vectors are stale and the document must be re-chunked and re-embedded."""

    chunking: ChunkingConfig
    embedder_name: str
    embedder_dim: int

    @property
    def fingerprint(self) -> str:
        raw = f"{self.chunking.fingerprint}|{self.embedder_name}|{self.embedder_dim}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


def needs_reindex(stored_fingerprint: str | None, current: IndexingConfig) -> bool:
    return stored_fingerprint != current.fingerprint


def embed_chunks(chunks: list[Chunk], embedder: Embedder, batch_size: int = 64) -> np.ndarray:
    """Embed `chunk.embedding_text` in batches. Returns shape (len(chunks), dim)."""
    if not chunks:
        return np.zeros((0, embedder.dim), dtype=np.float32)
    parts = [embedder.embed_documents([c.embedding_text for c in chunks[i:i + batch_size]])
             for i in range(0, len(chunks), batch_size)]
    return np.vstack(parts)


@dataclass
class VectorPoint:
    """The record we will upsert into Qdrant: an id, a vector, and a payload for filtering/citations."""

    id: str
    vector: list[float]
    payload: dict


def prepare_points(chunks: list[Chunk], vectors: np.ndarray) -> list[VectorPoint]:
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have the same length")
    points = []
    for chunk, vec in zip(chunks, vectors):
        if not np.any(vec):          # an all-zero vector can never match anything; skip it
            continue
        points.append(VectorPoint(id=chunk.chunk_id, vector=[float(x) for x in vec], payload=chunk.model_dump()))
    return points


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom else 0.0


def top_k(query_vec: np.ndarray, matrix: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """Brute-force nearest neighbours (what a vector database does, but optimised)."""
    if len(matrix) == 0:
        return []
    norms = np.linalg.norm(matrix, axis=1) * max(float(np.linalg.norm(query_vec)), 1e-12)
    sims = (matrix @ query_vec) / np.maximum(norms, 1e-12)
    order = np.argsort(-sims)[:k]
    return [(int(i), float(sims[i])) for i in order]


def chunks_exceeding(chunks: list[Chunk], embedder: Embedder) -> list[tuple[Chunk, int]]:
    """Chunks whose REAL token count is above the model's input limit. Anything past the
    limit is silently ignored by the model, so such chunks are partly invisible to search."""
    if embedder.max_tokens is None:
        return []
    out = []
    for c in chunks:
        n = embedder.token_count(c.embedding_text)
        if n is not None and n > embedder.max_tokens:
            out.append((c, n))
    return out
