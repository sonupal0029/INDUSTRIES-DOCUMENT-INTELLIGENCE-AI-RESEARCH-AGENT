from app.core.config import Settings
from app.vectorstore.base import VectorStore
from app.vectorstore.memory_store import InMemoryVectorStore


def build_vector_store(s: Settings) -> VectorStore:
    if s.vector_backend == "qdrant":
        from app.vectorstore.qdrant_store import QdrantVectorStore

        return QdrantVectorStore(s.qdrant_url, s.qdrant_api_key, s.qdrant_collection)
    return InMemoryVectorStore()
