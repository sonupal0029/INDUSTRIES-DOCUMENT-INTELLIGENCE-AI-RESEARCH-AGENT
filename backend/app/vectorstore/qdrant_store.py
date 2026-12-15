"""Qdrant vector store (the primary database).

Design: ONE collection holds every workspace's chunks. Each point has a payload (the Chunk
fields) and every query includes a mandatory `workspace_id` condition. Payload indexes on
the fields we filter by keep filtered search fast.

Needs `qdrant-client>=1.10`. Works against a server (http://localhost:6333) or in local
in-process mode (QdrantClient(":memory:")), which the tests use so no Docker is required.

NOTE: The Qdrant adapter is covered by local in-memory and server-backed
contract tests in tests/test_vectorstore_contract.py.
"""
from __future__ import annotations
from app.core.errors import VectorStoreError
from app.document_processing.models import Chunk
from app.embeddings.service import VectorPoint
from app.vectorstore.base import SearchFilter, SearchHit, VectorStore, require_workspace


class QdrantVectorStore(VectorStore):
    def __init__(self, url: str | None = None, api_key: str | None = None, collection: str = "document_chunks",
                 client=None):
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise VectorStoreError("qdrant-client is not installed. Run: pip install qdrant-client") from exc
        self.collection = collection
        try:
            self.client = client or QdrantClient(url=url, api_key=api_key, timeout=30)
        except Exception as exc:
            raise VectorStoreError(f"Could not create a Qdrant client for {url}: {exc}") from exc

    # ------------------------------------------------------------ setup

    def ensure_collection(self, dim: int) -> None:
        from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

        try:
            if self.client.collection_exists(self.collection):
                size = self.client.get_collection(self.collection).config.params.vectors.size
                if size != dim:
                    raise VectorStoreError(
                        f"Collection '{self.collection}' has dimension {size} but the embedder produces {dim}. "
                        "Use a different QDRANT_COLLECTION or delete the old one, then re-index."
                    )
                return

            self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

            # Local in-memory Qdrant does not use payload indexes.
            # Keep indexes enabled for server-backed Qdrant.
            is_local = type(self.client._client).__name__ == "QdrantLocal"

            if not is_local:
                for field in ("workspace_id", "document_id", "doc_type"):
                    self.client.create_payload_index(
                        self.collection,
                        field_name=field,
                        field_schema=PayloadSchemaType.KEYWORD,
                    )

                self.client.create_payload_index(
                    self.collection,
                    field_name="page_number",
                    field_schema=PayloadSchemaType.INTEGER,
                )

        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Qdrant collection setup failed: {exc}") from exc

    # ---------------------------------------------------------- filters
    @staticmethod
    def _filter(workspace_id: str, flt: SearchFilter | None = None, document_id: str | None = None):
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, Range

        must = [FieldCondition(key="workspace_id", match=MatchValue(value=require_workspace(workspace_id)))]
        if document_id:
            must.append(FieldCondition(key="document_id", match=MatchValue(value=document_id)))
        if flt:
            if flt.document_ids is not None:
                must.append(FieldCondition(key="document_id", match=MatchAny(any=list(flt.document_ids))))
            if flt.doc_types is not None:
                must.append(FieldCondition(key="doc_type", match=MatchAny(any=list(flt.doc_types))))
            if flt.page_min is not None or flt.page_max is not None:
                must.append(FieldCondition(key="page_number", range=Range(gte=flt.page_min, lte=flt.page_max)))
        return Filter(must=must)

    # ------------------------------------------------------------ write
    def upsert(self, points: list[VectorPoint]) -> None:
        from qdrant_client.models import PointStruct

        try:
            for i in range(0, len(points), 128):
                batch = points[i:i + 128]
                self.client.upsert(self.collection, wait=True,
                                   points=[PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in batch])
        except Exception as exc:
            raise VectorStoreError(f"Qdrant upsert failed: {exc}") from exc

    def delete_document(self, workspace_id: str, document_id: str) -> None:
        from qdrant_client.models import FilterSelector

        require_workspace(workspace_id)

        try:
            self.client.delete(
                self.collection,
                wait=True,
                points_selector=FilterSelector(
                    filter=self._filter(
                        workspace_id,
                        document_id=document_id,
                    )
                ),
            )
        except Exception as exc:
            raise VectorStoreError(f"Qdrant delete failed: {exc}") from exc
    # ------------------------------------------------------------- read
    def search(self, vector, workspace_id, top_k=5, flt=None, min_score=None):
        require_workspace(workspace_id)

        try:
            result = self.client.query_points(
                self.collection,
                query=list(vector),
                limit=top_k,
                query_filter=self._filter(workspace_id, flt),
                with_payload=True,
                score_threshold=min_score,
            )
        except Exception as exc:
            raise VectorStoreError(f"Qdrant search failed: {exc}") from exc

        hits = [
            SearchHit(Chunk(**p.payload), float(p.score))
            for p in result.points
        ]

        # Same deterministic tie-break as the in-memory store.
        return sorted(
            hits,
            key=lambda h: (
                -h.score,
                h.chunk.document_id,
                h.chunk.chunk_index,
            ),
        )
    def get_document_chunks(self, workspace_id, document_id):
        chunks: list[Chunk] = []
        require_workspace(workspace_id)
        offset = None
        try:
            while True:
                points, offset = self.client.scroll(self.collection, scroll_filter=self._filter(workspace_id, document_id=document_id),
                                                    limit=256, offset=offset, with_payload=True, with_vectors=False)
                chunks += [Chunk(**p.payload) for p in points]
                if offset is None:
                    break
        except Exception as exc:
            raise VectorStoreError(f"Qdrant scroll failed: {exc}") from exc
        return sorted(chunks, key=lambda c: c.chunk_index)

    def count(self, workspace_id, document_id=None):
        require_workspace(workspace_id)
        try:
            return int(self.client.count(self.collection, exact=True,
                                         count_filter=self._filter(workspace_id, document_id=document_id)).count)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant count failed: {exc}") from exc

    def health(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False
