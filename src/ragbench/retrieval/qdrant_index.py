"""Dense and hybrid (BM25 + dense, reciprocal rank fusion) retrieval on a local Qdrant."""

from __future__ import annotations

import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from ragbench.embed import DenseEmbedder, SparseEncoder
from ragbench.types import Chunk, RetrievedChunk

DENSE = "dense"
SPARSE = "bm25"
_NS = uuid.UUID("6f1c7a52-6c0b-4a57-9d1e-2f3b8f0d9a11")


class QdrantIndex:
    def __init__(
        self, location: str | Path, collection: str, dense: DenseEmbedder, sparse: SparseEncoder
    ):
        if str(location) == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            Path(location).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(location))
        self.collection = collection
        self.dense = dense
        self.sparse = sparse

    def exists(self) -> bool:
        if not self.client.collection_exists(self.collection):
            return False
        return (self.client.count(self.collection).count or 0) > 0

    def build(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.dense.dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [c.text for c in batch]
            dense = self.dense.embed_documents(texts)
            sparse = self.sparse.encode_documents(texts)
            points = [
                models.PointStruct(
                    id=str(uuid.uuid5(_NS, c.chunk_id)),
                    vector={
                        DENSE: d,
                        SPARSE: models.SparseVector(indices=s[0], values=s[1]),
                    },
                    payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text},
                )
                for c, d, s in zip(batch, dense, sparse)
            ]
            self.client.upsert(self.collection, points=points)

    @staticmethod
    def _to_chunks(points, source: str) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                Chunk(p.payload["chunk_id"], p.payload["doc_id"], p.payload["text"]),
                float(p.score),
                source,
            )
            for p in points
        ]


class DenseRetriever:
    name = "dense"

    def __init__(self, index: QdrantIndex):
        self.index = index

    def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
        res = self.index.client.query_points(
            self.index.collection,
            query=self.index.dense.embed_query(query),
            using=DENSE,
            limit=top_n,
            with_payload=True,
        )
        return QdrantIndex._to_chunks(res.points, self.name)


class HybridRetriever:
    name = "hybrid"

    def __init__(self, index: QdrantIndex, prefetch_n: int = 50):
        self.index = index
        self.prefetch_n = prefetch_n

    def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
        idx, vals = self.index.sparse.encode_query(query)
        n = max(self.prefetch_n, top_n)
        prefetch = [models.Prefetch(query=self.index.dense.embed_query(query), using=DENSE, limit=n)]
        if idx:
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(indices=idx, values=vals), using=SPARSE, limit=n
                )
            )
        res = self.index.client.query_points(
            self.index.collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_n,
            with_payload=True,
        )
        return QdrantIndex._to_chunks(res.points, self.name)
