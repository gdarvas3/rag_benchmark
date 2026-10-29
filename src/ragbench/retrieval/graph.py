"""GraphRAG retrieval on LightRAG (tested against lightrag-hku 1.5.7).

Every document is inserted with ``ids=[doc_id]`` and ``file_paths=[doc_id]`` so each LightRAG
text chunk carries its source document. Queries use ``aquery_data`` (structured context, no
answer generation): entity and relation summaries become ``graph_kg`` items with no doc_id,
source chunks become ``graph`` items. LightRAG's own LLM cache and reranker are disabled: our
LLM client caches and counts every call, and reranking is a separate, shared component.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np

from ragbench.embed import DenseEmbedder
from ragbench.types import Chunk, Document, RetrievedChunk

GRAPH_FIELD_SEP = "<SEP>"
BUILD_MARKER = "ragbench_build.json"
INDEX_MAX_TOKENS = 4096  # entity extraction output is much longer than an answer


def to_retrieved(result: dict, top_n: int) -> list[RetrievedChunk]:
    """Convert an ``aquery_data`` result: KG summaries first, then at most ``top_n`` chunks."""
    if result.get("status") != "success":
        return []
    data = result.get("data") or {}
    kg_texts = [
        f"Entity {e.get('entity_name', '')} ({e.get('entity_type', '')}): {e.get('description', '')}"
        for e in data.get("entities") or []
    ] + [
        f"Relation {r.get('src_id', '')} -> {r.get('tgt_id', '')}: {r.get('description', '')}"
        for r in data.get("relationships") or []
    ]
    out = [
        RetrievedChunk(Chunk(f"kg::{i}", "", text), 1.0 / (1 + i), "graph_kg")
        for i, text in enumerate(kg_texts)
    ]
    for i, c in enumerate((data.get("chunks") or [])[:top_n]):
        doc_id = (c.get("file_path") or "").split(GRAPH_FIELD_SEP)[0]
        chunk_id = c.get("chunk_id") or f"graph::{i}"
        out.append(RetrievedChunk(Chunk(chunk_id, doc_id, c.get("content", "")), 1.0 / (1 + i),
                                  "graph"))
    return out


class GraphIndex:
    def __init__(
        self,
        working_dir: Path,
        llm,
        embedder: DenseEmbedder,
        chunk_tokens: int,
        max_async: int = 2,
    ):
        self.working_dir = Path(working_dir)
        self.llm = llm
        self.embedder = embedder
        self.chunk_tokens = chunk_tokens
        self.max_async = max_async
        self._loop = asyncio.new_event_loop()
        self._rag = None

    # --- lifecycle --------------------------------------------------------------------------
    def _run(self, coro):
        return self._loop.run_until_complete(coro)

    def _ensure(self):
        if self._rag is not None:
            return self._rag
        from lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc

        # LightRAG deep-copies its config: pass plain closures, never bound methods of self
        # (that would deep-copy this object, including the event loop).
        llm, embedder = self.llm, self.embedder

        async def llm_func(prompt, system_prompt=None, history_messages=None, **kwargs) -> str:
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            messages += list(history_messages or [])
            messages.append({"role": "user", "content": prompt})
            result = await asyncio.to_thread(llm.complete, messages, max_tokens=INDEX_MAX_TOKENS)
            return result.text

        async def embed_func(texts: list[str], **kwargs) -> np.ndarray:
            vecs = await asyncio.to_thread(embedder.embed_documents, list(texts))
            return np.array(vecs, dtype=np.float32)

        self.working_dir.mkdir(parents=True, exist_ok=True)
        rag = LightRAG(
            working_dir=str(self.working_dir),
            llm_model_func=llm_func,
            llm_model_max_async=self.max_async,
            embedding_func=EmbeddingFunc(embedding_dim=embedder.dim, func=embed_func),
            chunk_token_size=self.chunk_tokens,
            enable_llm_cache=False,
            enable_llm_cache_for_entity_extract=False,
        )
        self._run(rag.initialize_storages())
        self._rag = rag
        return rag

    def exists(self) -> bool:
        return (self.working_dir / BUILD_MARKER).exists()

    def build(self, docs: list[Document]) -> None:
        """Insert all documents (LightRAG skips ids it already holds) and write a marker."""
        rag = self._ensure()
        if docs:
            self._run(
                rag.ainsert(
                    [d.text for d in docs],
                    ids=[d.doc_id for d in docs],
                    file_paths=[d.doc_id for d in docs],
                )
            )
        (self.working_dir / BUILD_MARKER).write_text(
            json.dumps({"n_documents": len(docs)}), encoding="utf-8"
        )

    def query(self, query: str, mode: str, top_n: int) -> dict:
        from lightrag import QueryParam

        rag = self._ensure()
        param = QueryParam(mode=mode, chunk_top_k=top_n, enable_rerank=False)
        return self._run(rag.aquery_data(query, param))

    def close(self) -> None:
        if self._rag is not None:
            self._run(self._rag.finalize_storages())
            self._rag = None


class GraphRetriever:
    name = "graph"

    def __init__(self, index: GraphIndex, mode: str = "hybrid"):
        self.index = index
        self.mode = mode

    def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
        return to_retrieved(self.index.query(query, self.mode, top_n), top_n)
