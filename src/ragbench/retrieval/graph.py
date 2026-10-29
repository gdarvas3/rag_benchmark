"""GraphRAG retrieval on LightRAG (tested against lightrag-hku 1.5.7).

Every document is inserted with ``ids=[doc_id]`` and a path-safe alias as ``file_path`` (LightRAG
keeps only the basename of a file path and deduplicates on it, so raw ids such as "AC/DC" would be
truncated or dropped); ``doc_map.json`` maps the aliases back to document ids. Queries use ``aquery_data`` (structured context, no
answer generation): entity and relation summaries become ``graph_kg`` items with no doc_id,
source chunks become ``graph`` items. LightRAG's own LLM cache and reranker are disabled: our
LLM client caches and counts every call, and reranking is a separate, shared component.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np

from ragbench.embed import DenseEmbedder
from ragbench.types import Chunk, Document, RetrievedChunk

GRAPH_FIELD_SEP = "<SEP>"
BUILD_MARKER = "ragbench_build.json"
DOC_MAP = "doc_map.json"
INDEX_MAX_TOKENS = 4096  # entity extraction output is much longer than an answer


def file_alias(doc_id: str) -> str:
    """Path-safe, collision-free stand-in for a document id (LightRAG's ``file_path``)."""
    return "d" + hashlib.sha1(doc_id.encode("utf-8")).hexdigest()[:20]


def to_retrieved(result: dict, top_n: int, doc_map: dict[str, str] | None = None
                 ) -> list[RetrievedChunk]:
    """Convert an ``aquery_data`` result: KG summaries first, then at most ``top_n`` chunks.

    ``doc_map`` translates file aliases back to document ids.
    """
    doc_map = doc_map or {}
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
        # content-derived ids: the agent merges results of several queries by chunk_id
        RetrievedChunk(Chunk(f"kg::{hashlib.sha1(text.encode()).hexdigest()[:16]}", "", text),
                       1.0 / (1 + i), "graph_kg")
        for i, text in enumerate(kg_texts)
    ]
    for i, c in enumerate((data.get("chunks") or [])[:top_n]):
        alias = (c.get("file_path") or "").split(GRAPH_FIELD_SEP)[0]
        doc_id = doc_map.get(alias, alias)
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
        llm_timeout_s: int = 1800,
    ):
        self.working_dir = Path(working_dir)
        self.llm = llm
        self.embedder = embedder
        self.chunk_tokens = chunk_tokens
        self.max_async = max_async
        self.llm_timeout_s = llm_timeout_s  # must cover our client's whole retry envelope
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
            default_llm_timeout=self.llm_timeout_s,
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

    @property
    def doc_map(self) -> dict[str, str]:
        path = self.working_dir / DOC_MAP
        return json.loads(path.read_text("utf-8")) if path.exists() else {}

    def _unprocessed(self, rag, docs: list[Document]) -> list[Document]:
        statuses = self._run(rag.doc_status.get_by_ids([d.doc_id for d in docs]))
        return [d for d, s in zip(docs, statuses) if not s or s.get("status") != "processed"]

    def build(self, docs: list[Document]) -> None:
        """Insert every document not yet processed; write the marker only if all succeeded.

        LightRAG marks a document FAILED instead of raising and never retries it on its own, so
        failed documents are deleted and inserted again here, and a partial index raises.
        """
        rag = self._ensure()
        doc_map = self.doc_map | {file_alias(d.doc_id): d.doc_id for d in docs}
        (self.working_dir / DOC_MAP).write_text(json.dumps(doc_map, ensure_ascii=False),
                                                encoding="utf-8")
        todo = self._unprocessed(rag, docs)
        for d in todo:
            self._run(rag.adelete_by_doc_id(d.doc_id))  # no-op for unknown ids
        if todo:
            self._run(
                rag.ainsert(
                    [d.text for d in todo],
                    ids=[d.doc_id for d in todo],
                    file_paths=[file_alias(d.doc_id) for d in todo],
                )
            )
        failed = self._unprocessed(rag, docs)
        if failed:
            raise RuntimeError(
                f"LightRAG failed {len(failed)} of {len(docs)} documents "
                f"(e.g. {[d.doc_id for d in failed[:5]]}); run build-index again to retry them"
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
            from lightrag.kg.shared_storage import finalize_share_data

            self._run(self._rag.finalize_storages())
            self._rag = None
            # LightRAG keeps storage contents in process-global dicts keyed by namespace, not
            # by working_dir: reset them so another index in this process starts clean
            finalize_share_data()
        if not self._loop.is_closed():
            pending = asyncio.all_tasks(self._loop)  # LightRAG's LLM/embedding worker tasks
            for task in pending:
                task.cancel()
            self._run(asyncio.gather(*pending, return_exceptions=True))
            self._loop.close()  # LightRAG's shared storage refuses a second live loop


class GraphRetriever:
    name = "graph"

    def __init__(self, index: GraphIndex, mode: str = "hybrid"):
        self.index = index
        self.mode = mode

    def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]:
        return to_retrieved(self.index.query(query, self.mode, top_n), top_n,
                            getattr(self.index, "doc_map", None))
