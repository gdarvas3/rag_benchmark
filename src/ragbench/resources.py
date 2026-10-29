"""Lazily constructed, shared heavy resources for one experiment config."""

from __future__ import annotations

from functools import cached_property

from ragbench.chunking import chunk_documents
from ragbench.config import ExperimentConfig
from ragbench.data.store import load_bundle
from ragbench.types import Chunk, DatasetBundle

QDRANT_COLLECTION = "chunks"


def graph_chunk_tokens(cfg: ExperimentConfig) -> int:
    """LightRAG chunk size matching our chunking: whole documents stay whole (1200 = LightRAG's
    default, larger than any HotpotQA paragraph)."""
    return cfg.chunking.chunk_tokens if cfg.chunking.strategy == "fixed" else 1200


class Resources:
    """Every argument overrides the lazily built default (used by tests and the dashboard)."""

    def __init__(self, cfg: ExperimentConfig, **overrides):
        self.cfg = cfg
        self.reranker_scorer = overrides.pop("reranker_scorer", None)
        for name, value in overrides.items():
            if value is not None:
                self.__dict__[name] = value  # pre-fills the cached_property

    @classmethod
    def from_config(cls, cfg: ExperimentConfig) -> Resources:
        return cls(cfg)

    @cached_property
    def bundle(self) -> DatasetBundle:
        return load_bundle(self.cfg.dataset_dir)

    @cached_property
    def chunks(self) -> list[Chunk]:
        return chunk_documents(self.bundle.documents, self.cfg.chunking)

    @cached_property
    def dense(self):
        from ragbench.embed import FastEmbedDense

        return FastEmbedDense(self.cfg.embedding_model)

    @cached_property
    def sparse(self):
        from ragbench.embed import FastEmbedSparse

        return FastEmbedSparse(self.cfg.sparse_model)

    @cached_property
    def cache(self):
        from ragbench.llm import ResponseCache

        return ResponseCache(self.cfg.cache_path)

    @cached_property
    def llm(self):
        from ragbench.llm import LLMClient

        return LLMClient(self.cfg.generator, self.cache)

    @cached_property
    def judge_llm(self):
        from ragbench.llm import LLMClient

        return LLMClient(self.cfg.judge, self.cache)

    @cached_property
    def qdrant(self):
        from ragbench.retrieval.qdrant_index import QdrantIndex

        return QdrantIndex(self.cfg.index_dir / "qdrant", QDRANT_COLLECTION, self.dense,
                           self.sparse)

    @cached_property
    def graph(self):
        from ragbench.retrieval.graph import GraphIndex

        g = self.cfg.generator  # LightRAG must not cancel a call our client is still retrying
        return GraphIndex(self.cfg.index_dir / "graph", self.llm, self.dense,
                          graph_chunk_tokens(self.cfg),
                          llm_timeout_s=g.timeout_s * (g.max_retries + 1) + 60 * g.max_retries)

    @cached_property
    def reranker(self):
        from ragbench.rerank import CrossEncoderReranker

        return CrossEncoderReranker(self.cfg.reranker_model, scorer=self.reranker_scorer)
