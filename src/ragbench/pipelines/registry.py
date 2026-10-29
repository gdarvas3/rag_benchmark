"""Variant name -> configured pipeline."""

from __future__ import annotations

from ragbench.config import VARIANTS, ExperimentConfig
from ragbench.pipelines import Pipeline
from ragbench.pipelines.agentic import AgenticPipeline
from ragbench.pipelines.standard import ClosedBookPipeline, StandardPipeline
from ragbench.resources import Resources
from ragbench.retrieval.graph import GraphRetriever
from ragbench.retrieval.qdrant_index import DenseRetriever, HybridRetriever


def _retriever(kind: str, res: Resources, cfg: ExperimentConfig):
    if kind == "dense":
        return DenseRetriever(res.qdrant)
    if kind == "hybrid":
        return HybridRetriever(res.qdrant)
    if kind == "graph":
        return GraphRetriever(res.graph, mode=cfg.graph_mode)
    raise ValueError(kind)


def build_pipeline(variant: str, res: Resources, cfg: ExperimentConfig) -> Pipeline:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    max_share = {"graph_kg": cfg.kg_max_share}
    if variant == "closed_book":
        return ClosedBookPipeline(variant, res.llm)
    if variant == "agentic":
        tools = {k: _retriever(k, res, cfg) for k in ("dense", "hybrid", "graph")}
        return AgenticPipeline(
            variant, tools, res.reranker, res.llm, cfg.budget_tokens, cfg.top_n,
            max_steps=cfg.agent_max_steps, max_share=max_share,
        )
    kind, _, rerank = variant.partition("_")
    return StandardPipeline(
        variant, _retriever(kind, res, cfg), res.reranker if rerank else None, res.llm,
        cfg.budget_tokens, cfg.top_n, max_share=max_share if kind == "graph" else None,
    )
