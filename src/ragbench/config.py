"""Experiment configuration (YAML -> pydantic)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, field_validator

VARIANTS = (
    "closed_book",
    "dense",
    "dense_rerank",
    "hybrid",
    "hybrid_rerank",
    "graph",
    "graph_rerank",
    "agentic",
)


class LLMConfig(BaseModel):
    base_url: str
    model: str
    api_key_env: str | None = None
    temperature: float = 0.0
    max_tokens: int = 512
    seed: int = 42
    timeout_s: float = 180
    max_retries: int = 6


class ChunkingConfig(BaseModel):
    strategy: Literal["document", "fixed"]
    chunk_tokens: int = 256
    overlap_tokens: int = 32


class ExperimentConfig(BaseModel):
    name: str
    dataset_dir: Path
    index_dir: Path
    results_dir: Path = Path("results")
    cache_path: Path = Path(".cache/llm.sqlite")
    variants: list[str]
    generator: LLMConfig
    judge: LLMConfig
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "BAAI/bge-reranker-base"
    chunking: ChunkingConfig
    budget_tokens: int = 2000
    top_n: int = 20
    agent_max_steps: int = 3
    graph_mode: str = "hybrid"
    kg_max_share: float = 0.5
    seed: int = 42
    question_limit: int | None = None

    @field_validator("variants")
    @classmethod
    def _known_variants(cls, v: list[str]) -> list[str]:
        unknown = [x for x in v if x not in VARIANTS]
        if unknown:
            raise ValueError(f"unknown variants {unknown}; valid: {list(VARIANTS)}")
        return v


def load_config(path: Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as f:
        return ExperimentConfig.model_validate(yaml.safe_load(f))
