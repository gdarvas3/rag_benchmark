"""Cross-encoder reranking (fastembed / ONNX)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Protocol

from ragbench.types import RetrievedChunk

Scorer = Callable[[str, list[str]], list[float]]


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Reorders text chunks by cross-encoder score; graph KG summaries stay in front, in order."""

    def __init__(self, model_name: str, scorer: Scorer | None = None):
        self.model_name = model_name
        self._scorer = scorer

    def _score(self, query: str, texts: list[str]) -> list[float]:
        if self._scorer is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            model = TextCrossEncoder(self.model_name)
            self._scorer = lambda q, ts: [float(s) for s in model.rerank(q, ts)]
        return self._scorer(query, texts)

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        kg = [c for c in chunks if c.source == "graph_kg"]
        text = [c for c in chunks if c.source != "graph_kg"]
        if not text:
            return kg
        scores = self._score(query, [c.chunk.text for c in text])
        rescored = [replace(c, score=s) for c, s in zip(text, scores)]
        rescored.sort(key=lambda c: c.score, reverse=True)
        return kg + rescored
