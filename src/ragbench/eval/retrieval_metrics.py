"""Document-level retrieval metrics with binary relevance. ``None`` when there is no gold."""

from __future__ import annotations

import math

from ragbench.types import RetrievedChunk


def ranked_doc_ids(chunks: list[RetrievedChunk]) -> list[str]:
    """Order-preserving unique doc ids; KG summaries (empty doc_id) are skipped."""
    return list(dict.fromkeys(c.chunk.doc_id for c in chunks if c.chunk.doc_id))


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float | None:
    if not gold:
        return None
    return len(set(ranked[:k]) & set(gold)) / len(set(gold))


def mrr(ranked: list[str], gold: list[str]) -> float | None:
    if not gold:
        return None
    g = set(gold)
    return next((1.0 / (i + 1) for i, d in enumerate(ranked) if d in g), 0.0)


def ndcg_at_k(ranked: list[str], gold: list[str], k: int) -> float | None:
    if not gold:
        return None
    g = set(gold)
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in g)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(g), k)))
    return dcg / idcg
