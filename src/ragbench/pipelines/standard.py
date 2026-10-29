"""Single-shot retrieve -> (rerank) -> pack -> generate pipelines, plus closed-book baseline."""

from __future__ import annotations

import time

from ragbench.context import pack_context
from ragbench.generate import generate_answer
from ragbench.rerank import Reranker
from ragbench.retrieval.base import Retriever
from ragbench.types import PipelineOutput, Question


class UsageMeter:
    """Per-question delta of an LLM client's cumulative counters."""

    def __init__(self, llm):
        self.llm = llm
        self.start = (llm.calls, llm.prompt_tokens, llm.completion_tokens)
        self.cache_start = self._cache_counters()

    def _cache_counters(self) -> tuple[int, float]:
        return getattr(self.llm, "cached_calls", 0), getattr(self.llm, "llm_seconds", 0.0)

    def delta(self) -> tuple[int, int, int]:
        now = (self.llm.calls, self.llm.prompt_tokens, self.llm.completion_tokens)
        return tuple(b - a for a, b in zip(self.start, now))

    def cache_delta(self) -> dict:
        """``cached_calls`` and ``llm_seconds`` since start, as PipelineOutput kwargs."""
        (c0, s0), (c1, s1) = self.cache_start, self._cache_counters()
        return {"cached_calls": c1 - c0, "llm_seconds": s1 - s0}


class StandardPipeline:
    def __init__(
        self,
        name: str,
        retriever: Retriever,
        reranker: Reranker | None,
        llm,
        budget_tokens: int,
        top_n: int,
        max_share: dict[str, float] | None = None,
    ):
        self.name = name
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.budget_tokens = budget_tokens
        self.top_n = top_n
        self.max_share = max_share

    def answer(self, q: Question) -> PipelineOutput:
        meter = UsageMeter(self.llm)
        t0 = time.perf_counter()
        candidates = self.retriever.retrieve(q.question, self.top_n)
        t1 = time.perf_counter()
        if self.reranker is not None:
            candidates = self.reranker.rerank(q.question, candidates)
        t2 = time.perf_counter()
        context, used = pack_context(candidates, self.budget_tokens, self.max_share)
        result = generate_answer(self.llm, q.question, context)
        t3 = time.perf_counter()
        calls, pt, ct = meter.delta()
        return PipelineOutput(
            qid=q.qid,
            variant=self.name,
            answer=result.text,
            candidates=candidates,
            context=context,
            context_tokens=used,
            timings={
                "retrieve": t1 - t0,
                "rerank": t2 - t1 if self.reranker is not None else 0.0,
                "generate": t3 - t2,
                "total": t3 - t0,
            },
            llm_calls=calls,
            prompt_tokens=pt,
            completion_tokens=ct,
            **meter.cache_delta(),
        )


class ClosedBookPipeline:
    def __init__(self, name: str, llm):
        self.name = name
        self.llm = llm

    def answer(self, q: Question) -> PipelineOutput:
        meter = UsageMeter(self.llm)
        t0 = time.perf_counter()
        result = generate_answer(self.llm, q.question, None)
        dt = time.perf_counter() - t0
        calls, pt, ct = meter.delta()
        return PipelineOutput(
            qid=q.qid, variant=self.name, answer=result.text, candidates=[], context=[],
            context_tokens=0,
            timings={"retrieve": 0.0, "rerank": 0.0, "generate": dt, "total": dt},
            llm_calls=calls, prompt_tokens=pt, completion_tokens=ct, **meter.cache_delta(),
        )
