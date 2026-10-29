"""LLM-as-judge metrics via RAGAS (tested against ragas 0.3.1, langchain-community 0.3.x).

The judge LLM is reached through langchain's ChatOpenAI pointed at the configured
OpenAI-compatible endpoint; its responses are cached in a langchain SQLite cache next to our
own LLM cache, so re-evaluating a run is free. ``ResponseRelevancy`` uses strictness=1 because
local OpenAI-compatible servers generally ignore ``n > 1``. Reasoning blocks (``<think>``) are
stripped from every judge response before RAGAS parses it, as for the generator.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from ragbench.config import LLMConfig
from ragbench.llm.client import strip_reasoning
from ragbench.types import PipelineOutput, Question

CONTEXT_METRICS = ("faithfulness", "context_precision")
ANSWER_METRICS = ("answer_relevancy",)


def to_ragas_sample(o: PipelineOutput, q: Question) -> dict:
    return {
        "user_input": q.question,
        "response": o.answer,
        "retrieved_contexts": [c.chunk.text for c in o.context],
        "reference": q.answers[0] if q.answers else "",
    }


def reasoning_free_llm(chat):
    """Wrap a langchain chat model for RAGAS, removing reasoning blocks from its generations."""
    from ragas.llms import LangchainLLMWrapper

    def clean(result):
        for gens in result.generations:
            for g in gens:
                g.text = strip_reasoning(g.text)
                if getattr(g, "message", None) is not None:
                    g.message.content = g.text
        return result

    class ReasoningFreeWrapper(LangchainLLMWrapper):
        def generate_text(self, *args, **kwargs):
            return clean(super().generate_text(*args, **kwargs))

        async def agenerate_text(self, *args, **kwargs):
            return clean(await super().agenerate_text(*args, **kwargs))

    return ReasoningFreeWrapper(chat)


class RagasJudge:
    def __init__(self, cfg: LLMConfig, embedding_model: str, cache_path: Path | None = None,
                 max_workers: int = 2):
        from langchain_community.cache import SQLiteCache
        from langchain_community.embeddings import FastEmbedEmbeddings
        from langchain_core.globals import set_llm_cache
        from langchain_openai import ChatOpenAI
        from ragas.embeddings import LangchainEmbeddingsWrapper

        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            set_llm_cache(SQLiteCache(database_path=str(cache_path)))
        api_key = os.environ.get(cfg.api_key_env, "") if cfg.api_key_env else "ollama"
        chat = ChatOpenAI(
            base_url=cfg.base_url, api_key=api_key, model=cfg.model, temperature=cfg.temperature,
            max_tokens=cfg.max_tokens, seed=cfg.seed, timeout=cfg.timeout_s,
            max_retries=cfg.max_retries,
        )
        self.llm = reasoning_free_llm(chat)
        self.embeddings = LangchainEmbeddingsWrapper(FastEmbedEmbeddings(model_name=embedding_model))
        self.max_workers = max_workers

    def _evaluate(self, samples: list[dict], metric_names: tuple[str, ...]) -> list[dict]:
        from ragas import EvaluationDataset, RunConfig, evaluate
        from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, ResponseRelevancy

        factories = {
            "faithfulness": lambda: Faithfulness(),
            "context_precision": lambda: LLMContextPrecisionWithReference(),
            "answer_relevancy": lambda: ResponseRelevancy(strictness=1),
        }
        metrics = [factories[m]() for m in metric_names]
        ours = {metric.name: name for metric, name in zip(metrics, metric_names)}
        result = evaluate(
            EvaluationDataset.from_list(samples), metrics=metrics, llm=self.llm,
            embeddings=self.embeddings, run_config=RunConfig(max_workers=self.max_workers),
            raise_exceptions=False, show_progress=True,
        )
        df = result.to_pandas()
        rows = []
        for _, r in df.iterrows():
            row = {}
            for ragas_name, name in ours.items():
                v = r.get(ragas_name)
                row[name] = None if v is None or (isinstance(v, float) and math.isnan(v)) \
                    else float(v)
            rows.append(row)
        return rows

    def score(self, samples: list[dict]) -> list[dict[str, float | None]]:
        """Context metrics only for samples with retrieved context (closed-book has none)."""
        out: list[dict] = [{} for _ in samples]
        with_ctx = [i for i, s in enumerate(samples) if s["retrieved_contexts"]]
        if samples:
            for i, row in enumerate(self._evaluate(samples, ANSWER_METRICS)):
                out[i].update(row)
        if with_ctx:
            rows = self._evaluate([samples[i] for i in with_ctx], CONTEXT_METRICS)
            for i, row in zip(with_ctx, rows):
                out[i].update(row)
        return out
