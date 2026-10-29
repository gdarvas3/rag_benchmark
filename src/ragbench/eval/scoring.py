"""Per-question score record. Key names are used verbatim by summaries and the dashboard."""

from __future__ import annotations

from ragbench.eval.answer_metrics import contains_answer, exact_match, token_f1
from ragbench.eval.retrieval_metrics import mrr, ndcg_at_k, ranked_doc_ids, recall_at_k
from ragbench.types import PipelineOutput, Question


def score_output(
    o: PipelineOutput,
    q: Question,
    ks: tuple[int, ...] = (2, 5, 10),
    retrieval: bool | None = None,
) -> dict[str, float | None]:
    if retrieval is None:
        retrieval = o.variant != "closed_book"
    gold = q.gold_doc_ids if retrieval else []
    ranked = ranked_doc_ids(o.candidates)
    s: dict[str, float | None] = {
        "em": exact_match(o.answer, q.answers),
        "f1": token_f1(o.answer, q.answers),
        "contains": contains_answer(o.answer, q.answers),
    }
    for k in ks:
        s[f"recall@{k}"] = recall_at_k(ranked, gold, k)
        s[f"ndcg@{k}"] = ndcg_at_k(ranked, gold, k)
    s["mrr"] = mrr(ranked, gold)
    s["ctx_recall"] = recall_at_k(ranked_doc_ids(o.context), gold, 10**9)
    s.update(
        total_s=o.timings.get("total", 0.0),
        llm_calls=o.llm_calls,
        prompt_tokens=o.prompt_tokens,
        completion_tokens=o.completion_tokens,
        context_tokens=o.context_tokens,
        cached_calls=o.cached_calls,
        llm_s=o.llm_seconds,
    )
    return s
