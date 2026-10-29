import pytest

from ragbench.eval.answer_metrics import contains_answer, exact_match, token_f1
from ragbench.eval.retrieval_metrics import mrr, ndcg_at_k, ranked_doc_ids, recall_at_k
from ragbench.eval.scoring import score_output
from ragbench.types import Chunk, PipelineOutput, Question, RetrievedChunk


def rc(doc, source="dense", cid=None):
    return RetrievedChunk(Chunk(cid or f"{doc}::0", doc, "t"), 1.0, source)


def out(candidates, answer="Paris", context=None):
    return PipelineOutput("q", "dense", answer, candidates, context or candidates, 5,
                          {"total": 1.0}, 1, 10, 2)


def test_em_f1_known_values():
    assert exact_match("The Eiffel Tower!", ["eiffel tower"]) == 1.0
    assert token_f1("Paris France", ["Paris"]) == pytest.approx(2 / 3)
    assert token_f1("x", ["Paris", "x"]) == 1.0
    assert contains_answer("It is in Paris, France", ["paris"]) == 1.0


def test_contains_matches_whole_tokens_only():
    assert contains_answer("I don't know", ["no"]) == 0.0
    assert contains_answer("unknown", ["no"]) == 0.0
    assert contains_answer("1990", ["1"]) == 0.0
    assert contains_answer("yesterday", ["yes"]) == 0.0
    assert contains_answer("No, it is not.", ["no"]) == 1.0
    assert contains_answer("the Eiffel Tower in Paris", ["Eiffel Tower"]) == 1.0


def test_yes_no_f1_zero_on_mismatch():
    assert token_f1("yes it is", ["no"]) == 0.0
    assert token_f1("yes", ["yes"]) == 1.0


def test_recall_mrr_ndcg():
    ranked = ["a", "x", "b"]
    gold = ["a", "b"]
    assert recall_at_k(ranked, gold, 2) == 0.5
    assert mrr(ranked, gold) == 1.0
    assert ndcg_at_k(ranked, gold, 3) == pytest.approx(0.9197, abs=1e-3)


def test_null_query_retrieval_none():
    q = Question("q", "?", ["Insufficient information."], [], "null_query")
    s = score_output(out([rc("a")], "Insufficient information."), q)
    assert s["recall@5"] is None and s["mrr"] is None and s["ndcg@5"] is None
    assert s["ctx_recall"] is None
    assert s["em"] == 1.0


def test_kg_items_ignored_in_ranking():
    chunks = [rc("", "graph_kg", "kg::0"), rc("b", "graph"), rc("b", "graph", "b::1"), rc("a")]
    assert ranked_doc_ids(chunks) == ["b", "a"]


def test_score_output_keys_and_closed_book():
    q = Question("q", "?", ["Paris"], ["a"], "bridge")
    s = score_output(out([rc("x"), rc("a")]), q)
    assert s["recall@2"] == 1.0 and s["mrr"] == 0.5
    assert {"em", "f1", "contains", "total_s", "llm_calls", "prompt_tokens",
            "completion_tokens", "context_tokens", "cached_calls", "llm_s"} <= set(s)
    cb = score_output(PipelineOutput("q", "closed_book", "Paris", [], [], 0, {"total": 1.0},
                                     1, 5, 1), q, retrieval=False)
    assert cb["recall@5"] is None and cb["f1"] == 1.0
