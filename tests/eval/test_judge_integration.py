import os

import pytest

from tests.retrieval.test_graph import _ollama_up

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _ollama_up(), reason="Ollama not running"),
]


def test_ragas_judge_scores_in_unit_range():
    from ragbench.config import LLMConfig
    from ragbench.eval.judge import RagasJudge

    model = os.environ.get("RAGBENCH_TEST_MODEL", "qwen3:1.7b")
    judge = RagasJudge(LLMConfig(base_url="http://localhost:11434/v1", model=model,
                                 max_tokens=2048), "BAAI/bge-small-en-v1.5")
    samples = [
        {"user_input": "What is the capital of Hungary?", "response": "Budapest",
         "retrieved_contexts": ["Budapest is the capital of Hungary."], "reference": "Budapest"},
        {"user_input": "What is the capital of Hungary?", "response": "Budapest",
         "retrieved_contexts": [], "reference": "Budapest"},
    ]
    rows = judge.score(samples)
    assert set(rows[0]) == {"answer_relevancy", "faithfulness", "context_precision"}
    assert set(rows[1]) == {"answer_relevancy"}
    for row in rows:
        for v in row.values():
            assert v is None or 0.0 <= v <= 1.0
