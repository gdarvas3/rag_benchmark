from ragbench.pipelines.standard import ClosedBookPipeline, StandardPipeline
from ragbench.rerank import CrossEncoderReranker
from ragbench.types import Chunk, RetrievedChunk
from tests.conftest import FakeLLM, FakeRetriever


def _q(tiny_bundle):
    return tiny_bundle.questions[0]


def hits():
    return [
        RetrievedChunk(Chunk("A::0", "A", "Ada Lovelace wrote a program."), 0.9, "dense"),
        RetrievedChunk(Chunk("B::0", "B", "The Analytical Engine by Charles Babbage."), 0.8,
                       "dense"),
    ]


def test_standard_pipeline_fields(tiny_bundle):
    llm = FakeLLM(["<think>hmm</think> Charles Babbage"])
    p = StandardPipeline("dense", FakeRetriever("dense", hits()), None, llm,
                         budget_tokens=2000, top_n=5)
    o = p.answer(_q(tiny_bundle))
    assert o.answer == "Charles Babbage"
    assert o.variant == "dense" and o.qid == "q1"
    assert [c.chunk.doc_id for c in o.context] == ["A", "B"]
    assert 0 < o.context_tokens <= 2000
    assert set(o.timings) == {"retrieve", "rerank", "generate", "total"}
    assert o.timings["rerank"] == 0.0
    assert (o.llm_calls, o.prompt_tokens, o.completion_tokens) == (1, 10, 2)
    assert "Analytical Engine" in llm.prompts[0][-1]["content"]


def test_rerank_applied_when_given(tiny_bundle):
    rr = CrossEncoderReranker("unused", scorer=lambda q, ts: [len(t) for t in ts])
    p = StandardPipeline("dense_rerank", FakeRetriever("dense", hits()), rr, FakeLLM(["x"]),
                         budget_tokens=2000, top_n=5)
    o = p.answer(_q(tiny_bundle))
    assert [c.chunk.doc_id for c in o.candidates] == ["B", "A"]


def test_empty_retrieval_still_answers(tiny_bundle):
    llm = FakeLLM(["Insufficient information."])
    p = StandardPipeline("dense", FakeRetriever("dense", []), None, llm, budget_tokens=2000,
                         top_n=5)
    o = p.answer(_q(tiny_bundle))
    assert o.context == [] and o.context_tokens == 0
    assert o.answer == "Insufficient information."
    assert o.llm_calls == 1


def test_closed_book_no_context_in_prompt(tiny_bundle):
    llm = FakeLLM(["Babbage"])
    o = ClosedBookPipeline("closed_book", llm).answer(_q(tiny_bundle))
    user = llm.prompts[0][-1]["content"]
    assert "Passage" not in user
    assert tiny_bundle.questions[0].question in user
    assert o.candidates == [] and o.context == []


def test_cache_hits_are_recorded_per_output(tiny_bundle, tmp_path):
    from ragbench.llm.cache import ResponseCache
    from ragbench.llm.client import LLMClient
    from tests.llm.test_client import CFG, Transport, _resp

    llm = LLMClient(CFG, ResponseCache(tmp_path / "c.sqlite"), transport=Transport([_resp("x")]))
    p = ClosedBookPipeline("closed_book", llm)
    first, second = p.answer(_q(tiny_bundle)), p.answer(_q(tiny_bundle))
    assert (first.cached_calls, second.cached_calls) == (0, 1)
    # llm_seconds keeps the original call's latency, so a warm cache cannot fake speed
    assert second.llm_seconds == first.llm_seconds > 0
