import json

from ragbench import prompts
from ragbench.jsonutil import parse_json_loose
from ragbench.pipelines.agentic import AgenticPipeline
from ragbench.rerank import CrossEncoderReranker
from ragbench.types import Chunk, RetrievedChunk
from tests.conftest import FakeLLM, FakeRetriever


def rc(doc, text, source="dense"):
    return RetrievedChunk(Chunk(f"{doc}::0", doc, text), 0.5, source)


def tools():
    return {
        "dense": FakeRetriever("dense", [rc("A", "Ada Lovelace programmed the engine.")]),
        "hybrid": FakeRetriever("hybrid", [rc("B", "The engine was designed by Babbage.",
                                              "hybrid")]),
        "graph": FakeRetriever("graph", []),
    }


RR = CrossEncoderReranker("unused", scorer=lambda q, ts: [float(len(t)) for t in ts])


def responder(decompose, route, assess, answer="Charles Babbage"):
    """Dispatch by system prompt; route/assess are lists consumed in order."""
    route, assess = list(route), list(assess)

    def respond(messages):
        system = messages[0]["content"]
        if system == prompts.DECOMPOSE_SYSTEM:
            return decompose
        if system == prompts.ROUTE_SYSTEM:
            return route.pop(0)
        if system == prompts.ASSESS_SYSTEM:
            return assess.pop(0)
        return answer

    return respond


def _pipe(llm, max_steps=3, budget=2000, tl=None):
    return AgenticPipeline("agentic", tl or tools(), RR, llm, budget_tokens=budget, top_n=5,
                           max_steps=max_steps)


def test_parse_json_loose():
    assert parse_json_loose('Sure! ["a", "b"] done') == ["a", "b"]
    assert parse_json_loose('<think>{"x": 1}</think> {"sufficient": true}') == {"sufficient": True}
    assert parse_json_loose("no json here") is None


def test_happy_path_two_queries(tiny_bundle):
    t = tools()
    llm = FakeLLM(responder(
        decompose='["Who did Ada Lovelace program for?", "Who designed the engine?"]',
        route=['{"tool": "dense"}', '{"tool": "hybrid"}'],
        assess=['{"sufficient": false, "follow_up": null}',
                '{"sufficient": true, "follow_up": null}'],
    ))
    o = _pipe(llm, tl=t).answer(tiny_bundle.questions[0])
    assert o.answer == "Charles Babbage"
    assert t["dense"].queries == ["Who did Ada Lovelace program for?"]
    assert t["hybrid"].queries == ["Who designed the engine?"]
    assert [s["node"] for s in o.trace] == [
        "decompose", "route", "retrieve", "assess", "route", "retrieve", "assess", "answer"]
    assert o.llm_calls == 6
    assert {c.chunk.doc_id for c in o.context} == {"A", "B"}
    assert set(o.timings) == {"retrieve", "rerank", "generate", "agent_overhead", "total"}


def test_garbage_json_falls_back(tiny_bundle):
    t = tools()
    llm = FakeLLM(responder(decompose="I think you should search.", route=["dense please"],
                            assess=["yes it is enough"]))
    o = _pipe(llm, tl=t).answer(tiny_bundle.questions[0])
    assert t["hybrid"].queries == [tiny_bundle.questions[0].question]  # default tool, original q
    assert o.answer == "Charles Babbage"


def test_max_steps_enforced(tiny_bundle):
    t = tools()
    follow = json.dumps({"sufficient": False, "follow_up": "more?"})
    llm = FakeLLM(responder(decompose='["q"]', route=['{"tool": "dense"}'] * 10,
                            assess=[follow] * 10))
    _pipe(llm, max_steps=3, tl=t).answer(tiny_bundle.questions[0])
    assert len(t["dense"].queries) == 3


def test_final_context_within_budget(tiny_bundle):
    long = [rc(f"D{i}", "word " * 300) for i in range(5)]
    t = {"dense": FakeRetriever("dense", long), "hybrid": FakeRetriever("hybrid", long),
         "graph": FakeRetriever("graph", [])}
    llm = FakeLLM(responder(decompose='["q"]', route=['{"tool": "dense"}'],
                            assess=['{"sufficient": true}']))
    o = _pipe(llm, budget=700, tl=t).answer(tiny_bundle.questions[0])
    assert o.context_tokens <= 700
    assert len(o.context) == 2
