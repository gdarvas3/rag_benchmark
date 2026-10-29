import pytest

from ragbench.rerank import CrossEncoderReranker
from ragbench.types import Chunk, RetrievedChunk


def rc(cid, text, source="dense"):
    return RetrievedChunk(Chunk(cid, "" if source == "graph_kg" else cid, text), 0.0, source)


def length_scorer(query, texts):
    return [float(len(t)) for t in texts]


def test_rerank_orders_by_score():
    rr = CrossEncoderReranker("unused", scorer=length_scorer)
    out = rr.rerank("q", [rc("a", "x"), rc("b", "xxx"), rc("c", "xx")])
    assert [o.chunk.chunk_id for o in out] == ["b", "c", "a"]
    assert out[0].score == 3.0


def test_rerank_keeps_kg_first():
    rr = CrossEncoderReranker("unused", scorer=length_scorer)
    items = [rc("t1", "x", "graph"), rc("kg1", "kkkk", "graph_kg"), rc("t2", "xxxxx", "graph"),
             rc("kg2", "k", "graph_kg")]
    out = rr.rerank("q", items)
    assert [o.chunk.chunk_id for o in out] == ["kg1", "kg2", "t2", "t1"]


def test_rerank_empty():
    assert CrossEncoderReranker("unused", scorer=length_scorer).rerank("q", []) == []


@pytest.mark.integration
def test_real_cross_encoder_prefers_on_topic():
    rr = CrossEncoderReranker("BAAI/bge-reranker-base")
    out = rr.rerank("What is the capital of Hungary?", [
        rc("off", "Bananas are rich in potassium."),
        rc("on", "Budapest is the capital of Hungary."),
    ])
    assert out[0].chunk.chunk_id == "on"
