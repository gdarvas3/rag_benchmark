import os
import urllib.request

import pytest

from ragbench.retrieval.graph import to_retrieved

DATA = {
    "status": "success",
    "data": {
        "entities": [
            {"entity_name": "Ada Lovelace", "entity_type": "person",
             "description": "Wrote the first program.", "file_path": "A"},
        ],
        "relationships": [
            {"src_id": "Ada Lovelace", "tgt_id": "Analytical Engine",
             "description": "Programmed the engine.", "file_path": "A<SEP>B"},
        ],
        "chunks": [
            {"content": "Ada Lovelace wrote...", "file_path": "A", "chunk_id": "chunk-1"},
            {"content": "The Analytical Engine...", "file_path": "B", "chunk_id": "chunk-2"},
            {"content": "Extra", "file_path": "C", "chunk_id": "chunk-3"},
        ],
    },
}


def test_parse_structured_result():
    out = to_retrieved(DATA, top_n=2)
    assert [o.source for o in out] == ["graph_kg", "graph_kg", "graph", "graph"]
    assert out[0].chunk.doc_id == "" and "Ada Lovelace" in out[0].chunk.text
    assert "Analytical Engine" in out[1].chunk.text
    assert [o.chunk.doc_id for o in out[2:]] == ["A", "B"]
    assert out[2].chunk.chunk_id == "chunk-1"
    assert out[2].score > out[3].score


def test_no_entities_returns_empty():
    assert to_retrieved({"status": "success", "data": {}}, top_n=5) == []
    assert to_retrieved({"status": "failure", "message": "no context"}, top_n=5) == []


def _ollama_up() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except OSError:
        return False


@pytest.mark.integration
@pytest.mark.skipif(not _ollama_up(), reason="Ollama not running")
def test_graph_build_and_retrieve(tmp_path, tiny_bundle):
    from ragbench.config import LLMConfig
    from ragbench.embed import FastEmbedDense
    from ragbench.llm import LLMClient
    from ragbench.retrieval.graph import GraphIndex, GraphRetriever

    model = os.environ.get("RAGBENCH_TEST_MODEL", "qwen3:1.7b")
    llm = LLMClient(LLMConfig(base_url="http://localhost:11434/v1", model=model))
    idx = GraphIndex(tmp_path / "g", llm, FastEmbedDense("BAAI/bge-small-en-v1.5"), 256)
    idx.build(tiny_bundle.documents)
    assert idx.exists()
    hits = GraphRetriever(idx).retrieve("Where is Zyxquor mined?", 5)
    assert "C" in [h.chunk.doc_id for h in hits]


def test_lightrag_wiring_with_fake_llm(tmp_path, tiny_bundle, fake_dense):
    """No real LLM: extraction yields no entities, but storage, insert and query must work."""
    from ragbench.retrieval.graph import GraphIndex, GraphRetriever
    from tests.conftest import FakeLLM

    llm = FakeLLM(lambda messages: "")
    idx = GraphIndex(tmp_path / "g", llm, fake_dense, 256)
    try:
        idx.build(tiny_bundle.documents[:2])
        assert idx.exists()
        assert llm.calls >= 1  # extraction went through our client
        hits = GraphRetriever(idx, mode="hybrid").retrieve("Ada Lovelace", 5)
        assert isinstance(hits, list)
    finally:
        idx.close()
