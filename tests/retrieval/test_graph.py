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


def test_kg_ids_are_stable_across_queries():
    other = {"status": "success", "data": {"entities": [
        {"entity_name": "Charles Babbage", "entity_type": "person", "description": "Inventor."},
    ]}}
    a, b = to_retrieved(DATA, top_n=0), to_retrieved(other, top_n=0)
    assert a[0].chunk.chunk_id != b[0].chunk.chunk_id
    assert to_retrieved(DATA, top_n=0)[0].chunk.chunk_id == a[0].chunk.chunk_id
    assert len({o.chunk.chunk_id for o in a}) == len(a)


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


def test_doc_ids_with_slashes_and_shared_basename_map_back(tmp_path, fake_dense):
    from ragbench.retrieval.graph import GraphIndex
    from ragbench.types import Document
    from tests.conftest import FakeLLM

    docs = [Document("Café Zürich/Ost", "Ost", "Zurich has a cafe in the east district."),
            Document("Other/Ost", "Ost", "Another place called Ost, far from Zurich."),
            Document("Plain", "Plain", "A plain document about nothing in particular.")]
    idx = GraphIndex(tmp_path / "g", FakeLLM(lambda m: ""), fake_dense, 256)
    try:
        idx.build(docs)  # raises if LightRAG dropped or failed any document
        assert set(idx.doc_map.values()) == {d.doc_id for d in docs}
        fps = list(idx.doc_map)
        assert all("/" not in fp and "\\" not in fp for fp in fps)
        result = {"status": "success", "data": {"chunks": [
            {"content": "x", "file_path": fp, "chunk_id": f"c{i}"} for i, fp in enumerate(fps)]}}
        assert {h.chunk.doc_id for h in to_retrieved(result, 5, idx.doc_map)} == {
            d.doc_id for d in docs}
    finally:
        idx.close()


def test_failed_documents_block_marker_and_are_retried(tmp_path, tiny_bundle, fake_dense):
    from ragbench.retrieval.graph import GraphIndex
    from tests.conftest import FakeLLM

    def broken(messages):
        raise RuntimeError("LLM down")

    docs = tiny_bundle.documents[:2]
    idx = GraphIndex(tmp_path / "g", FakeLLM(broken), fake_dense, 256)
    with pytest.raises(RuntimeError, match="failed"):
        idx.build(docs)
    assert not idx.exists()
    idx.close()

    idx = GraphIndex(tmp_path / "g", FakeLLM(lambda m: ""), fake_dense, 256)
    try:
        idx.build(docs)
        assert idx.exists()
    finally:
        idx.close()
