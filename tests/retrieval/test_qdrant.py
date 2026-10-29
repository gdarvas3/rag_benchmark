import pytest

from ragbench.chunking import chunk_documents
from ragbench.config import ChunkingConfig
from ragbench.retrieval.qdrant_index import DenseRetriever, HybridRetriever, QdrantIndex


@pytest.fixture
def index(tiny_bundle, fake_dense, fake_sparse):
    idx = QdrantIndex(":memory:", "t", fake_dense, fake_sparse)
    idx.build(chunk_documents(tiny_bundle.documents, ChunkingConfig(strategy="document")))
    return idx


def test_dense_finds_gold_doc(index):
    hits = DenseRetriever(index).retrieve("The Analytical Engine designed by Charles Babbage", 3)
    assert hits[0].chunk.doc_id == "B"
    assert hits[0].source == "dense"


def test_hybrid_exact_term_match(index):
    hits = HybridRetriever(index).retrieve("where is zyxquor", 2)
    assert "C" in [h.chunk.doc_id for h in hits]
    assert all(h.source == "hybrid" for h in hits)


def test_top_n_respected(index):
    assert len(DenseRetriever(index).retrieve("capital", 4)) == 4
    assert len(HybridRetriever(index).retrieve("capital", 2)) == 2


def test_empty_index_returns_empty(fake_dense, fake_sparse):
    idx = QdrantIndex(":memory:", "empty", fake_dense, fake_sparse)
    idx.build([])
    assert DenseRetriever(idx).retrieve("anything", 5) == []
    assert HybridRetriever(idx).retrieve("anything", 5) == []
