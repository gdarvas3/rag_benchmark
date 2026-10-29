import pytest

pytestmark = pytest.mark.integration


def test_fastembed_dense_dim():
    from ragbench.embed import FastEmbedDense

    e = FastEmbedDense("BAAI/bge-small-en-v1.5")
    assert e.dim == 384
    assert len(e.embed_documents(["a", "b"])) == 2


def test_fastembed_sparse_nonempty():
    from ragbench.embed import FastEmbedSparse

    idx, vals = FastEmbedSparse("Qdrant/bm25").encode_query("capital of Hungary")
    assert idx and len(idx) == len(vals)
