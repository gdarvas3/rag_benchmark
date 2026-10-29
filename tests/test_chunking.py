from ragbench.chunking import chunk_documents
from ragbench.config import ChunkingConfig
from ragbench.text import count_tokens, decode_tokens, encode_tokens
from ragbench.types import Document


def _long_doc(n_tokens: int) -> Document:
    # " w{i}" style words; build text until it has exactly n_tokens tokens
    words, text = 0, ""
    while count_tokens(text) < n_tokens:
        text += f" word{words % 7}"
        words += 1
    toks = encode_tokens(text)[:n_tokens]
    return Document("d", "D", decode_tokens(toks))


def test_document_strategy_one_chunk_each():
    docs = [Document("a", "A", "alpha text"), Document("b", "B", "beta text")]
    chunks = chunk_documents(docs, ChunkingConfig(strategy="document"))
    assert [(c.chunk_id, c.doc_id, c.text) for c in chunks] == [
        ("a::0", "a", "alpha text"),
        ("b::0", "b", "beta text"),
    ]


def test_fixed_windows_overlap():
    doc = _long_doc(600)
    chunks = chunk_documents(
        [doc], ChunkingConfig(strategy="fixed", chunk_tokens=256, overlap_tokens=32)
    )
    assert [c.chunk_id for c in chunks] == ["d::0", "d::1", "d::2"]
    t0, t1 = encode_tokens(chunks[0].text), encode_tokens(chunks[1].text)
    assert len(t0) == 256
    assert t0[-32:] == t1[:32]


def test_short_doc_single_chunk():
    chunks = chunk_documents(
        [Document("s", "S", "short one")], ChunkingConfig(strategy="fixed", chunk_tokens=256)
    )
    assert len(chunks) == 1 and chunks[0].text == "short one"
