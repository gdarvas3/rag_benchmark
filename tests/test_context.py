from ragbench.context import pack_context
from ragbench.text import count_tokens
from ragbench.types import Chunk, RetrievedChunk


def rc(cid, text, source="dense", doc="d"):
    return RetrievedChunk(Chunk(cid, doc, text), 1.0, source)


def words(n):
    return " ".join(["alpha"] * n)  # "alpha" + n-1 * " alpha" = n tokens


def test_pack_respects_budget():
    items = [rc(f"c{i}", words(40)) for i in range(10)]
    packed, used = pack_context(items, 100)
    assert [p.chunk.chunk_id for p in packed] == ["c0", "c1"]
    assert used == sum(count_tokens(p.chunk.text) for p in packed) <= 100


def test_pack_skips_oversized_then_continues():
    items = [rc("big", words(150)), rc("small", words(30))]
    packed, _ = pack_context(items, 100)
    assert [p.chunk.chunk_id for p in packed] == ["small"]


def test_pack_dedupes():
    items = [rc("a", words(10)), rc("a", words(10)), rc("b", words(10))]
    packed, used = pack_context(items, 100)
    assert [p.chunk.chunk_id for p in packed] == ["a", "b"]
    assert used == 20


def test_pack_kg_share_cap():
    items = [rc(f"kg{i}", words(20), "graph_kg", "") for i in range(5)] + [
        rc(f"t{i}", words(20), "graph") for i in range(5)
    ]
    packed, _ = pack_context(items, 100, max_share={"graph_kg": 0.5})
    kg = [p for p in packed if p.source == "graph_kg"]
    assert sum(count_tokens(p.chunk.text) for p in kg) <= 50
    assert len(kg) == 2
    assert len(packed) == 5
