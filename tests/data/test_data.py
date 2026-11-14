from collections import Counter

import pytest

from ragbench.data import hotpotqa, multihop_rag
from ragbench.data.sampling import stratified_sample
from ragbench.data.store import load_bundle, save_bundle


def test_store_roundtrip(tmp_path, tiny_bundle):
    save_bundle(tiny_bundle, tmp_path / "nested" / "ds", source="test", seed=1)
    loaded = load_bundle(tmp_path / "nested" / "ds")
    assert loaded == tiny_bundle


def test_load_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "nope")


def test_stratified_sample_is_proportional_and_seeded():
    items = [("a", i) for i in range(60)] + [("b", i) for i in range(30)] + [("c", i) for i in
                                                                             range(10)]
    s = stratified_sample(items, 20, lambda x: x[0], seed=7)
    assert Counter(x[0] for x in s) == {"a": 12, "b": 6, "c": 2}
    assert s == stratified_sample(items, 20, lambda x: x[0], seed=7)
    assert s != stratified_sample(items, 20, lambda x: x[0], seed=8)
    assert len(stratified_sample(items, 7, lambda x: x[0], seed=7)) == 7
    assert sorted(stratified_sample(items, 500, lambda x: x[0], seed=7)) == sorted(items)


def _hotpot_row(i, qtype, titles, gold):
    return {
        "id": f"h{i}", "question": f"q{i}?", "answer": f"a{i}", "type": qtype,
        "supporting_facts": {"title": gold, "sent_id": [0] * len(gold)},
        "context": {"title": titles, "sentences": [[f"{t} first.", " Second."] for t in titles]},
    }


def test_hotpotqa_from_rows():
    rows = [
        _hotpot_row(0, "bridge", ["AC/DC", "X", "Y"], ["AC/DC", "X", "AC/DC"]),
        _hotpot_row(1, "comparison", ["X", "Z"], ["Z"]),
    ]
    b = hotpotqa.from_rows(rows, 2, seed=42)
    assert sorted(d.doc_id for d in b.documents) == ["AC/DC", "X", "Y", "Z"]  # X deduplicated
    doc = next(d for d in b.documents if d.doc_id == "AC/DC")
    assert doc.text == "AC/DC\nAC/DC first. Second."
    q = next(q for q in b.questions if q.qid == "h0")
    assert q.gold_doc_ids == ["AC/DC", "X"] and q.answers == ["a0"] and q.qtype == "bridge"


def _corpus(n):
    return [{"title": f"T{i}", "source": "The Verge", "published_at": "2023-10-01",
             "url": f"http://x/{i}", "body": f"body {i}"} for i in range(n)]


def _query(i, qtype, evidence):
    return {"query": f"q{i}?", "answer": "Yes", "question_type": qtype,
            "evidence_list": [{"title": f"T{e}", "url": f"http://x/{e}"} for e in evidence]}


def test_multihop_rag_from_rows():
    queries = [_query(0, "comparison_query", [1, 2, 1]), _query(1, "null_query", [3])]
    b = multihop_rag.from_rows(queries, _corpus(10), 2, seed=42)
    assert len(b.documents) == 10
    assert b.documents[1].text == "T1\nThe Verge, 2023-10-01\n\nbody 1"
    by_qid = {q.qid: q for q in b.questions}
    assert by_qid["mhr-0"].gold_doc_ids == ["T1", "T2"]
    assert by_qid["mhr-1"].gold_doc_ids == []  # null questions have no retrieval gold


def test_multihop_rag_dev_corpus_keeps_gold():
    queries = [_query(0, "comparison_query", [1, 2])]
    b = multihop_rag.from_rows(queries, _corpus(10), 1, seed=42, dev_extra_docs=3)
    ids = {d.doc_id for d in b.documents}
    assert len(ids) == 5 and {"T1", "T2"} <= ids


def test_multihop_rag_unknown_evidence_raises():
    with pytest.raises(ValueError):
        multihop_rag.from_rows([_query(0, "comparison_query", [99])], _corpus(3), 1, seed=42)
