"""HotpotQA, distractor setting: a closed corpus from the sampled questions' paragraphs."""

from __future__ import annotations

from collections.abc import Iterable

from ragbench.data.sampling import stratified_sample
from ragbench.types import DatasetBundle, Document, Question

HF_PATH = "hotpotqa/hotpot_qa"
HF_CONFIG = "distractor"
HF_SPLIT = "validation"


def from_rows(rows: Iterable[dict], n: int, seed: int) -> DatasetBundle:
    """Sample ``n`` questions (stratified by bridge/comparison) and collect their gold and
    distractor paragraphs. The paragraph title is the document id and also starts its text."""
    sampled = stratified_sample(list(rows), n, lambda r: r["type"], seed)
    documents: dict[str, Document] = {}
    questions = []
    for r in sampled:
        ctx = r["context"]
        for title, sentences in zip(ctx["title"], ctx["sentences"]):
            if title not in documents:
                documents[title] = Document(title, title, f"{title}\n{''.join(sentences).strip()}")
        gold = list(dict.fromkeys(r["supporting_facts"]["title"]))
        questions.append(Question(r["id"], r["question"], [r["answer"]], gold, r["type"]))
    return DatasetBundle("hotpotqa", list(documents.values()), questions)


def build(n: int, seed: int) -> DatasetBundle:
    from datasets import load_dataset

    return from_rows(load_dataset(HF_PATH, HF_CONFIG, split=HF_SPLIT), n, seed)
