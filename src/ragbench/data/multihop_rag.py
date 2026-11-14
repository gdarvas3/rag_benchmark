"""MultiHop-RAG (Tang & Yang, 2024): news articles with multi-document questions."""

from __future__ import annotations

import random
from collections.abc import Iterable

from ragbench.data.sampling import stratified_sample
from ragbench.types import DatasetBundle, Document, Question

HF_PATH = "yixuantt/MultiHopRAG"
NULL_TYPE = "null_query"


def _documents(corpus: Iterable[dict]) -> tuple[list[Document], dict[str, str], dict[str, str]]:
    """Documents plus url -> doc_id and title -> doc_id lookups for resolving evidence."""
    docs: list[Document] = []
    by_url: dict[str, str] = {}
    by_title: dict[str, str] = {}
    seen: set[str] = set()
    for a in corpus:
        title = (a.get("title") or "").strip()
        doc_id = title or a.get("url") or f"article-{len(docs)}"
        if doc_id in seen:  # distinct articles sharing a title
            doc_id = f"{doc_id} [{len(docs)}]"
        seen.add(doc_id)
        header = ", ".join(x for x in (a.get("source"), a.get("published_at")) if x)
        text = "\n".join(x for x in (title, header, "", a.get("body") or "") if x is not None)
        docs.append(Document(doc_id, title, text.strip()))
        if a.get("url"):
            by_url.setdefault(a["url"], doc_id)
        by_title.setdefault(title, doc_id)
    return docs, by_url, by_title


def from_rows(queries: Iterable[dict], corpus: Iterable[dict], n: int, seed: int,
              dev_extra_docs: int | None = None) -> DatasetBundle:
    """Sample ``n`` questions stratified by type. ``null_query`` questions get no gold documents.

    ``dev_extra_docs`` shrinks the corpus to the sampled questions' gold articles plus that many
    random others (development only: it makes retrieval easier than on the full corpus).
    """
    docs, by_url, by_title = _documents(corpus)
    rows = [{**r, "_i": i} for i, r in enumerate(queries)]
    sampled = stratified_sample(rows, n, lambda r: r["question_type"], seed)
    questions = []
    for r in sampled:
        gold: list[str] = []
        if r["question_type"] != NULL_TYPE:
            for ev in r.get("evidence_list") or []:
                doc_id = by_url.get(ev.get("url")) or by_title.get((ev.get("title") or "").strip())
                if doc_id is None:
                    raise ValueError(f"evidence article not in corpus: {ev.get('title')!r}")
                if doc_id not in gold:
                    gold.append(doc_id)
        questions.append(Question(f"mhr-{r['_i']}", r["query"], [str(r["answer"])], gold,
                                  r["question_type"]))
    if dev_extra_docs is not None:
        keep = {d for q in questions for d in q.gold_doc_ids}
        others = [d.doc_id for d in docs if d.doc_id not in keep]
        keep.update(random.Random(seed).sample(others, min(dev_extra_docs, len(others))))
        docs = [d for d in docs if d.doc_id in keep]
    return DatasetBundle("multihop_rag", docs, questions)


def build(n: int, seed: int, dev_extra_docs: int | None = None) -> DatasetBundle:
    from datasets import load_dataset

    queries = load_dataset(HF_PATH, "MultiHopRAG", split="train")
    corpus = load_dataset(HF_PATH, "corpus", split="train")
    return from_rows(queries, corpus, n, seed, dev_extra_docs)
