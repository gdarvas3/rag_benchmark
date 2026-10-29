"""Shared test fakes: deterministic encoders and a tiny dataset."""

from __future__ import annotations

import hashlib
import math
import re

import pytest

from ragbench.types import DatasetBundle, Document, Question

_WORD = re.compile(r"\w+", re.UNICODE)


def _h(token: str, mod: int) -> int:
    return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % mod


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(text)]


class FakeDense:
    """Hashed bag-of-words, L2-normalised."""

    dim = 64

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for t in _tokens(text):
            v[_h(t, self.dim)] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeSparse:
    """Term hash -> count."""

    def _enc(self, text):
        counts: dict[int, float] = {}
        for t in _tokens(text):
            k = _h(t, 1_000_003)
            counts[k] = counts.get(k, 0.0) + 1.0
        return list(counts), list(counts.values())

    def encode_documents(self, texts):
        return [self._enc(t) for t in texts]

    def encode_query(self, text):
        return self._enc(text)


@pytest.fixture
def fake_dense():
    return FakeDense()


@pytest.fixture
def fake_sparse():
    return FakeSparse()


@pytest.fixture
def tiny_bundle() -> DatasetBundle:
    docs = [
        Document("A", "Ada Lovelace", "Ada Lovelace wrote the first published computer program."),
        Document("B", "Analytical Engine", "The Analytical Engine was designed by Charles Babbage."),
        Document("C", "Zyxquor", "Zyxquor is a fictional mineral mined on the moon Tethys."),
        Document("D", "Budapest", "Budapest is the capital city of Hungary on the Danube."),
        Document("E", "Danube", "The Danube flows through Vienna, Budapest and Belgrade."),
        Document("F", "Python", "Python is a programming language created by Guido van Rossum."),
    ]
    qs = [
        Question("q1", "Who designed the engine Ada Lovelace programmed?", ["Charles Babbage"],
                 ["A", "B"], "bridge"),
        Question("q2", "Where is Zyxquor mined?", ["Tethys"], ["C"], "bridge"),
        Question("q3", "Which river flows through the capital of Hungary?", ["Danube"],
                 ["D", "E"], "bridge"),
    ]
    return DatasetBundle("tiny", docs, qs)


class FakeLLM:
    """Scripted LLM: responses is a list of strings or a callable(messages) -> str."""

    def __init__(self, responses=None):
        self.responses = responses if responses is not None else []
        self.prompts: list[list[dict]] = []
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def complete(self, messages, **params):
        from ragbench.llm.client import strip_reasoning
        from ragbench.types import LLMResult

        self.prompts.append(messages)
        if callable(self.responses):
            text = self.responses(messages)
        else:
            text = self.responses.pop(0) if self.responses else "default answer"
        self.calls += 1
        self.prompt_tokens += 10
        self.completion_tokens += 2
        return LLMResult(strip_reasoning(text), 10, 2, 0.0, False)


class FakeRetriever:
    def __init__(self, name, results):
        self.name = name
        self.results = results
        self.queries: list[str] = []

    def retrieve(self, query, top_n):
        self.queries.append(query)
        res = self.results(query) if callable(self.results) else self.results
        return list(res)[:top_n]
