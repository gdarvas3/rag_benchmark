"""Retriever protocol shared by all retrieval back-ends."""

from __future__ import annotations

from typing import Protocol

from ragbench.types import RetrievedChunk


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, top_n: int) -> list[RetrievedChunk]: ...
