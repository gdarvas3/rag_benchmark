"""Prompt templates. Every variant uses the same answer prompt."""

from __future__ import annotations

from ragbench.types import RetrievedChunk

INSUFFICIENT = "Insufficient information."

ANSWER_SYSTEM = (
    "You are a question answering assistant. Answer using only the provided passages. "
    "Give the shortest possible answer: an entity, a number, a date, yes/no, or a short phrase. "
    "Do not explain. If the passages do not contain the answer, reply exactly: "
    f"{INSUFFICIENT}"
)

CLOSED_BOOK_SYSTEM = (
    "You are a question answering assistant. "
    "Give the shortest possible answer: an entity, a number, a date, yes/no, or a short phrase. "
    "Do not explain. If you do not know the answer, reply exactly: "
    f"{INSUFFICIENT}"
)


def format_passages(context: list[RetrievedChunk]) -> str:
    parts = []
    for i, c in enumerate(context, 1):
        label = c.chunk.doc_id or "knowledge graph"
        parts.append(f"Passage {i} [{label}]:\n{c.chunk.text}")
    return "\n\n".join(parts)


def answer_user(question: str, context: list[RetrievedChunk]) -> str:
    return f"{format_passages(context)}\n\nQuestion: {question}\nAnswer:"


def closed_book_user(question: str) -> str:
    return f"Question: {question}\nAnswer:"
