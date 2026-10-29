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


# --- agentic RAG ---------------------------------------------------------------------------

DECOMPOSE_SYSTEM = (
    "You plan searches for a question answering system. Break the user's question into 1 to 3 "
    "short, self-contained search queries that together cover the information needed. "
    'Reply with a JSON list of strings only, e.g. ["query one", "query two"].'
)

ROUTE_SYSTEM = (
    "You choose the best search tool for a query. Reply with JSON only: "
    '{"tool": "<tool name>"}.'
)

TOOL_DESCRIPTIONS = {
    "dense": "semantic search; best for paraphrased or descriptive queries",
    "hybrid": "keyword + semantic search; best for exact names, numbers and rare terms",
    "graph": "knowledge-graph search; best for relations between entities",
}

ASSESS_SYSTEM = (
    "You check whether the passages contain enough information to answer the question. "
    'Reply with JSON only: {"sufficient": true or false, "follow_up": "<one new search query '
    'or null>"}.'
)


def route_user(query: str, tools: list[str]) -> str:
    lines = "\n".join(f"- {t}: {TOOL_DESCRIPTIONS.get(t, t)}" for t in tools)
    return f"Tools:\n{lines}\n\nQuery: {query}"


def assess_user(question: str, context: list[RetrievedChunk]) -> str:
    return f"{format_passages(context)}\n\nQuestion: {question}"
