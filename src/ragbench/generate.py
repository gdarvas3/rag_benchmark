"""Final answer generation."""

from __future__ import annotations

from ragbench import prompts
from ragbench.types import LLMResult, RetrievedChunk


def generate_answer(llm, question: str, context: list[RetrievedChunk] | None) -> LLMResult:
    """``context=None`` means closed-book (no retrieval at all)."""
    if context is None:
        messages = [
            {"role": "system", "content": prompts.CLOSED_BOOK_SYSTEM},
            {"role": "user", "content": prompts.closed_book_user(question)},
        ]
    else:
        messages = [
            {"role": "system", "content": prompts.ANSWER_SYSTEM},
            {"role": "user", "content": prompts.answer_user(question, context)},
        ]
    return llm.complete(messages)
