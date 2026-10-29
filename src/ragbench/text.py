"""Model-agnostic token counting (tiktoken cl100k_base) used for every budget."""

from __future__ import annotations

from functools import lru_cache

import tiktoken


@lru_cache(maxsize=1)
def _enc() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def encode_tokens(text: str) -> list[int]:
    return _enc().encode(text, disallowed_special=())


def decode_tokens(tokens: list[int]) -> str:
    return _enc().decode(tokens)


def count_tokens(text: str) -> int:
    return len(encode_tokens(text))
