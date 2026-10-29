"""Tolerant JSON extraction from LLM output."""

from __future__ import annotations

import json
from typing import Any

from ragbench.llm.client import strip_reasoning

_DECODER = json.JSONDecoder()


def parse_json_loose(text: str) -> Any | None:
    """Return the first JSON object/array found in ``text`` (after removing reasoning)."""
    text = strip_reasoning(text)
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                value, _ = _DECODER.raw_decode(text, i)
                return value
            except json.JSONDecodeError:
                continue
    return None
