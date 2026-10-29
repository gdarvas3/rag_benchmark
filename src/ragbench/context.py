"""Pack ranked chunks into the shared final-context token budget."""

from __future__ import annotations

from ragbench.text import count_tokens
from ragbench.types import RetrievedChunk


def pack_context(
    chunks: list[RetrievedChunk],
    budget_tokens: int,
    max_share: dict[str, float] | None = None,
) -> tuple[list[RetrievedChunk], int]:
    """Greedy in input order: skip items that do not fit (or exceed their source cap), keep going."""
    caps = {s: share * budget_tokens for s, share in (max_share or {}).items()}
    used_by_source: dict[str, int] = {}
    seen: set[str] = set()
    packed: list[RetrievedChunk] = []
    used = 0
    for c in chunks:
        if c.chunk.chunk_id in seen:
            continue
        n = count_tokens(c.chunk.text)
        if used + n > budget_tokens:
            continue
        if c.source in caps and used_by_source.get(c.source, 0) + n > caps[c.source]:
            continue
        seen.add(c.chunk.chunk_id)
        packed.append(c)
        used += n
        used_by_source[c.source] = used_by_source.get(c.source, 0) + n
    return packed, used
