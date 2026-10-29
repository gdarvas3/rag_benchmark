"""Split documents into retrievable chunks."""

from __future__ import annotations

from ragbench.config import ChunkingConfig
from ragbench.text import decode_tokens, encode_tokens
from ragbench.types import Chunk, Document


def chunk_documents(docs: list[Document], cfg: ChunkingConfig) -> list[Chunk]:
    if cfg.strategy == "document":
        return [Chunk(f"{d.doc_id}::0", d.doc_id, d.text) for d in docs]
    if cfg.overlap_tokens >= cfg.chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than chunk_tokens")
    step = cfg.chunk_tokens - cfg.overlap_tokens
    chunks: list[Chunk] = []
    for d in docs:
        toks = encode_tokens(d.text)
        starts = range(0, max(len(toks) - cfg.overlap_tokens, 1), step)
        for i, s in enumerate(starts):
            text = decode_tokens(toks[s : s + cfg.chunk_tokens])
            chunks.append(Chunk(f"{d.doc_id}::{i}", d.doc_id, text))
    return chunks
