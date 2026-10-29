"""Core data types shared by every module."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    qid: str
    question: str
    answers: list[str]
    gold_doc_ids: list[str]
    qtype: str


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text. ``doc_id == ""`` marks a graph KG summary with no source doc."""

    chunk_id: str
    doc_id: str
    text: str


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    source: str  # dense | hybrid | graph | graph_kg

    def to_dict(self) -> dict:
        return {"chunk": asdict(self.chunk), "score": self.score, "source": self.source}

    @classmethod
    def from_dict(cls, d: dict) -> RetrievedChunk:
        return cls(Chunk(**d["chunk"]), float(d["score"]), d["source"])


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cached: bool


@dataclass
class PipelineOutput:
    qid: str
    variant: str
    answer: str
    candidates: list[RetrievedChunk]
    context: list[RetrievedChunk]
    context_tokens: int
    timings: dict[str, float]
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    trace: list[dict] = field(default_factory=list)
    cached_calls: int = 0  # LLM calls answered from the response cache
    llm_seconds: float = 0.0  # summed original latency of all LLM calls, cached ones included

    def to_dict(self) -> dict:
        d = asdict(self)
        d["candidates"] = [c.to_dict() for c in self.candidates]
        d["context"] = [c.to_dict() for c in self.context]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> PipelineOutput:
        d = dict(d)
        d["candidates"] = [RetrievedChunk.from_dict(c) for c in d["candidates"]]
        d["context"] = [RetrievedChunk.from_dict(c) for c in d["context"]]
        return cls(**d)


@dataclass
class DatasetBundle:
    name: str
    documents: list[Document]
    questions: list[Question]
