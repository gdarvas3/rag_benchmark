"""RAG pipelines: Question -> PipelineOutput."""

from typing import Protocol

from ragbench.types import PipelineOutput, Question


class Pipeline(Protocol):
    name: str

    def answer(self, q: Question) -> PipelineOutput: ...
