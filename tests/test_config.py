import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ragbench.config import ExperimentConfig, load_config
from ragbench.types import Chunk, PipelineOutput, RetrievedChunk

ROOT = Path(__file__).resolve().parents[1]


def test_load_dev_config():
    cfg = load_config(ROOT / "configs" / "dev_hotpotqa.yaml")
    assert cfg.budget_tokens == 2000
    assert cfg.generator.temperature == 0.0
    assert "dense" in cfg.variants


def test_unknown_variant_rejected():
    base = load_config(ROOT / "configs" / "dev_hotpotqa.yaml").model_dump()
    base["variants"] = ["dense", "bogus"]
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(base)


def test_pipeline_output_roundtrip():
    rc = RetrievedChunk(Chunk("d1::0", "d1", "Árvíztűrő tükörfúrógép"), 0.75, "dense")
    o = PipelineOutput(
        qid="q1", variant="dense", answer="yes", candidates=[rc], context=[rc],
        context_tokens=7, timings={"total": 1.5}, llm_calls=1, prompt_tokens=100,
        completion_tokens=3, trace=[{"node": "answer"}],
    )
    assert PipelineOutput.from_dict(json.loads(json.dumps(o.to_dict()))) == o
