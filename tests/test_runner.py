import json
from pathlib import Path

import pytest

from ragbench.chunking import chunk_documents
from ragbench.config import VARIANTS, ChunkingConfig, ExperimentConfig, LLMConfig
from ragbench.pipelines.registry import build_pipeline
from ragbench.resources import Resources
from ragbench.retrieval.qdrant_index import QdrantIndex
from ragbench.runner import run_experiment
from ragbench.types import PipelineOutput
from tests.conftest import FakeLLM

LLM = LLMConfig(base_url="http://localhost:11434/v1", model="fake")


def make_cfg(tmp_path: Path, variants=("closed_book", "dense")) -> ExperimentConfig:
    return ExperimentConfig(
        name="t", dataset_dir=tmp_path / "ds", index_dir=tmp_path / "idx",
        results_dir=tmp_path / "results", cache_path=tmp_path / "c.sqlite",
        variants=list(variants), generator=LLM, judge=LLM,
        chunking=ChunkingConfig(strategy="document"),
    )


class FakeGraphIndex:
    def query(self, query, mode, top_n):
        return {"status": "success", "data": {}}


@pytest.fixture
def resources(tmp_path, tiny_bundle, fake_dense, fake_sparse):
    cfg = make_cfg(tmp_path, VARIANTS)
    q = QdrantIndex(":memory:", "t", fake_dense, fake_sparse)
    q.build(chunk_documents(tiny_bundle.documents, cfg.chunking))
    res = Resources(cfg, bundle=tiny_bundle, dense=fake_dense, sparse=fake_sparse, qdrant=q,
                    graph=FakeGraphIndex(), llm=FakeLLM(lambda m: "x"),
                    reranker_scorer=lambda q, ts: [float(len(t)) for t in ts])
    return cfg, res


def test_registry_builds_all_variants(resources, tiny_bundle):
    cfg, res = resources
    for v in VARIANTS:
        p = build_pipeline(v, res, cfg)
        assert p.name == v
        o = p.answer(tiny_bundle.questions[0])
        assert o.variant == v
    assert build_pipeline("dense_rerank", res, cfg).reranker is not None
    assert build_pipeline("dense", res, cfg).reranker is None


class FlakyPipeline:
    def __init__(self, name, fail_on=None):
        self.name = name
        self.fail_on = fail_on
        self.answered = []

    def answer(self, q):
        if q.qid == self.fail_on:
            raise RuntimeError("endpoint down")
        self.answered.append(q.qid)
        return PipelineOutput(q.qid, self.name, "a", [], [], 0, {"total": 0.1}, 1, 1, 1)


def test_run_writes_layout(tmp_path, tiny_bundle):
    cfg = make_cfg(tmp_path)
    res = Resources(cfg, bundle=tiny_bundle)
    run_dir = run_experiment(cfg, run_name="r1", resources=res,
                             pipeline_factory=lambda v, r, c: FlakyPipeline(v))
    assert run_dir == tmp_path / "results" / "r1"
    meta = json.loads((run_dir / "meta.json").read_text("utf-8"))
    assert meta["status"] == "complete" and meta["generator_model"] == "fake"
    assert {"peak_rss_mb", "rss_growth_mb"} <= set(meta["variants"]["dense"])
    assert (run_dir / "config.yaml").exists()
    for v in ("closed_book", "dense"):
        lines = (run_dir / v / "outputs.jsonl").read_text("utf-8").splitlines()
        assert len(lines) == 3
        assert PipelineOutput.from_dict(json.loads(lines[0])).variant == v


def test_resume_skips_done(tmp_path, tiny_bundle):
    cfg = make_cfg(tmp_path, ["dense"])
    res = Resources(cfg, bundle=tiny_bundle)
    with pytest.raises(RuntimeError):
        run_experiment(cfg, run_name="r", resources=res,
                       pipeline_factory=lambda v, r, c: FlakyPipeline(v, fail_on="q2"))
    out = tmp_path / "results" / "r" / "dense" / "outputs.jsonl"
    assert len(out.read_text("utf-8").splitlines()) == 1
    second = FlakyPipeline("dense")
    run_experiment(cfg, run_name="r", resources=res, pipeline_factory=lambda v, r, c: second)
    assert second.answered == ["q2", "q3"]
    assert len(out.read_text("utf-8").splitlines()) == 3


def test_question_limit(tmp_path, tiny_bundle):
    cfg = make_cfg(tmp_path, ["dense"]).model_copy(update={"question_limit": 2})
    run_dir = run_experiment(cfg, run_name="lim", resources=Resources(cfg, bundle=tiny_bundle),
                             pipeline_factory=lambda v, r, c: FlakyPipeline(v))
    assert len((run_dir / "dense" / "outputs.jsonl").read_text("utf-8").splitlines()) == 2


def test_graph_llm_timeout_covers_client_retries(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg.generator = g = LLM.model_copy(update={"timeout_s": 600})
    idx = Resources(cfg, llm=FakeLLM(), dense=object()).graph
    assert idx.llm_timeout_s >= g.timeout_s * (g.max_retries + 1)


def test_resume_refuses_changed_config(tmp_path, tiny_bundle):
    cfg = make_cfg(tmp_path, ["dense"])
    res = Resources(cfg, bundle=tiny_bundle)
    factory = lambda v, r, c: FlakyPipeline(v)
    run_experiment(cfg, run_name="r", resources=res, pipeline_factory=factory)
    changed = cfg.model_copy(update={"budget_tokens": 500})
    with pytest.raises(ValueError, match="budget_tokens"):
        run_experiment(changed, run_name="r", resources=res, pipeline_factory=factory)
    saved = (tmp_path / "results" / "r" / "config.yaml").read_text("utf-8")
    assert "budget_tokens: 2000" in saved
    # adding variants or questions to a run is fine
    more = cfg.model_copy(update={"variants": ["dense", "closed_book"], "question_limit": 3})
    run_experiment(more, run_name="r", resources=res, pipeline_factory=factory)
    run_experiment(changed, run_name="r", resources=res, pipeline_factory=factory, force=True)
