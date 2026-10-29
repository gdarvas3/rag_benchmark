import csv
import json

import pytest

from ragbench.data.store import save_bundle
from ragbench.eval.judge import to_ragas_sample
from ragbench.evaluate import evaluate_run
from ragbench.resources import Resources
from ragbench.runner import run_experiment
from ragbench.types import Chunk, PipelineOutput, RetrievedChunk
from tests.test_runner import make_cfg

ANSWERS = {"q1": "Charles Babbage", "q2": "Mars", "q3": "Danube"}


class AnswerPipeline:
    def __init__(self, name):
        self.name = name

    def answer(self, q):
        rc = RetrievedChunk(Chunk(f"{q.gold_doc_ids[0]}::0", q.gold_doc_ids[0], "ctx"), 1.0,
                            "dense")
        ans = ANSWERS[q.qid] if self.name == "dense" else "no idea"
        cands = [rc] if self.name != "closed_book" else []
        return PipelineOutput(q.qid, self.name, ans, cands, cands, 3, {"total": 0.5}, 1, 10, 2)


def _run(tmp_path, tiny_bundle):
    cfg = make_cfg(tmp_path, ["closed_book", "dense"])
    save_bundle(tiny_bundle, cfg.dataset_dir)
    return run_experiment(cfg, run_name="e", resources=Resources(cfg, bundle=tiny_bundle),
                          pipeline_factory=lambda v, r, c: AnswerPipeline(v))


def test_evaluate_writes_summary(tmp_path, tiny_bundle):
    run_dir = _run(tmp_path, tiny_bundle)
    evaluate_run(run_dir, judge=False)
    with open(run_dir / "summary.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    f1 = {r["variant"]: float(r["mean"]) for r in rows if r["metric"] == "f1"}
    assert f1 == {"closed_book": 0.0, "dense": 2 / 3}  # q2 answer is wrong
    recall = [r for r in rows if r["metric"] == "recall@5" and r["variant"] == "dense"]
    assert float(recall[0]["mean"]) == pytest.approx(2 / 3)  # q1, q3: 1 of 2 gold; q2: 1 of 1
    scores = [json.loads(x) for x in
              (run_dir / "dense" / "scores.jsonl").read_text("utf-8").splitlines()]
    assert {s["qid"] for s in scores} == {"q1", "q2", "q3"}
    assert (run_dir / "comparisons.csv").exists()
    assert json.loads((run_dir / "summary.json").read_text("utf-8"))["dense"]["f1"]["n"] == 3


def test_evaluate_with_fake_judge(tmp_path, tiny_bundle):
    run_dir = _run(tmp_path, tiny_bundle)

    class FakeJudge:
        def score(self, samples):
            return [{"faithfulness": 1.0, "answer_relevancy": 0.5} for _ in samples]

    evaluate_run(run_dir, judge=True, judge_factory=lambda cfg: FakeJudge())
    summary = json.loads((run_dir / "summary.json").read_text("utf-8"))
    assert summary["dense"]["faithfulness"]["mean"] == 1.0


def test_ragas_sample_shape(tiny_bundle):
    q = tiny_bundle.questions[0]
    rc = RetrievedChunk(Chunk("A::0", "A", "Ada text"), 1.0, "dense")
    o = PipelineOutput(q.qid, "dense", "Babbage", [rc], [rc], 2, {}, 1, 1, 1)
    assert to_ragas_sample(o, q) == {
        "user_input": q.question,
        "response": "Babbage",
        "retrieved_contexts": ["Ada text"],
        "reference": "Charles Babbage",
    }
