"""Score a run: per-question metrics, optional judge, summary with CIs, paired comparisons."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path

import yaml

from ragbench.config import ExperimentConfig
from ragbench.data.store import load_bundle
from ragbench.eval.judge import to_ragas_sample
from ragbench.eval.scoring import score_output
from ragbench.eval.stats import bootstrap_ci, paired_bootstrap
from ragbench.types import PipelineOutput

COMPARE_METRICS = ("f1", "recall@5")


def load_outputs(path: Path) -> list[PipelineOutput]:
    with open(path, encoding="utf-8") as f:
        return [PipelineOutput.from_dict(json.loads(line)) for line in f if line.strip()]


def _default_judge(cfg: ExperimentConfig):
    from ragbench.eval.judge import RagasJudge

    return RagasJudge(cfg.judge, cfg.embedding_model,
                      cache_path=Path(cfg.cache_path).with_name("judge.sqlite"))


def _comparison_pairs(variants: list[str]) -> list[tuple[str, str]]:
    pairs = [(v, "closed_book") for v in variants if v != "closed_book" and
             "closed_book" in variants]
    pairs += [(v, v.removesuffix("_rerank")) for v in variants
              if v.endswith("_rerank") and v.removesuffix("_rerank") in variants]
    return pairs


def evaluate_run(run_dir: Path, judge: bool, judge_factory: Callable | None = None) -> Path:
    run_dir = Path(run_dir)
    cfg = ExperimentConfig.model_validate(
        yaml.safe_load((run_dir / "config.yaml").read_text("utf-8"))
    )
    questions = {q.qid: q for q in load_bundle(cfg.dataset_dir).questions}
    judge_obj = (judge_factory or _default_judge)(cfg) if judge else None

    variants = sorted(p.parent.name for p in run_dir.glob("*/outputs.jsonl"))
    scores: dict[str, dict[str, dict]] = {}
    for v in variants:
        outputs = load_outputs(run_dir / v / "outputs.jsonl")
        rows = [{"qid": o.qid, **score_output(o, questions[o.qid])} for o in outputs]
        if judge_obj is not None:
            samples = [to_ragas_sample(o, questions[o.qid]) for o in outputs]
            for row, js in zip(rows, judge_obj.score(samples)):
                row.update(js)
        with open(run_dir / v / "scores.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        scores[v] = {row["qid"]: row for row in rows}

    summary: dict[str, dict] = {}
    for v, by_qid in scores.items():
        metrics = sorted({k for row in by_qid.values() for k in row if k != "qid"})
        summary[v] = {}
        for m in metrics:
            vals = [row.get(m) for row in by_qid.values()]
            mean, lo, hi = bootstrap_ci(vals)
            summary[v][m] = {"mean": mean, "lo": lo, "hi": hi,
                             "n": sum(x is not None for x in vals)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    with open(run_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "metric", "mean", "lo", "hi", "n"])
        for v, ms in summary.items():
            for m, s in ms.items():
                w.writerow([v, m, s["mean"], s["lo"], s["hi"], s["n"]])

    with open(run_dir / "comparisons.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "baseline", "metric", "mean_diff", "lo", "hi", "p_value", "n"])
        for a, b in _comparison_pairs(variants):
            common = sorted(set(scores[a]) & set(scores[b]))
            for m in COMPARE_METRICS:
                r = paired_bootstrap([scores[a][q].get(m) for q in common],
                                     [scores[b][q].get(m) for q in common])
                w.writerow([a, b, m, r["mean_diff"], r["lo"], r["hi"], r["p_value"], r["n"]])
    return run_dir
