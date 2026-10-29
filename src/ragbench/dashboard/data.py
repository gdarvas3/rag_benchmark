"""Read-only access to run directories for the dashboard (no Streamlit imports here)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from ragbench.data.store import load_bundle
from ragbench.evaluate import load_outputs
from ragbench.types import PipelineOutput, Question


@dataclass(frozen=True)
class RunInfo:
    name: str
    path: Path
    dataset: str
    variants: list[str]
    started: str
    evaluated: bool
    generator_model: str = ""


def list_runs(results_dir: Path) -> list[RunInfo]:
    runs = []
    for meta_path in sorted(Path(results_dir).glob("*/meta.json")):
        meta = json.loads(meta_path.read_text("utf-8"))
        path = meta_path.parent
        runs.append(RunInfo(
            name=path.name, path=path, dataset=meta.get("dataset", ""),
            variants=sorted(p.parent.name for p in path.glob("*/outputs.jsonl")),
            started=meta.get("started", ""), evaluated=(path / "summary.json").exists(),
            generator_model=meta.get("generator_model", ""),
        ))
    return sorted(runs, key=lambda r: r.started, reverse=True)


def load_summary(run: RunInfo) -> pd.DataFrame:
    summary = json.loads((run.path / "summary.json").read_text("utf-8"))
    rows = [{"variant": v, "metric": m, **s} for v, ms in summary.items() for m, s in ms.items()]
    return pd.DataFrame(rows, columns=["variant", "metric", "mean", "lo", "hi", "n"])


def load_comparisons(run: RunInfo) -> pd.DataFrame:
    path = run.path / "comparisons.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_questions(run: RunInfo) -> dict[str, Question]:
    cfg = yaml.safe_load((run.path / "config.yaml").read_text("utf-8"))
    try:
        return {q.qid: q for q in load_bundle(Path(cfg["dataset_dir"])).questions}
    except FileNotFoundError:
        return {}


def load_question_table(run: RunInfo) -> pd.DataFrame:
    questions = load_questions(run)
    rows = []
    for v in run.variants:
        scores_path = run.path / v / "scores.jsonl"
        scores = {}
        if scores_path.exists():
            with open(scores_path, encoding="utf-8") as f:
                scores = {s["qid"]: s for s in map(json.loads, f) if s}
        for o in load_outputs(run.path / v / "outputs.jsonl"):
            q = questions.get(o.qid)
            rows.append({
                "qid": o.qid, "variant": v,
                "question": q.question if q else "", "qtype": q.qtype if q else "",
                "gold": " | ".join(q.answers) if q else "", "answer": o.answer,
                **{k: val for k, val in scores.get(o.qid, {}).items() if k != "qid"},
            })
    return pd.DataFrame(rows)


def load_output(run: RunInfo, variant: str, qid: str) -> PipelineOutput:
    return next(o for o in load_outputs(run.path / variant / "outputs.jsonl") if o.qid == qid)
