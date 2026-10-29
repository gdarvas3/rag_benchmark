"""Index building and resumable experiment runs."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import yaml

from ragbench.config import ExperimentConfig
from ragbench.profiling import MemorySampler, dir_size_bytes
from ragbench.resources import Resources
from ragbench.types import PipelineOutput


def _git_state() -> dict:
    def git(*args) -> str | None:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                                  encoding="utf-8").stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(status) if status
            is not None else None}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), "utf-8")


def _llm_usage(llm) -> tuple[int, int, int]:
    return llm.calls, llm.prompt_tokens, llm.completion_tokens


def build_indexes(cfg: ExperimentConfig, which: set[str], resources: Resources | None = None
                  ) -> dict:
    """Build missing indexes and record build cost in ``<index_dir>/index_stats.json``."""
    res = resources or Resources.from_config(cfg)
    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    stats_path = cfg.index_dir / "index_stats.json"
    stats = json.loads(stats_path.read_text("utf-8")) if stats_path.exists() else {}
    for kind in sorted(which):
        index = res.qdrant if kind == "qdrant" else res.graph
        if index.exists():
            continue
        before = _llm_usage(res.llm)
        t0 = time.perf_counter()
        with MemorySampler() as mem:
            if kind == "qdrant":
                index.build(res.chunks)
            else:
                index.build(res.bundle.documents)
        after = _llm_usage(res.llm)
        stats[kind] = {
            "build_seconds": time.perf_counter() - t0,
            "size_bytes": dir_size_bytes(cfg.index_dir / kind),
            "n_chunks": len(res.chunks) if kind == "qdrant" else None,
            "n_documents": len(res.bundle.documents),
            "llm_calls": after[0] - before[0],
            "prompt_tokens": after[1] - before[1],
            "completion_tokens": after[2] - before[2],
            "peak_rss_mb": mem.peak_mb,
            "built_at": _now(),
        }
        _write_json(stats_path, stats)
    return stats


def _done_qids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["qid"] for line in f if line.strip()}


def run_experiment(
    cfg: ExperimentConfig,
    run_name: str | None = None,
    variants: list[str] | None = None,
    resources: Resources | None = None,
    pipeline_factory: Callable | None = None,
) -> Path:
    """Answer every question with every variant; re-running the same ``run_name`` resumes."""
    if pipeline_factory is None:
        from ragbench.pipelines.registry import build_pipeline as pipeline_factory
    res = resources or Resources.from_config(cfg)
    run_dir = Path(cfg.results_dir) / (run_name or f"{cfg.name}-{datetime.now():%Y%m%d-%H%M%S}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True), "utf-8"
    )
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {
        "run_name": run_dir.name, "dataset": cfg.dataset_dir.name, "started": _now(),
        "variants": {},
    }
    meta.update(
        status="running", generator_model=cfg.generator.model, judge_model=cfg.judge.model,
        embedding_model=cfg.embedding_model, reranker_model=cfg.reranker_model,
        platform=platform.platform(), python=sys.version.split()[0], **_git_state(),
    )
    _write_json(meta_path, meta)

    questions = res.bundle.questions[: cfg.question_limit]
    for variant in variants or cfg.variants:
        out_path = run_dir / variant / "outputs.jsonl"
        out_path.parent.mkdir(exist_ok=True)
        done = _done_qids(out_path)
        todo = [q for q in questions if q.qid not in done]
        vmeta = meta["variants"].setdefault(variant, {})
        if todo:
            pipeline = pipeline_factory(variant, res, cfg)
            t0 = time.perf_counter()
            with MemorySampler() as mem, open(out_path, "a", encoding="utf-8") as f:
                try:
                    for q in todo:
                        o: PipelineOutput = pipeline.answer(q)
                        f.write(json.dumps(o.to_dict(), ensure_ascii=False) + "\n")
                        f.flush()
                finally:
                    vmeta["peak_rss_mb"] = max(vmeta.get("peak_rss_mb", 0.0), mem.peak_mb)
                    vmeta["wall_seconds"] = vmeta.get("wall_seconds", 0.0) + (
                        time.perf_counter() - t0)
                    _write_json(meta_path, meta)
        vmeta.setdefault("peak_rss_mb", 0.0)
        vmeta["n_outputs"] = len(_done_qids(out_path))
    meta.update(status="complete", finished=_now())
    _write_json(meta_path, meta)
    return run_dir
