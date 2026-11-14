"""Unified on-disk format: ``documents.jsonl``, ``questions.jsonl`` and ``meta.json``."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from ragbench.types import DatasetBundle, Document, Question


def _write_jsonl(path: Path, rows: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(asdict(row), ensure_ascii=False) + "\n" for row in rows)


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_bundle(bundle: DatasetBundle, out_dir: Path, **meta) -> None:
    """Write a bundle; ``meta`` (source, seed, ...) is stored next to it for provenance."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "documents.jsonl", bundle.documents)
    _write_jsonl(out_dir / "questions.jsonl", bundle.questions)
    qtypes: dict[str, int] = {}
    for q in bundle.questions:
        qtypes[q.qtype] = qtypes.get(q.qtype, 0) + 1
    info = {"name": bundle.name, "n_documents": len(bundle.documents),
            "n_questions": len(bundle.questions), "qtypes": qtypes, **meta}
    (out_dir / "meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), "utf-8")


def load_bundle(dataset_dir: Path) -> DatasetBundle:
    """Raises ``FileNotFoundError`` if the directory was not prepared."""
    dataset_dir = Path(dataset_dir)
    documents = [Document(**d) for d in _read_jsonl(dataset_dir / "documents.jsonl")]
    questions = [Question(**q) for q in _read_jsonl(dataset_dir / "questions.jsonl")]
    meta_path = dataset_dir / "meta.json"
    name = (json.loads(meta_path.read_text("utf-8")).get("name") if meta_path.exists()
            else None) or dataset_dir.name
    return DatasetBundle(name, documents, questions)
