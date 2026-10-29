"""Command-line interface: ragbench <command>."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(help="Comparative benchmark of RAG architectures.", no_args_is_help=True)


def _split(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


@app.command("prepare-data")
def prepare_data(
    dataset: Annotated[str, typer.Option(help="hotpotqa | multihop_rag")],
    n: Annotated[int, typer.Option(help="number of questions to sample")],
    out: Annotated[Path, typer.Option(help="output directory")],
    seed: int = 42,
    dev_extra_docs: Annotated[
        int | None, typer.Option(help="multihop_rag only: shrink corpus to gold + N random docs")
    ] = None,
):
    """Download a dataset, sample questions and write the unified JSONL format."""
    from ragbench.data import hotpotqa, multihop_rag
    from ragbench.data.store import save_bundle

    if dataset == "hotpotqa":
        bundle = hotpotqa.build(n, seed)
    elif dataset == "multihop_rag":
        bundle = multihop_rag.build(n, seed, dev_extra_docs)
    else:
        raise typer.BadParameter(f"unknown dataset {dataset!r}")
    save_bundle(bundle, out, source=dataset, seed=seed, n_requested=n,
                dev_extra_docs=dev_extra_docs)
    typer.echo(f"{out}: {len(bundle.questions)} questions, {len(bundle.documents)} documents")


@app.command("build-index")
def build_index(
    config: Path,
    only: Annotated[str | None, typer.Option(help="qdrant | graph")] = None,
):
    """Build the Qdrant and/or LightRAG index for a config (existing ones are kept)."""
    from ragbench.config import load_config
    from ragbench.runner import build_indexes

    cfg = load_config(config)
    which = {only} if only else {"qdrant", "graph"}
    stats = build_indexes(cfg, which)
    for kind, s in stats.items():
        typer.echo(f"{kind}: {s['build_seconds']:.1f}s, {s['size_bytes'] / 2**20:.1f} MB, "
                   f"{s['llm_calls']} LLM calls")


@app.command()
def run(
    config: Path,
    run_name: Annotated[str | None, typer.Option(help="re-use a name to resume")] = None,
    variants: Annotated[str | None, typer.Option(help="comma-separated subset")] = None,
    force: Annotated[bool, typer.Option(help="resume even if the run's config differs")] = False,
):
    """Run (or resume) an experiment."""
    from ragbench.config import load_config
    from ragbench.runner import run_experiment

    run_dir = run_experiment(load_config(config), run_name=run_name, variants=_split(variants),
                             force=force)
    typer.echo(f"results: {run_dir}")


@app.command()
def evaluate(
    run_dir: Path,
    judge: Annotated[bool, typer.Option(help="also score with the LLM judge (RAGAS)")] = True,
):
    """Score a run: per-question metrics, judge, summary with bootstrap CIs, comparisons."""
    from ragbench.evaluate import evaluate_run

    evaluate_run(run_dir, judge=judge)
    typer.echo(f"wrote {run_dir / 'summary.csv'} and {run_dir / 'comparisons.csv'}")


@app.command()
def dashboard(results_dir: Path = Path("results"), port: int = 8501):
    """Open the Streamlit dashboard."""
    import os
    import subprocess
    import sys

    app_path = Path(__file__).parent / "dashboard" / "app.py"
    env = dict(os.environ, RAGBENCH_RESULTS_DIR=str(results_dir))
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path),
                    "--server.port", str(port)], env=env, check=False)


if __name__ == "__main__":
    app()
