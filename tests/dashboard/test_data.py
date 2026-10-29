from ragbench.dashboard.data import (
    list_runs,
    load_comparisons,
    load_output,
    load_question_table,
    load_summary,
)
from ragbench.evaluate import evaluate_run
from tests.eval.test_evaluate import _run


def _evaluated_run(tmp_path, tiny_bundle):
    run_dir = _run(tmp_path, tiny_bundle)
    evaluate_run(run_dir, judge=False)
    (run_dir.parent / "broken").mkdir()  # no meta.json -> ignored
    return run_dir


def test_list_runs_ignores_incomplete(tmp_path, tiny_bundle):
    run_dir = _evaluated_run(tmp_path, tiny_bundle)
    runs = list_runs(run_dir.parent)
    assert [r.name for r in runs] == ["e"]
    r = runs[0]
    assert r.variants == ["closed_book", "dense"] and r.evaluated and r.dataset == "ds"


def test_summary_frame_columns(tmp_path, tiny_bundle):
    run = list_runs(_evaluated_run(tmp_path, tiny_bundle).parent)[0]
    df = load_summary(run)
    assert list(df.columns) == ["variant", "metric", "mean", "lo", "hi", "n"]
    assert df[(df.variant == "dense") & (df.metric == "f1")]["mean"].iloc[0] == 2 / 3
    assert not load_comparisons(run).empty


def test_question_table_one_row_per_qid_variant(tmp_path, tiny_bundle):
    run = list_runs(_evaluated_run(tmp_path, tiny_bundle).parent)[0]
    df = load_question_table(run)
    assert len(df) == 6
    assert {"qid", "variant", "question", "qtype", "gold", "answer", "f1", "recall@5",
            "total_s"} <= set(df.columns)
    row = df[(df.qid == "q2") & (df.variant == "dense")].iloc[0]
    assert row.answer == "Mars" and row.gold == "Tethys" and row.f1 == 0.0
    assert load_output(run, "dense", "q2").answer == "Mars"
