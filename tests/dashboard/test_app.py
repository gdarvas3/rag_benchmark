from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.dashboard.test_data import _evaluated_run

APP = Path(__file__).resolve().parents[2] / "src" / "ragbench" / "dashboard" / "app.py"


@pytest.mark.parametrize("page", ["Results", "Drill-down"])
def test_pages_render_without_exceptions(tmp_path, tiny_bundle, monkeypatch, page):
    run_dir = _evaluated_run(tmp_path, tiny_bundle)
    monkeypatch.setenv("RAGBENCH_RESULTS_DIR", str(run_dir.parent))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
    if page == "Drill-down":
        for choice in ("variants disagree", "all wrong"):
            at.radio[0].set_value(choice).run()
            assert not at.exception


def test_results_qtype_filter(tmp_path, tiny_bundle, monkeypatch):
    run_dir = _evaluated_run(tmp_path, tiny_bundle)
    monkeypatch.setenv("RAGBENCH_RESULTS_DIR", str(run_dir.parent))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.selectbox[0].set_value("bridge").run()
    assert not at.exception
