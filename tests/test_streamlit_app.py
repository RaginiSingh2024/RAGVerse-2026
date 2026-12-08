"""
tests/test_streamlit_app.py
---------------------------
Render tests for the Streamlit dashboard.

Uses Streamlit's built-in AppTest harness, which executes the real app script
in-process and records every widget, chart and exception. This exercises each
dashboard page, the navigation, the interactive controls and the CSV download
buttons without needing a browser.

The dashboard is a presentation layer only: it imports dataset.py, metrics.py
and analysis.py, so these tests also prove the UI wiring against the verified
calculation modules.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

pytest.importorskip("streamlit")
plotly = pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP_PATH = PROJECT_ROOT / "streamlit_app.py"

PAGES = [
    "Overview",
    "Dataset Explorer",
    "Hit Rate Analysis",
    "Precision & Recall",
    "MRR Analysis",
    "Retriever Comparison",
    "Recommendation",
]


def run_page(page: str) -> AppTest:
    """Bootstrap the app, navigate to `page`, and return the tested app."""
    app = AppTest.from_file(str(APP_PATH), default_timeout=180)
    app.run()
    assert not app.exception, f"Initial render failed: {app.exception}"
    app.sidebar.radio[0].set_value(page)
    app.run()
    return app


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_exception(page: str) -> None:
    app = run_page(page)
    assert not app.exception, f"{page} raised: {app.exception}"
    # Every page must draw at least one chart or table.
    assert app.get("plotly_chart") or app.dataframe, f"{page} rendered no chart or table"


def test_sidebar_lists_all_pages() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=180)
    app.run()
    assert app.sidebar.radio[0].options == PAGES


def test_overview_metrics_come_from_calculation_modules() -> None:
    """The KPI cards must show the values produced by metrics.py."""
    from metrics import build_result_tables, evaluate_all_retrievers
    from dataset import get_dataset

    ground_truth, retrieval_results = get_dataset()
    summary_df = build_result_tables(evaluate_all_retrievers(ground_truth, retrieval_results))[3]

    app = run_page("Overview")
    rendered = " ".join(markdown.value for markdown in app.markdown)

    best_mrr = max(summary_df["MRR"])
    best_recall = max(summary_df["Mean_Recall@5_Pct"])
    assert f"{best_mrr:.4f}" in rendered
    assert f"{best_recall:.2f}%" in rendered
    assert summary_df.loc[summary_df["MRR"].idxmax(), "Retriever"] in rendered


def test_csv_downloads_are_offered() -> None:
    app = run_page("Overview")
    assert len(app.download_button) >= 5


def test_hit_rate_cutoff_switch_rerenders() -> None:
    app = run_page("Hit Rate Analysis")
    app.radio(key="hit_cutoff").set_value(1).run()
    assert not app.exception, f"Hit@1 view failed: {app.exception}"
    app.radio(key="hit_cutoff").set_value(3).run()
    assert not app.exception, f"Hit@3 view failed: {app.exception}"


def test_dataset_explorer_switches_question() -> None:
    app = run_page("Dataset Explorer")
    app.selectbox[0].set_value(4).run()
    assert not app.exception, f"Question switch failed: {app.exception}"


def test_comparison_controls_rerender() -> None:
    app = run_page("Retriever Comparison")
    app.multiselect(key="cmp_retrievers").set_value(["R1 Dense", "R3 Hybrid"]).run()
    assert not app.exception, f"Retriever filter failed: {app.exception}"
    app.selectbox(key="cmp_metric").set_value("Recall@5").run()
    assert not app.exception, f"Metric switch failed: {app.exception}"


def test_comparison_requires_a_retriever() -> None:
    app = run_page("Retriever Comparison")
    app.multiselect(key="cmp_retrievers").set_value([]).run()
    assert not app.exception
    assert any("Select at least one" in info.value for info in app.info)


def test_recommendation_uses_analysis_module() -> None:
    from analysis import get_final_recommendation
    from metrics import build_result_tables, evaluate_all_retrievers
    from dataset import get_dataset

    ground_truth, retrieval_results = get_dataset()
    summary_df = build_result_tables(evaluate_all_retrievers(ground_truth, retrieval_results))[3]

    app = run_page("Recommendation")
    rendered = " ".join(markdown.value for markdown in app.markdown)
    assert "R3 Hybrid" in rendered
    assert get_final_recommendation(summary_df).splitlines()[2] in rendered
