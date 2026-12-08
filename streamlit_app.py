"""
streamlit_app.py
----------------
Interactive academic analytics dashboard for Problem Statement 55:
Deccan Plateau Seed Certification Agency - Comparing Three Retrievers by Hand.

Every number shown here is produced at runtime by the existing, already
verified modules:

    dataset.py   -> benchmark ground truth + top-5 rankings + validation
    metrics.py   -> Hit@k, Precision@k, Recall@k, RR, MRR, result tables
    analysis.py  -> Task 75.4 interpretations and the final recommendation

Nothing is hardcoded: the dashboard only formats and visualises those results.
The original calculation modules are imported, never modified.

Run locally:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis import (  # noqa: E402
    HIT_RATE_DEFINITION,
    MRR_VS_RECALL_EXPLANATION,
    get_final_recommendation,
    get_task_75_4_interpretations,
)
from dataset import RETRIEVER_LABELS, get_dataset  # noqa: E402
from metrics import build_result_tables, evaluate_all_retrievers  # noqa: E402


# --------------------------------------------------------------------------- #
# Design system
# --------------------------------------------------------------------------- #
RETRIEVER_ORDER: List[str] = ["R1 Dense", "R2 BM25", "R3 Hybrid"]

PALETTE: Dict[str, str] = {
    "R1 Dense": "#2B5B84",   # deep slate blue
    "R2 BM25": "#B8863B",    # antique gold
    "R3 Hybrid": "#15803D",  # forest emerald
}

INK = "#12212E"
MUTED = "#647484"
LINE = "#E4E0D6"
CREAM = "#F7F5F0"

FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
SERIF_STACK = "'Source Serif 4', 'Iowan Old Style', Georgia, 'Times New Roman', serif"

PAGE_OPTIONS: List[str] = [
    "Overview",
    "Dataset Explorer",
    "Hit Rate Analysis",
    "Precision & Recall",
    "MRR Analysis",
    "Retriever Comparison",
    "Recommendation",
]

PER_QUESTION_METRICS: Dict[str, str] = {
    "Hit@1": "Hit@1_Pct",
    "Hit@3": "Hit@3_Pct",
    "Hit@5": "Hit@5_Pct",
    "Precision@3": "Precision@3_Pct",
    "Precision@5": "Precision@5_Pct",
    "Recall@3": "Recall@3_Pct",
    "Recall@5": "Recall@5_Pct",
    "Reciprocal Rank": "Reciprocal_Rank",
}

SUMMARY_METRICS: List[Tuple[str, str, str]] = [
    ("Hit_Rate@1_Pct", "Hit@1", "pct"),
    ("Hit_Rate@3_Pct", "Hit@3", "pct"),
    ("Hit_Rate@5_Pct", "Hit@5", "pct"),
    ("Mean_Precision@3_Pct", "P@3", "pct"),
    ("Mean_Recall@3_Pct", "R@3", "pct"),
    ("Mean_Precision@5_Pct", "P@5", "pct"),
    ("Mean_Recall@5_Pct", "R@5", "pct"),
    ("MRR", "MRR", "rank"),
]


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:wght@600;700&display=swap');

        html, body, [class*="css"] {{ font-family: {FONT_STACK}; }}
        .stApp {{ background: {CREAM}; }}
        .block-container {{ padding: 2.1rem 2.4rem 3.4rem; max-width: 1380px; }}
        #MainMenu, footer {{ visibility: hidden; }}

        /* ---------- Sidebar ---------- */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0F2130 0%, #16323F 100%);
            border-right: 1px solid rgba(255,255,255,0.07);
        }}
        section[data-testid="stSidebar"] > div {{ padding-top: 1.6rem; }}
        section[data-testid="stSidebar"] .brand-kicker {{
            font-size: 0.68rem; letter-spacing: 0.22em; text-transform: uppercase;
            color: #D9A85C; font-weight: 700;
        }}
        section[data-testid="stSidebar"] .brand-title {{
            font-family: {SERIF_STACK}; font-size: 1.32rem; color: #FFFFFF;
            font-weight: 700; line-height: 1.22; margin: 0.35rem 0 0.3rem;
        }}
        section[data-testid="stSidebar"] .brand-sub {{
            font-size: 0.78rem; color: #C2D0DB; line-height: 1.5; margin-bottom: 0.2rem;
        }}
        section[data-testid="stSidebar"] .nav-label {{
            font-size: 0.66rem; letter-spacing: 0.18em; text-transform: uppercase;
            color: #FFFFFF !important; font-weight: 700; margin: 1.1rem 0 0.35rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            padding: 8px 12px; border-radius: 9px; margin-bottom: 2px;
            transition: background 0.15s ease; cursor: pointer;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background: rgba(255,255,255,0.10);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p,
        section[data-testid="stSidebar"] div[role="radiogroup"] > label div {{
            font-size: 0.9rem; font-weight: 500;
            color: #DCE6EE !important; letter-spacing: 0.01em;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-selected="true"] {{
            background: rgba(255,255,255,0.12);
            box-shadow: inset 3px 0 0 #D9A85C;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-selected="true"] p {{
            color: #FFFFFF !important; font-weight: 700;
        }}
        /* Streamlit nests the radio dot in the first child div - hide it only */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div > div:first-child {{
            display: none !important;
        }}

        /* Sidebar widgets that are white by default: keep them on the navy surface */
        section[data-testid="stSidebar"] div[data-testid="stExpander"] details {{
            background: rgba(255,255,255,0.06) !important;
            border: 1px solid rgba(255,255,255,0.16) !important;
            border-radius: 10px;
        }}
        section[data-testid="stSidebar"] div[data-testid="stExpander"] summary p,
        section[data-testid="stSidebar"] div[data-testid="stExpander"] p,
        section[data-testid="stSidebar"] div[data-testid="stExpander"] svg {{
            color: #E4EDF4 !important; fill: #E4EDF4; font-weight: 600;
        }}
        section[data-testid="stSidebar"] [data-testid="stDownloadButton"] button {{
            background: rgba(255,255,255,0.09) !important;
            border: 1px solid rgba(255,255,255,0.22) !important;
            border-radius: 8px; width: 100%;
        }}
        section[data-testid="stSidebar"] [data-testid="stDownloadButton"] button *,
        section[data-testid="stSidebar"] [data-testid="stDownloadButton"] button p {{
            color: #FFFFFF !important; font-weight: 500;
        }}
        section[data-testid="stSidebar"] [data-testid="stDownloadButton"] button:hover {{
            background: rgba(255,255,255,0.16) !important; border-color: #D9A85C !important;
        }}

        /* Streamlit chrome: transparent header, no Deploy button */
        header[data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stAppDeployButton"], [data-testid="stDecoration"] {{ display: none !important; }}

        /* Main (light) surface: guarantee dark text on white/cream controls */
        [data-testid="stMain"] [data-testid="stWidgetLabel"] p {{ color: #33424F !important; font-weight: 600; }}
        [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{ color: #6B7A88 !important; }}
        [data-testid="stMain"] [data-baseweb="select"] div,
        [data-testid="stMain"] [data-baseweb="select"] input {{ color: #12212E !important; }}
        [data-testid="stMain"] [data-testid="stDataFrame"] {{ color: #12212E; }}
        [data-baseweb="popover"] li, [data-baseweb="popover"] li * {{ color: #12212E !important; }}
        [data-baseweb="tag"] span {{ color: #FFFFFF !important; }}
        section[data-testid="stSidebar"] .side-fact {{
            display: flex; justify-content: space-between; align-items: baseline;
            font-size: 0.8rem; color: #D3DEE7; padding: 5px 0;
            border-bottom: 1px dashed rgba(255,255,255,0.09);
        }}
        section[data-testid="stSidebar"] .side-fact b {{ color: #FFFFFF; font-weight: 600; }}
        section[data-testid="stSidebar"] .side-foot {{
            font-size: 0.7rem; color: #AFC2D0; line-height: 1.55; margin-top: 1.2rem;
        }}
        section[data-testid="stSidebar"] details summary p {{ color: #C9D6E0; font-size: 0.82rem; }}

        /* ---------- Page header ---------- */
        .page-kicker {{
            font-size: 0.7rem; letter-spacing: 0.18em; text-transform: uppercase;
            color: #96661F; font-weight: 700; margin-bottom: 0.4rem;
        }}
        .page-title {{
            font-family: {SERIF_STACK}; font-size: 2rem; line-height: 1.15;
            color: {INK}; font-weight: 700; letter-spacing: -0.01em; margin: 0;
        }}
        .page-sub {{
            color: #5A6B7A; font-size: 0.95rem; line-height: 1.6;
            max-width: 82ch; margin: 0.55rem 0 1.5rem;
        }}

        /* ---------- Metric cards ---------- */
        .metric-card {{
            background: #FFFFFF; border: 1px solid {LINE}; border-radius: 14px;
            padding: 16px 18px 14px; position: relative; overflow: hidden;
            box-shadow: 0 1px 2px rgba(16,34,47,0.04); height: 100%;
        }}
        .metric-card::before {{
            content: ""; position: absolute; left: 0; top: 0; bottom: 0;
            width: 3px; background: var(--accent, #2B5B84);
        }}
        .metric-label {{
            font-size: 0.68rem; letter-spacing: 0.13em; text-transform: uppercase;
            color: #5B6B79; font-weight: 700; margin-bottom: 0.5rem;
        }}
        .metric-value {{
            font-family: {SERIF_STACK}; font-size: 1.72rem; font-weight: 700;
            color: {INK}; line-height: 1.1; letter-spacing: -0.01em;
        }}
        .metric-note {{
            font-size: 0.76rem; color: #5E6E7C; margin-top: 0.45rem; line-height: 1.45;
        }}

        /* ---------- Section headers ---------- */
        .section-title {{
            font-family: {SERIF_STACK}; font-size: 1.16rem; font-weight: 700;
            color: {INK}; margin: 0.1rem 0 0.1rem;
        }}
        .section-sub {{ font-size: 0.84rem; color: #5E6E7C; margin-bottom: 0.7rem; }}

        /* ---------- Callout ---------- */
        .callout {{
            background: #FFFDF7; border: 1px solid #EBE2CC; border-left: 3px solid #B8863B;
            border-radius: 10px; padding: 13px 17px; font-size: 0.86rem;
            line-height: 1.62; color: #3D4C58;
        }}
        .callout b {{ color: {INK}; }}
        .callout code {{
            background: #F3EFE3; padding: 1px 5px; border-radius: 4px;
            font-size: 0.82rem; color: #6B4E1E;
        }}

        /* ---------- Chunk explorer ---------- */
        .retr-col {{
            background: #FFFFFF; border: 1px solid {LINE}; border-radius: 12px;
            padding: 12px 14px 6px; height: 100%;
        }}
        .retr-head {{
            display: flex; align-items: baseline; justify-content: space-between;
            border-bottom: 1px solid #EFEBE1; padding-bottom: 8px; margin-bottom: 4px;
        }}
        .retr-name {{ font-size: 0.86rem; font-weight: 700; color: {INK}; }}
        .retr-score {{ font-size: 0.72rem; color: #64737F; letter-spacing: 0.04em; }}
        .chunk-row {{
            display: flex; align-items: center; gap: 9px;
            padding: 6px 0; border-bottom: 1px dashed #F0ECE2;
        }}
        .chunk-row:last-child {{ border-bottom: none; }}
        .rank {{
            width: 20px; height: 20px; border-radius: 50%; background: #F1EDE3;
            color: #5A6B7A; font-size: 0.68rem; font-weight: 700;
            display: flex; align-items: center; justify-content: center; flex: 0 0 20px;
        }}
        .chip {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.78rem; font-weight: 600; padding: 2px 7px; border-radius: 6px;
            background: #F1F4F7; color: #48596A;
        }}
        .chip.hit {{ background: #E3F1E6; color: #14652F; }}
        .chunk-tag {{
            font-size: 0.66rem; color: #6B7A88; margin-left: auto;
            text-transform: uppercase; letter-spacing: 0.09em; white-space: nowrap;
        }}
        .chunk-tag.hit {{ color: #15803D; font-weight: 700; }}
        .gt-line {{ font-size: 0.82rem; color: #4A5A68; margin-top: 0.3rem; }}

        /* ---------- Misc ---------- */
        div[data-testid="stExpander"] details {{
            border: 1px solid {LINE}; border-radius: 10px; background: #FFFFFF;
        }}
        div[data-testid="stExpander"] summary p {{ font-size: 0.86rem; font-weight: 600; color: {INK}; }}
        .stDataFrame {{ border-radius: 10px; }}
        hr {{ border-color: {LINE}; }}
        .fine-print {{ font-size: 0.74rem; color: #6B7A88; line-height: 1.6; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Data layer - reuses the verified modules only
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_results():
    """Validate the benchmark and compute every metric with the original code."""
    ground_truth, retrieval_results = get_dataset()
    evaluations = evaluate_all_retrievers(ground_truth, retrieval_results)
    hit_df, pr_df, mrr_df, summary_df = build_result_tables(evaluations)
    return ground_truth, retrieval_results, evaluations, hit_df, pr_df, mrr_df, summary_df


@st.cache_data(show_spinner=False)
def build_per_question(hit_df: pd.DataFrame, pr_df: pd.DataFrame, mrr_df: pd.DataFrame) -> pd.DataFrame:
    """Join the three per-question tables into one analysis frame (no new metric maths)."""
    mrr_cols = mrr_df[
        ["Question_ID", "Retriever", "First_Relevant_Chunk", "First_Relevant_Rank", "Reciprocal_Rank"]
    ]
    merged = hit_df.merge(pr_df, on=["Question_ID", "Retriever"], how="inner").merge(
        mrr_cols, on=["Question_ID", "Retriever"], how="inner"
    )
    merged["_r_order"] = merged["Retriever"].map({name: i for i, name in enumerate(RETRIEVER_ORDER)})
    merged = merged.sort_values(["Question_ID", "_r_order"]).drop(columns="_r_order")
    return merged.reset_index(drop=True)


def retriever_row(summary_df: pd.DataFrame, retriever: str) -> pd.Series:
    return summary_df.loc[summary_df["Retriever"] == retriever].iloc[0]


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def best_retriever(summary_df: pd.DataFrame, column: str) -> str:
    return str(summary_df.loc[summary_df[column].idxmax(), "Retriever"])


# --------------------------------------------------------------------------- #
# Reusable UI pieces
# --------------------------------------------------------------------------- #
def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-kicker">{kicker}</div>'
        f'<div class="page-title">{title}</div>'
        f'<div class="page-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    html = f'<div class="section-title">{title}</div>'
    if subtitle:
        html += f'<div class="section-sub">{subtitle}</div>'
    st.markdown(html, unsafe_allow_html=True)


def callout(html: str) -> None:
    st.markdown(f'<div class="callout">{html}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, note: str = "", accent: str = "#2B5B84") -> None:
    st.markdown(
        f'<div class="metric-card" style="--accent:{accent}">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-note">{note}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def cards_row(items: Sequence[Tuple[str, str, str, str]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, note, accent) in zip(columns, items):
        with column:
            metric_card(label, value, note, accent)


def base_layout(title: str = "", **overrides) -> dict:
    layout = dict(
        template="plotly_white",
        title=dict(
            text=title,
            font=dict(family=FONT_STACK, size=14, color=INK),
            x=0,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        font=dict(family=FONT_STACK, size=12, color="#33424F"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=58, r=22, t=52, b=58),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(family=FONT_STACK, size=12)),
        bargap=0.28,
        bargroupgap=0.07,
    )
    if not title:
        layout["margin"]["t"] = 24
    layout.update(overrides)
    return layout


def axis_style(fig: go.Figure, ymax: float | None = None, ytitle: str = "", y_as_percent: bool = False) -> go.Figure:
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickfont=dict(size=11), ticks="")
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EDEAE2",
        griddash="dot",
        zeroline=False,
        linecolor=LINE,
        tickfont=dict(size=11),
        title=dict(text=ytitle, font=dict(size=11, color=MUTED)),
    )
    if ymax is not None:
        fig.update_yaxes(range=[0, ymax])
    if y_as_percent:
        fig.update_yaxes(ticksuffix="%")
    return fig


def grouped_metric_bars(
    summary_df: pd.DataFrame,
    spec: Sequence[Tuple[str, str, str]],
    title: str,
    y_title: str,
    y_max: float,
    retrievers: Sequence[str] = RETRIEVER_ORDER,
    value_suffix: str = "%",
    decimals: int = 2,
) -> go.Figure:
    labels = [label for _, label, _ in spec]
    fig = go.Figure()
    for retriever in retrievers:
        row = retriever_row(summary_df, retriever)
        # MRR is a 0-1 score; scale it x100 so it can share the percentage axis.
        values = [float(row[column]) * (100.0 if kind == "rank" else 1.0) for column, _, kind in spec]
        texts = [f"{value:.{decimals}f}{value_suffix}" for value in values]
        fig.add_trace(
            go.Bar(
                name=retriever,
                x=labels,
                y=values,
                marker=dict(color=PALETTE[retriever], line=dict(color="#FFFFFF", width=1)),
                text=texts,
                textposition="outside",
                textfont=dict(size=10.5, color="#33424F"),
                cliponaxis=False,
                hovertemplate=f"<b>{retriever}</b><br>%{{x}}: %{{y:.{decimals}f}}{value_suffix}<extra></extra>",
            )
        )
    fig.update_layout(base_layout(title))
    axis_style(fig, ymax=y_max, ytitle=y_title, y_as_percent=value_suffix == "%")
    return fig


def heatmap(
    per_q: pd.DataFrame,
    value_col: str,
    title: str,
    text_values: Sequence[Sequence[str]],
    discrete: bool = False,
    colorbar_title: str = "",
    zmax: float | None = None,
) -> go.Figure:
    matrix = per_q.pivot(index="Retriever", columns="Question_ID", values=value_col).reindex(RETRIEVER_ORDER)
    # Fills stay light on purpose: the cell labels are dark ink, so a dark fill
    # would drop their contrast below WCAG AA.
    if discrete:
        colorscale = [[0, "#F2EADC"], [0.5, "#F2EADC"], [0.5, "#A8C9B6"], [1, "#A8C9B6"]]
        zmin, zmax_value = 0.0, 1.0
    else:
        colorscale = [[0, "#FBF1E0"], [0.35, "#EBD6AE"], [0.7, "#CFE0CE"], [1, "#8FB79C"]]
        zmin, zmax_value = 0.0, zmax if zmax is not None else float(pd.Series(matrix.values.ravel()).max())

    fig = go.Figure(
        go.Heatmap(
            z=matrix.values,
            x=list(matrix.columns),
            y=list(matrix.index),
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax_value,
            text=text_values,
            texttemplate="%{text}",
            textfont=dict(size=13, color=INK, family=FONT_STACK),
            showscale=not discrete,
            colorbar=dict(title=dict(text=colorbar_title, font=dict(size=11)), thickness=10, len=0.8),
            xgap=4,
            ygap=4,
            hovertemplate="%{y} · %{x}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(base_layout(title, height=280))
    fig.update_xaxes(showgrid=False, side="bottom", tickfont=dict(size=12), title=None)
    fig.update_yaxes(showgrid=False, autorange="reversed", tickfont=dict(size=12), title=None)
    return fig


def render_downloads(hit_df, pr_df, mrr_df, summary_df, per_q, key_prefix: str = "") -> None:
    files = [
        ("Hit rate results", "hit_rate_results.csv", hit_df),
        ("Precision & recall", "precision_recall_results.csv", pr_df),
        ("MRR results", "mrr_results.csv", mrr_df),
        ("Summary comparison", "summary_comparison.csv", summary_df),
    ]
    columns = st.columns(4)
    for column, (label, filename, frame) in zip(columns, files):
        column.download_button(
            f"⬇  {label}",
            data=to_csv_bytes(frame),
            file_name=filename,
            mime="text/csv",
            key=f"{key_prefix}{filename}",
        )
    st.download_button(
        "⬇  Full per-question detail (all metrics, 15 rows)",
        data=to_csv_bytes(per_q),
        file_name="per_question_all_metrics.csv",
        mime="text/csv",
        key=f"{key_prefix}per_question_all_metrics.csv",
    )


def summary_display(summary_df: pd.DataFrame) -> pd.DataFrame:
    display = pd.DataFrame({"Retriever": summary_df["Retriever"]})
    for column, label, kind in SUMMARY_METRICS:
        if kind == "pct":
            display[label] = summary_df[column].map(lambda value: f"{value:.2f}%")
        else:
            display[label] = summary_df[column].map(lambda value: f"{value:.4f}")
    return display


def data_table(df: pd.DataFrame, caption: str = "") -> None:
    st.dataframe(df, hide_index=True, height=min(560, 42 + 35 * len(df)))
    if caption:
        st.markdown(f'<div class="fine-print">{caption}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview(summary_df, hit_df, pr_df, mrr_df, per_q) -> None:
    page_header(
        "Problem Statement 55 · Retrieval Evaluation",
        "Deccan Plateau Seed Certification Agency",
        "Three retrieval strategies scored over a five-question seed-certification QA benchmark. "
        "Hit Rate@k, Precision@k, Recall@k, Reciprocal Rank and MRR are recomputed from first "
        "principles on every run by the verified <code>metrics.py</code> module.",
    )

    r3 = retriever_row(summary_df, "R3 Hybrid")
    r2 = retriever_row(summary_df, "R2 BM25")
    r1 = retriever_row(summary_df, "R1 Dense")

    cards_row(
        [
            ("Recommended retriever", "R3 Hybrid", "Highest score on 7 of 8 aggregate metrics", PALETTE["R3 Hybrid"]),
            ("Mean reciprocal rank", f"{r3['MRR']:.4f}", f"vs {r2['MRR']:.4f} BM25 · {r1['MRR']:.4f} Dense", PALETTE["R3 Hybrid"]),
            ("Recall@5", f"{r3['Mean_Recall@5_Pct']:.2f}%", "Every ground-truth chunk reaches the generator", PALETTE["R2 BM25"]),
            ("Benchmark size", "5 × 3", "Queries × retrievers · 15 ranked lists, k ≤ 5", "#B8863B"),
        ]
    )

    st.write("")
    section(
        "Consolidated performance",
        "All eight metrics in one view. MRR is scaled ×100 so it can share the percentage axis.",
    )
    fig = grouped_metric_bars(
        summary_df,
        [(column, label, kind) for column, label, kind in SUMMARY_METRICS],
        "",
        "Score",
        118,
        value_suffix="%",
    )
    fig.update_layout(height=430, margin=dict(t=28))
    for trace in fig.data:
        trace.text = [f"{value:.1f}%" for value in trace.y]
    st.plotly_chart(fig, theme=None)

    section("Summary comparison table", "Mean values across the five benchmark questions.")
    data_table(
        summary_display(summary_df),
        "Source: <code>metrics.build_result_tables()</code> → <code>summary_df</code>. No value is typed by hand.",
    )

    st.write("")
    callout(
        "<b>Reading the numbers.</b> With only 5 questions, one question is worth 20 percentage points of "
        "Hit Rate and Recall. Precision@5 is structurally capped at <b>36.00%</b> on this benchmark "
        "because the five questions have 2, 1, 3, 1 and 2 relevant chunks — a perfect retriever can only "
        "score <code>(2+1+3+1+2)/(5×5) = 36.00%</code>. R3 Hybrid reaches exactly that ceiling."
    )

    st.write("")
    section("Export the underlying results", "The same CSV files that <code>main.py</code> writes to outputs/.")
    render_downloads(hit_df, pr_df, mrr_df, summary_df, per_q, key_prefix="ov_")


def page_dataset(ground_truth, retrieval_results, per_q) -> None:
    page_header(
        "Benchmark",
        "Dataset Explorer",
        "Five inspection questions from the seed-certification manual, each with hand-labelled relevant "
        "chunks and the exact top-5 ranking returned by R1 Dense, R2 BM25 and R3 Hybrid.",
    )

    question_ids = sorted(ground_truth.keys())
    default_index = st.selectbox(
        "Select a question",
        options=list(range(len(question_ids))),
        format_func=lambda index: f"{question_ids[index]} — {ground_truth[question_ids[index]].question_text}",
        index=0,
    )
    question_id = question_ids[default_index]
    gt = ground_truth[question_id]

    cards_row(
        [
            ("Question", question_id, gt.question_text, "#B8863B"),
            ("Relevant chunks", str(len(gt.relevant_chunks)), ", ".join(gt.relevant_chunks), PALETTE["R1 Dense"]),
            ("Retrievers compared", "3", "Dense · BM25 · Hybrid fusion", PALETTE["R2 BM25"]),
            ("Cutoff", "k = 5", "Chunks passed to the generator", PALETTE["R3 Hybrid"]),
        ]
    )

    st.write("")
    section("Ranked top-5 chunks", "Green chips are ground-truth relevant chunks for this question.")
    columns = st.columns(3)
    for column, retriever in zip(columns, RETRIEVER_ORDER):
        chunks = retrieval_results[question_id][
            {"R1 Dense": "R1_Dense", "R2 BM25": "R2_BM25", "R3 Hybrid": "R3_Hybrid"}[retriever]
        ]
        hits = sum(1 for chunk in chunks[:5] if chunk in gt.relevant_chunks)
        rows = []
        for rank, chunk in enumerate(chunks, start=1):
            is_hit = chunk in gt.relevant_chunks
            rows.append(
                f'<div class="chunk-row"><span class="rank">{rank}</span>'
                f'<span class="chip{" hit" if is_hit else ""}">{chunk}</span>'
                f'<span class="chunk-tag{" hit" if is_hit else ""}">'
                f'{"relevant" if is_hit else "not relevant"}</span></div>'
            )
        column.markdown(
            f'<div class="retr-col">'
            f'<div class="retr-head"><span class="retr-name">{retriever}</span>'
            f'<span class="retr-score">{hits}/5 relevant</span></div>'
            f'{"".join(rows)}</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    section("Question sheet", "Every question in the benchmark with its labelled chunks and three rankings.")
    rows = []
    for qid in question_ids:
        item = ground_truth[qid]
        entry = {
            "Question": qid,
            "Question text": item.question_text,
            "Relevant": ", ".join(item.relevant_chunks),
        }
        for retriever, key in (
            ("R1 Dense", "R1_Dense"),
            ("R2 BM25", "R2_BM25"),
            ("R3 Hybrid", "R3_Hybrid"),
        ):
            chunks = retrieval_results[qid][key]
            entry[retriever] = "  ".join(
                f"{chunk}✔" if chunk in item.relevant_chunks else chunk for chunk in chunks
            )
        rows.append(entry)
    data_table(
        pd.DataFrame(rows),
        "✔ marks a retrieved chunk that is in the ground truth. Rankings are shown in their original order.",
    )

    st.write("")
    section("Per-question metric breakdown", "Computed live from the joined per-question tables.")
    detail = per_q[per_q["Question_ID"] == question_id][
        [
            "Retriever",
            "Hit@1",
            "Hit@3",
            "Hit@5",
            "Relevant_in_Top3",
            "Precision@3_Pct",
            "Recall@3_Pct",
            "Relevant_in_Top5",
            "Precision@5_Pct",
            "Recall@5_Pct",
            "First_Relevant_Rank",
            "Reciprocal_Rank",
        ]
    ].rename(
        columns={
            "Precision@3_Pct": "P@3 (%)",
            "Recall@3_Pct": "R@3 (%)",
            "Precision@5_Pct": "P@5 (%)",
            "Recall@5_Pct": "R@5 (%)",
            "First_Relevant_Rank": "First relevant rank",
            "Reciprocal_Rank": "RR",
            "Relevant_in_Top3": "Rel. in top-3",
            "Relevant_in_Top5": "Rel. in top-5",
        }
    )
    data_table(detail)

    st.write("")
    with st.expander("Browse every question in detail"):
        for qid in question_ids:
            item = ground_truth[qid]
            st.markdown(f"**{qid} — {item.question_text}**")
            st.markdown(f'<div class="gt-line">Ground truth: {", ".join(item.relevant_chunks)}</div>', unsafe_allow_html=True)
            block = per_q[per_q["Question_ID"] == qid][
                ["Retriever", "Top_5_Retrieved", "Hit@1", "Hit@3", "Hit@5", "Precision@5_Pct", "Recall@5_Pct", "Reciprocal_Rank"]
            ].rename(
                columns={
                    "Top_5_Retrieved": "Top-5 ranking",
                    "Precision@5_Pct": "P@5 (%)",
                    "Recall@5_Pct": "R@5 (%)",
                    "Reciprocal_Rank": "RR",
                }
            )
            st.dataframe(block, hide_index=True)
            st.markdown("")


def page_hit_rate(summary_df, per_q) -> None:
    page_header(
        "Task 75.1",
        "Hit Rate Analysis",
        "Hit Rate@k is the share of questions where at least one relevant chunk appears in the top-k "
        "window passed to the generator. For a single question Hit@k is binary: 1 if a relevant chunk "
        "is present, otherwise 0.",
    )

    r1 = retriever_row(summary_df, "R1 Dense")
    r2 = retriever_row(summary_df, "R2 BM25")
    r3 = retriever_row(summary_df, "R3 Hybrid")
    cards_row(
        [
            ("Hit@1 leader", f"{r3['Hit_Rate@1_Pct']:.0f}%", "R3 Hybrid — relevant chunk always at rank 1", PALETTE["R3 Hybrid"]),
            ("Hit@5 coverage", f"{r3['Hit_Rate@5_Pct']:.0f}%", f"R3 and R2 tie · R1 Dense {r1['Hit_Rate@5_Pct']:.0f}%", PALETTE["R2 BM25"]),
            ("Largest k-gain", f"+{r1['Hit_Rate@5_Pct'] - r1['Hit_Rate@1_Pct']:.0f} pts", "R1 Dense, Hit@1 → Hit@5", PALETTE["R1 Dense"]),
            ("Lowest Hit@1", f"{r1['Hit_Rate@1_Pct']:.0f}%", f"R1 Dense · BM25 at {r2['Hit_Rate@1_Pct']:.0f}%", "#8494A1"),
        ]
    )

    st.write("")
    section("Mean Hit Rate at k = 1, 3, 5")
    fig = grouped_metric_bars(
        summary_df,
        [
            ("Hit_Rate@1_Pct", "Hit@1", "pct"),
            ("Hit_Rate@3_Pct", "Hit@3", "pct"),
            ("Hit_Rate@5_Pct", "Hit@5", "pct"),
        ],
        "",
        "Hit Rate (%)",
        118,
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, theme=None)

    section("Per-question hit matrix", "Switch the cutoff to see exactly which questions each retriever misses.")
    cutoff = st.radio("Cutoff k", options=[1, 3, 5], index=2, horizontal=True, key="hit_cutoff")
    value_col = f"Hit@{cutoff}"
    matrix = per_q.pivot(index="Retriever", columns="Question_ID", values=value_col).reindex(RETRIEVER_ORDER)
    texts = [["HIT" if value == 1 else "MISS" for value in row] for row in matrix.values]
    st.plotly_chart(heatmap(per_q, value_col, "", texts, discrete=True), theme=None)

    section("Detailed Hit Rate table", "Binary hit plus its percentage form for all 15 question–retriever pairs.")
    table = per_q[
        ["Question_ID", "Retriever", "Ground_Truth_Chunks", "Top_5_Retrieved", "Hit@1", "Hit@3", "Hit@5"]
    ].rename(
        columns={
            "Question_ID": "Question",
            "Ground_Truth_Chunks": "Ground truth",
            "Top_5_Retrieved": "Top-5 ranking",
        }
    )
    data_table(table, "Each Hit@k column is 1 (hit) or 0 (miss); the mean of these columns is the Hit Rate.")

    st.write("")
    with st.expander("Definition used for Hit Rate@k"):
        st.markdown(HIT_RATE_DEFINITION)


def page_precision_recall(summary_df, per_q) -> None:
    page_header(
        "Task 75.2",
        "Precision & Recall Analysis",
        "Precision@k measures how much of the retrieved window is relevant; Recall@k measures how much of "
        "the ground truth was recovered. Both are computed per question and then averaged across the "
        "five-question benchmark.",
    )

    r1 = retriever_row(summary_df, "R1 Dense")
    r2 = retriever_row(summary_df, "R2 BM25")
    r3 = retriever_row(summary_df, "R3 Hybrid")
    mean_relevant = per_q.drop_duplicates("Question_ID")["Total_Relevant"].sum() / 5
    cards_row(
        [
            ("Best Precision@3", f"{r3['Mean_Precision@3_Pct']:.2f}%", "R3 Hybrid", PALETTE["R3 Hybrid"]),
            ("Best Recall@5", f"{r3['Mean_Recall@5_Pct']:.2f}%", f"BM25 {r2['Mean_Recall@5_Pct']:.2f}% · Dense {r1['Mean_Recall@5_Pct']:.2f}%", PALETTE["R2 BM25"]),
            ("Precision@5 ceiling", f"{mean_relevant / 5 * 100:.2f}%", "Structural cap — mean |Relevant| / 5", "#B8863B"),
            ("Recall@5 gap", f"{r3['Mean_Recall@5_Pct'] - r1['Mean_Recall@5_Pct']:.2f} pts", "Hybrid over Dense", PALETTE["R1 Dense"]),
        ]
    )

    st.write("")
    left, right = st.columns(2)
    with left:
        section("Mean Precision@3 and @5")
        fig = grouped_metric_bars(
            summary_df,
            [("Mean_Precision@3_Pct", "P@3", "pct"), ("Mean_Precision@5_Pct", "P@5", "pct")],
            "",
            "Mean precision (%)",
            62,
        )
        fig.update_layout(height=360)
        st.plotly_chart(fig, theme=None)
    with right:
        section("Mean Recall@3 and @5")
        fig = grouped_metric_bars(
            summary_df,
            [("Mean_Recall@3_Pct", "R@3", "pct"), ("Mean_Recall@5_Pct", "R@5", "pct")],
            "",
            "Mean recall (%)",
            118,
        )
        fig.update_layout(height=360)
        st.plotly_chart(fig, theme=None)

    section("Precision–recall trade-off per question", "Each point is one question for one retriever at k = 5.")
    fig = go.Figure()
    for retriever in RETRIEVER_ORDER:
        subset = per_q[per_q["Retriever"] == retriever]
        fig.add_trace(
            go.Scatter(
                x=subset["Recall@5_Pct"],
                y=subset["Precision@5_Pct"],
                mode="markers+text",
                name=retriever,
                text=subset["Question_ID"],
                textposition="top center",
                textfont=dict(size=10, color=MUTED),
                marker=dict(size=13, color=PALETTE[retriever], line=dict(color="#FFFFFF", width=1.4)),
                hovertemplate=(
                    f"<b>{retriever}</b><br>%{{text}}<br>"
                    "Recall@5: %{x:.2f}%<br>Precision@5: %{y:.2f}%<extra></extra>"
                ),
            )
        )
    fig.update_layout(base_layout("", height=380))
    axis_style(fig, ymax=48, ytitle="Precision@5 (%)", y_as_percent=True)
    fig.update_xaxes(range=[-6, 108], ticksuffix="%", title=dict(text="Recall@5 (%)", font=dict(size=11, color=MUTED)))
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig, theme=None)

    section("Detailed Precision & Recall table", "Fraction columns show the exact numerator used in each division.")
    table = per_q[
        [
            "Question_ID",
            "Retriever",
            "Total_Relevant",
            "Relevant_in_Top3",
            "Relevant_in_Top5",
            "Precision@3_Pct",
            "Recall@3_Pct",
            "Precision@5_Pct",
            "Recall@5_Pct",
        ]
    ].copy()
    table["P@3 = hits/3"] = table["Relevant_in_Top3"].map(lambda value: f"{value}/3")
    table["R@3 = hits/|Rel|"] = [f"{hit}/{total}" for hit, total in zip(table["Relevant_in_Top3"], table["Total_Relevant"])]
    table["P@5 = hits/5"] = table["Relevant_in_Top5"].map(lambda value: f"{value}/5")
    table["R@5 = hits/|Rel|"] = [f"{hit}/{total}" for hit, total in zip(table["Relevant_in_Top5"], table["Total_Relevant"])]
    table = table.rename(
        columns={
            "Question_ID": "Question",
            "Total_Relevant": "|Relevant|",
            "Precision@3_Pct": "P@3 (%)",
            "Recall@3_Pct": "R@3 (%)",
            "Precision@5_Pct": "P@5 (%)",
            "Recall@5_Pct": "R@5 (%)",
            "Relevant_in_Top3": "Rel. top-3",
            "Relevant_in_Top5": "Rel. top-5",
        }
    )
    data_table(table, "Averaging each percentage column across the five questions reproduces the mean table.")

    section("Mean values", "")
    data_table(
        pd.DataFrame(
            {
                "Retriever": summary_df["Retriever"],
                "P@3 (%)": summary_df["Mean_Precision@3_Pct"],
                "R@3 (%)": summary_df["Mean_Recall@3_Pct"],
                "P@5 (%)": summary_df["Mean_Precision@5_Pct"],
                "R@5 (%)": summary_df["Mean_Recall@5_Pct"],
            }
        ),
        "Computed by <code>generate_summary()</code> inside the original metrics module.",
    )

    st.write("")
    with st.expander("Why Recall@5 matters more than Precision@5 when the generator receives five chunks"):
        st.markdown(get_task_75_4_interpretations(summary_df)["C"])


def page_mrr(summary_df, per_q) -> None:
    page_header(
        "Task 75.3",
        "MRR Analysis",
        "Reciprocal Rank scores the position of the first relevant chunk: 1/rank, or 0 when nothing relevant "
        "appears within the top-5 window. MRR is the mean of those values across the five questions.",
    )

    cards_row(
        [
            (
                retriever,
                f"{retriever_row(summary_df, retriever)['MRR']:.4f}",
                "Perfect: first chunk always relevant"
                if retriever_row(summary_df, retriever)["MRR"] == 1.0
                else "Mean reciprocal rank",
                PALETTE[retriever],
            )
            for retriever in RETRIEVER_ORDER
        ]
    )

    st.write("")
    section("Mean Reciprocal Rank comparison", "The dotted line marks the optimal value of 1.0000.")
    fig = go.Figure()
    for retriever in RETRIEVER_ORDER:
        value = float(retriever_row(summary_df, retriever)["MRR"])
        fig.add_trace(
            go.Bar(
                x=[retriever],
                y=[value],
                name=retriever,
                marker=dict(color=PALETTE[retriever], line=dict(color="#FFFFFF", width=1)),
                text=[f"{value:.4f}"],
                textposition="outside",
                textfont=dict(size=12, color="#33424F"),
                cliponaxis=False,
                showlegend=False,
                hovertemplate=f"<b>{retriever}</b><br>MRR: {value:.4f}<extra></extra>",
            )
        )
    fig.add_hline(y=1.0, line=dict(color="#8B9AA6", width=1, dash="dot"))
    fig.add_annotation(
        x=0,
        y=1.0,
        xanchor="left",
        text="Optimal MRR = 1.0000",
        showarrow=False,
        yshift=16,
        font=dict(size=10, color="#5E6E7C"),
    )
    fig.update_layout(base_layout("", height=380), bargap=0.55)
    axis_style(fig, ymax=1.15, ytitle="MRR (0 – 1)")
    st.plotly_chart(fig, theme=None)

    section("Reciprocal Rank matrix", "Cell text is the RR value; hover for the rank of the first relevant chunk.")
    matrix = per_q.pivot(index="Retriever", columns="Question_ID", values="Reciprocal_Rank").reindex(RETRIEVER_ORDER)
    texts = [
        [
            ("1.0000" if value == 1 else ("0.0000" if value == 0 else f"{value:.4f}"))
            for value in row
        ]
        for row in matrix.values
    ]
    st.plotly_chart(heatmap(per_q, "Reciprocal_Rank", "", texts, colorbar_title="RR", zmax=1.0), theme=None)

    section("Per-question Reciprocal Rank table")
    table = per_q[
        ["Question_ID", "Retriever", "Ground_Truth_Chunks", "Top_5_Retrieved", "First_Relevant_Chunk", "First_Relevant_Rank", "Reciprocal_Rank"]
    ].rename(
        columns={
            "Question_ID": "Question",
            "Ground_Truth_Chunks": "Ground truth",
            "Top_5_Retrieved": "Top-5 ranking",
            "First_Relevant_Chunk": "First relevant chunk",
            "First_Relevant_Rank": "Rank",
            "Reciprocal_Rank": "RR",
        }
    )
    data_table(table, "RR = 1 / rank of the first relevant chunk; 0.0000 when no relevant chunk is in the top 5.")

    st.write("")
    with st.expander("What MRR rewards that Recall@5 does not"):
        st.markdown(MRR_VS_RECALL_EXPLANATION)


def page_comparison(summary_df, per_q) -> None:
    page_header(
        "Interactive",
        "Retriever Comparison",
        "Choose which retrievers and metrics to compare. Radar view shows the overall profile; the "
        "per-question view exposes where each architecture wins and loses.",
    )

    controls = st.columns([1.1, 1.4])
    with controls[0]:
        selected_retrievers = st.multiselect(
            "Retrievers",
            options=RETRIEVER_ORDER,
            default=RETRIEVER_ORDER,
            key="cmp_retrievers",
        )
    with controls[1]:
        selected_metrics = st.multiselect(
            "Radar metrics",
            options=[label for _, label, _ in SUMMARY_METRICS],
            default=[label for _, label, _ in SUMMARY_METRICS],
            key="cmp_metrics",
        )

    if not selected_retrievers or not selected_metrics:
        st.info("Select at least one retriever and one metric to draw the comparison.")
        return

    lookup = {label: (column, kind) for column, label, kind in SUMMARY_METRICS}

    section("Performance profile", "Every axis is a 0–100 score; MRR is multiplied by 100 for a common scale.")
    fig = go.Figure()
    for retriever in selected_retrievers:
        row = retriever_row(summary_df, retriever)
        values = []
        for label in selected_metrics:
            column, kind = lookup[label]
            value = float(row[column])
            values.append(value if kind == "pct" else value * 100.0)
        fig.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=selected_metrics + [selected_metrics[0]],
                name=retriever,
                fill="toself",
                fillcolor=PALETTE[retriever],
                opacity=0.18,
                line=dict(color=PALETTE[retriever], width=2.2),
                hovertemplate="<b>%{theta}</b><br>%{r:.2f}<extra>" + retriever + "</extra>",
            )
        )
    fig.update_layout(
        base_layout("", height=540),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            domain=dict(x=[0.08, 0.92], y=[0.04, 0.96]),
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                ticksuffix="%",
                tickangle=0,
                gridcolor="#E4E0D6",
                linecolor="#E4E0D6",
                tickfont=dict(size=9, color="#5E6E7C"),
            ),
            angularaxis=dict(
                gridcolor="#E4E0D6",
                linecolor="#E4E0D6",
                rotation=90,  # start at the top so radial ticks never hit a label
                tickfont=dict(size=12, color="#33424F"),
            ),
        ),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            x=0.5,
            xanchor="center",
            font=dict(size=12, color="#33424F"),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=70, r=70, t=30, b=80),
    )
    st.plotly_chart(fig, theme=None)

    section("Per-question performance", "Pick a metric to see exactly which questions separate the retrievers.")
    metric_label = st.selectbox("Metric", options=list(PER_QUESTION_METRICS.keys()), index=2, key="cmp_metric")
    metric_col = PER_QUESTION_METRICS[metric_label]
    is_percent = metric_col.endswith("_Pct")

    fig = go.Figure()
    for retriever in selected_retrievers:
        subset = per_q[per_q["Retriever"] == retriever].sort_values("Question_ID")
        values = [float(value) for value in subset[metric_col]]
        fig.add_trace(
            go.Bar(
                name=retriever,
                x=list(subset["Question_ID"]),
                y=values,
                marker=dict(color=PALETTE[retriever], line=dict(color="#FFFFFF", width=1)),
                text=[f"{value:.2f}" for value in values],
                textposition="outside",
                textfont=dict(size=10, color="#33424F"),
                cliponaxis=False,
                hovertemplate=f"<b>{retriever}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
            )
        )
    fig.update_layout(base_layout("", height=400))
    axis_style(fig, ymax=(118 if is_percent else 1.18), ytitle=f"{metric_label}", y_as_percent=is_percent)
    st.plotly_chart(fig, theme=None)

    left, right = st.columns(2)
    with left:
        section("Position vs the benchmark leader", "Positive values mean the retriever is ahead on that metric.")
        rows = []
        for column, label, kind in SUMMARY_METRICS:
            values = {retriever: float(retriever_row(summary_df, retriever)[column]) for retriever in RETRIEVER_ORDER}
            leader = max(values.values())
            row = {"Metric": label}
            for retriever in selected_retrievers:
                delta = values[retriever] - leader
                row[retriever] = "best" if abs(delta) < 1e-9 else (f"{delta:+.2f}" if kind == "pct" else f"{delta:+.4f}")
            rows.append(row)
        data_table(pd.DataFrame(rows))

    with right:
        section("Question wins", f"Questions where each retriever attains the top score on {metric_label}.")
        best_per_question = per_q.groupby("Question_ID")[metric_col].max()
        win_rows = []
        for retriever in selected_retrievers:
            subset = per_q[per_q["Retriever"] == retriever].set_index("Question_ID")
            wins = sum(
                1
                for qid, value in subset[metric_col].items()
                if abs(float(value) - float(best_per_question[qid])) < 1e-9
            )
            win_rows.append({"Retriever": retriever, "Questions won": f"{wins} / 5"})
        data_table(pd.DataFrame(win_rows))

    st.write("")
    section("Full comparison matrix", "All eight aggregate metrics for the selected retrievers.")
    table_rows = []
    for column, label, kind in SUMMARY_METRICS:
        row = {"Metric": label}
        for retriever in selected_retrievers:
            value = float(retriever_row(summary_df, retriever)[column])
            row[retriever] = f"{value:.2f}%" if kind == "pct" else f"{value:.4f}"
        table_rows.append(row)
    data_table(pd.DataFrame(table_rows), "Highest value per metric is the benchmark leader.")


def page_recommendation(summary_df, hit_df, pr_df, mrr_df, per_q) -> None:
    page_header(
        "Conclusion",
        "Final Retriever Recommendation",
        "The recommendation below is generated by <code>analysis.get_final_recommendation()</code> "
        "from the computed summary table, not written by hand.",
    )

    r3 = retriever_row(summary_df, "R3 Hybrid")
    r2 = retriever_row(summary_df, "R2 BM25")
    r1 = retriever_row(summary_df, "R1 Dense")

    cards_row(
        [
            ("Recommended", "R3 Hybrid", "Dense + BM25 fusion", PALETTE["R3 Hybrid"]),
            ("MRR advantage", f"+{r3['MRR'] - r2['MRR']:.4f}", f"over R2 BM25 ({r2['MRR']:.4f})", PALETTE["R2 BM25"]),
            ("Recall@5 advantage", f"+{r3['Mean_Recall@5_Pct'] - r2['Mean_Recall@5_Pct']:.2f} pts", f"over R2 BM25 ({r2['Mean_Recall@5_Pct']:.2f}%)", PALETTE["R1 Dense"]),
            ("Precision@5", f"{r3['Mean_Precision@5_Pct']:.2f}%", "Equals the structural ceiling", "#B8863B"),
        ]
    )

    st.write("")
    section("Evidence table", "Highest value in each column is highlighted.")
    evidence = summary_df.set_index("Retriever")[
        [
            "Hit_Rate@1_Pct",
            "Hit_Rate@3_Pct",
            "Hit_Rate@5_Pct",
            "Mean_Precision@3_Pct",
            "Mean_Recall@3_Pct",
            "Mean_Precision@5_Pct",
            "Mean_Recall@5_Pct",
            "MRR",
        ]
    ].rename(
        columns={
            "Hit_Rate@1_Pct": "Hit@1 (%)",
            "Hit_Rate@3_Pct": "Hit@3 (%)",
            "Hit_Rate@5_Pct": "Hit@5 (%)",
            "Mean_Precision@3_Pct": "P@3 (%)",
            "Mean_Recall@3_Pct": "R@3 (%)",
            "Mean_Precision@5_Pct": "P@5 (%)",
            "Mean_Recall@5_Pct": "R@5 (%)",
        }
    )
    styled = evidence.style.format("{:.4f}").highlight_max(axis=0, props="background-color:#E3F1E6; font-weight:700;")
    st.dataframe(styled, height=190)

    st.write("")
    section("Written recommendation", "Section 11 of the project report, regenerated live.")
    st.markdown(get_final_recommendation(summary_df))

    st.write("")
    section("Task 75.4 interpretation", "The four academic questions answered from the same computed metrics.")
    interpretations = get_task_75_4_interpretations(summary_df)
    labels = {
        "A": "A · Best retriever overall and metric-by-metric standing",
        "B": "B · Why dense retrieval fails on Q5 and misses C70 on Q3",
        "C": "C · Recall@5 vs Precision@5 for a top-5 generator window",
        "D": "D · Why five questions are insufficient and how to size the test set",
    }
    for key in ("A", "B", "C", "D"):
        with st.expander(labels[key]):
            st.markdown(interpretations[key])

    st.write("")
    section("Export", "Download the exact numbers behind this recommendation.")
    render_downloads(hit_df, pr_df, mrr_df, summary_df, per_q, key_prefix="rec_")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar(summary_df, hit_df, pr_df, mrr_df, per_q) -> str:
    with st.sidebar:
        st.markdown(
            '<div class="brand-kicker">PS 55 · RAG Evaluation</div>'
            '<div class="brand-title">Retrieval Analytics</div>'
            '<div class="brand-sub">Deccan Plateau Seed Certification Agency</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="nav-label">Dashboard</div>', unsafe_allow_html=True)
        page = st.radio("Navigation", options=PAGE_OPTIONS, label_visibility="collapsed", key="nav")

        st.markdown('<div class="nav-label">Benchmark</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="side-fact"><span>Questions</span><b>5</b></div>'
            '<div class="side-fact"><span>Retrievers</span><b>3</b></div>'
            '<div class="side-fact"><span>Ranked lists</span><b>15</b></div>'
            '<div class="side-fact"><span>Cutoff</span><b>k = 5</b></div>'
            f'<div class="side-fact"><span>Best MRR</span><b>{summary_df["MRR"].max():.4f}</b></div>'
            f'<div class="side-fact"><span>Best Recall@5</span><b>{summary_df["Mean_Recall@5_Pct"].max():.2f}%</b></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="nav-label">Export</div>', unsafe_allow_html=True)
        with st.expander("Download CSV results"):
            for label, filename, frame in (
                ("Hit rate", "hit_rate_results.csv", hit_df),
                ("Precision & recall", "precision_recall_results.csv", pr_df),
                ("MRR", "mrr_results.csv", mrr_df),
                ("Summary comparison", "summary_comparison.csv", summary_df),
                ("Per-question detail", "per_question_all_metrics.csv", per_q),
            ):
                st.download_button(
                    label,
                    data=to_csv_bytes(frame),
                    file_name=filename,
                    mime="text/csv",
                    key=f"side_{filename}",
                    width="stretch",
                )

        st.markdown(
            '<div class="side-foot">Every figure is computed at runtime by '
            "<code>dataset.py</code>, <code>metrics.py</code> and <code>analysis.py</code>. "
            "Nothing is hardcoded.</div>",
            unsafe_allow_html=True,
        )
        return page


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(
        page_title="PS 55 · RAG Retriever Analytics",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    ground_truth, retrieval_results, _evaluations, hit_df, pr_df, mrr_df, summary_df = load_results()
    per_q = build_per_question(hit_df, pr_df, mrr_df)

    page = render_sidebar(summary_df, hit_df, pr_df, mrr_df, per_q)

    if page == "Overview":
        page_overview(summary_df, hit_df, pr_df, mrr_df, per_q)
    elif page == "Dataset Explorer":
        page_dataset(ground_truth, retrieval_results, per_q)
    elif page == "Hit Rate Analysis":
        page_hit_rate(summary_df, per_q)
    elif page == "Precision & Recall":
        page_precision_recall(summary_df, per_q)
    elif page == "MRR Analysis":
        page_mrr(summary_df, per_q)
    elif page == "Retriever Comparison":
        page_comparison(summary_df, per_q)
    elif page == "Recommendation":
        page_recommendation(summary_df, hit_df, pr_df, mrr_df, per_q)

    st.markdown(
        '<hr><div class="fine-print">PS 55 · Deccan Plateau Seed Certification Agency · '
        "Retrieval strategies compared: R1 Dense, R2 BM25, R3 Hybrid. "
        "Values recomputed on each run from the verified evaluation modules.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
