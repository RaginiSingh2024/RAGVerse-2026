"""
visualizations.py
-----------------
Generates publication-grade academic charts comparing R1 Dense, R2 BM25,
and R3 Hybrid retrievers for Problem Statement 55.

Required charts saved inside `outputs/charts/`:
1. 01_hit_rate_comparison.png
2. 02_precision_comparison.png
3. 03_recall_comparison.png
4. 04_mrr_comparison.png
5. 05_overall_metric_comparison.png
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable headless rendering
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd


PALETTE = {
    "R1 Dense": "#2B5B84",   # Deep Slate Blue
    "R2 BM25": "#D97706",    # Amber Ochre
    "R3 Hybrid": "#15803D",  # Forest Emerald
}


def _configure_academic_style() -> None:
    """Apply clean, consistent academic Matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "#FAFAFA",
        }
    )


def _annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.1f}%", fontsize: int = 9) -> None:
    """Place centered numerical labels neatly above bars."""
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color="#1F2937",
        )


def _plot_grouped_percentage_bars(
    summary_df: pd.DataFrame,
    metric_cols: List[str],
    metric_labels: List[str],
    title: str,
    ylabel: str,
    output_path: Path,
    y_max: float = 114.0,
) -> None:
    """Create a grouped bar chart for percentage-scaled retrieval metrics."""
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=300)

    x = np.arange(len(metric_labels))
    width = 0.24
    retrievers = summary_df["Retriever"].tolist()

    for idx, retriever in enumerate(retrievers):
        row = summary_df.loc[summary_df["Retriever"] == retriever].iloc[0]
        values = [float(row[col]) for col in metric_cols]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            label=retriever,
            color=PALETTE[retriever],
            edgecolor="#111827",
            linewidth=0.6,
            zorder=3,
        )
        _annotate_bars(ax, bars, fmt="{:.2f}%", fontsize=8.5)

    ax.set_title(title, pad=14)
    ax.set_xlabel("Evaluation Cutoff Metric")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, y_max)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
    ax.legend(title="Retriever", frameon=True, facecolor="white", edgecolor="#D1D5DB", loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_visualizations(
    summary_df: pd.DataFrame,
    output_dir: Path,
) -> Dict[str, Path]:
    """
    Generate all five required comparison charts and return their file paths.
    """
    _configure_academic_style()
    charts_dir = Path(output_dir) / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    generated: Dict[str, Path] = {}

    # 1. Hit Rate Comparison (k = 1, 3, 5)
    hit_path = charts_dir / "01_hit_rate_comparison.png"
    _plot_grouped_percentage_bars(
        summary_df=summary_df,
        metric_cols=["Hit_Rate@1_Pct", "Hit_Rate@3_Pct", "Hit_Rate@5_Pct"],
        metric_labels=["Hit Rate@1", "Hit Rate@3", "Hit Rate@5"],
        title="Task 75.1: Hit Rate Comparison (R1 Dense vs R2 BM25 vs R3 Hybrid)",
        ylabel="Hit Rate (%)",
        output_path=hit_path,
        y_max=116.0,
    )
    generated["hit_rate"] = hit_path

    # 2. Precision Comparison (Precision@3 and Precision@5)
    prec_path = charts_dir / "02_precision_comparison.png"
    _plot_grouped_percentage_bars(
        summary_df=summary_df,
        metric_cols=["Mean_Precision@3_Pct", "Mean_Precision@5_Pct"],
        metric_labels=["Mean Precision@3", "Mean Precision@5"],
        title="Task 75.2: Mean Precision@k Comparison Across Retrievers",
        ylabel="Mean Precision (%)",
        output_path=prec_path,
        y_max=72.0,
    )
    generated["precision"] = prec_path

    # 3. Recall Comparison (Recall@3 and Recall@5)
    rec_path = charts_dir / "03_recall_comparison.png"
    _plot_grouped_percentage_bars(
        summary_df=summary_df,
        metric_cols=["Mean_Recall@3_Pct", "Mean_Recall@5_Pct"],
        metric_labels=["Mean Recall@3", "Mean Recall@5"],
        title="Task 75.2: Mean Recall@k Comparison Across Retrievers",
        ylabel="Mean Recall (%)",
        output_path=rec_path,
        y_max=116.0,
    )
    generated["recall"] = rec_path

    # 4. MRR Comparison
    mrr_path = charts_dir / "04_mrr_comparison.png"
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=300)
    retrievers = summary_df["Retriever"].tolist()
    mrr_values = [float(v) for v in summary_df["MRR"].tolist()]
    colors = [PALETTE[r] for r in retrievers]

    bars = ax.bar(
        retrievers,
        mrr_values,
        width=0.48,
        color=colors,
        edgecolor="#111827",
        linewidth=0.7,
        zorder=3,
    )
    _annotate_bars(ax, bars, fmt="{:.4f}", fontsize=10)
    ax.set_title("Task 75.3: Mean Reciprocal Rank (MRR) Comparison", pad=14)
    ax.set_xlabel("Retriever Architecture")
    ax.set_ylabel("Mean Reciprocal Rank (0.0 – 1.0)")
    ax.set_ylim(0, 1.15)
    ax.axhline(1.0, color="#6B7280", linestyle=":", linewidth=1.0, label="Optimal MRR (1.0000)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#D1D5DB", loc="upper left")
    fig.tight_layout()
    fig.savefig(mrr_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated["mrr"] = mrr_path

    # 5. Overall Consolidated Metric Comparison (All 8 Metrics Normalized to 0-100%)
    overall_path = charts_dir / "05_overall_metric_comparison.png"
    fig, ax = plt.subplots(figsize=(12.2, 6.0), dpi=300)

    metric_specs = [
        ("Hit_Rate@1_Pct", "Hit@1", 1.0),
        ("Hit_Rate@3_Pct", "Hit@3", 1.0),
        ("Hit_Rate@5_Pct", "Hit@5", 1.0),
        ("Mean_Precision@3_Pct", "P@3", 1.0),
        ("Mean_Recall@3_Pct", "R@3", 1.0),
        ("Mean_Precision@5_Pct", "P@5", 1.0),
        ("Mean_Recall@5_Pct", "R@5", 1.0),
        ("MRR", "MRR (×100%)", 100.0),
    ]

    x = np.arange(len(metric_specs))
    width = 0.25

    for idx, retriever in enumerate(retrievers):
        row = summary_df.loc[summary_df["Retriever"] == retriever].iloc[0]
        vals = [float(row[col]) * scale for col, _, scale in metric_specs]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=retriever,
            color=PALETTE[retriever],
            edgecolor="#111827",
            linewidth=0.55,
            zorder=3,
        )
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                rotation=90 if h > 0 else 0,
                color="#1F2937",
            )

    ax.set_title(
        "Consolidated Retrieval Performance Across All Metrics (Normalized to %)",
        pad=38,
    )
    ax.set_xlabel("Evaluation Metrics (MRR Scaled ×100% for Unified Comparison)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label, _ in metric_specs])
    ax.set_ylim(0, 118.0)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
    )

    fig.tight_layout()
    fig.savefig(overall_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated["overall"] = overall_path

    return generated
