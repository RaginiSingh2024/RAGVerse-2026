"""
main.py
-------
Main execution entry point for Problem Statement 55:
Deccan Plateau Seed Certification Agency – Comparing Three Retrievers by Hand.

Run with:
    python main.py   (or python3 main.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from analysis import (
    HIT_RATE_DEFINITION,
    MRR_VS_RECALL_EXPLANATION,
    get_final_recommendation,
    get_task_75_4_interpretations,
)
from dataset import DatasetValidationError, RETRIEVER_LABELS, get_dataset
from metrics import build_result_tables, evaluate_all_retrievers
from visualizations import generate_visualizations


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _print_banner(title: str) -> None:
    """Print a clearly formatted section header to stdout."""
    line = "=" * 88
    print(f"\n{line}\n{title}\n{line}")


def _print_dataframe(df: pd.DataFrame, index: bool = False) -> None:
    """Print a full pandas DataFrame cleanly without truncation."""
    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        160,
        "display.max_colwidth",
        48,
    ):
        print(df.to_string(index=index))


def main() -> int:
    """Execute validation, metric calculations, CSV exports, charts, and analysis."""
    try:
        _print_banner("PS 55: DECCAN PLATEAU SEED CERTIFICATION AGENCY – RAG RETRIEVER EVALUATION")

        # 1. Load and validate dataset
        ground_truth, retrieval_results = get_dataset()
        print("[OK] Dataset loaded and validated successfully (5 questions, 3 retrievers, top-5 chunks each).")

        # Display ground truth and retrieved chunks summary
        _print_banner("DATASET OVERVIEW (EXACT GROUND TRUTH & TOP-5 RETRIEVED CHUNKS)")
        for qid in sorted(ground_truth.keys()):
            gt = ground_truth[qid]
            print(f"{qid}: {gt.question_text}")
            print(f"    Ground Truth Relevant Chunks ({len(gt.relevant_chunks)}): {', '.join(gt.relevant_chunks)}")
            for r_key, chunks in retrieval_results[qid].items():
                print(f"    {RETRIEVER_LABELS[r_key]:10s}: {', '.join(chunks)}")

        # 2. Compute all metrics manually
        evaluations = evaluate_all_retrievers(ground_truth, retrieval_results)
        hit_rate_df, pr_df, mrr_df, summary_df = build_result_tables(evaluations)

        # 3. Task 75.1 – Hit Rate
        _print_banner("TASK 75.1 – HIT RATE@k (k = 1, 3, 5)")
        print(f"Definition:\n{HIT_RATE_DEFINITION}\n")
        print("--- Per-Question Hit@k Table ---")
        _print_dataframe(
            hit_rate_df[
                [
                    "Question_ID",
                    "Retriever",
                    "Ground_Truth_Chunks",
                    "Hit@1",
                    "Hit@1_Pct",
                    "Hit@3",
                    "Hit@3_Pct",
                    "Hit@5",
                    "Hit@5_Pct",
                ]
            ]
        )
        print("\n--- Mean Hit Rate@k Comparison (%) ---")
        _print_dataframe(
            summary_df[["Retriever", "Hit_Rate@1_Pct", "Hit_Rate@3_Pct", "Hit_Rate@5_Pct"]]
        )

        # 4. Task 75.2 – Precision and Recall
        _print_banner("TASK 75.2 – PRECISION@k AND RECALL@k (k = 3, 5)")
        print("--- Detailed Per-Question Precision & Recall Table ---")
        _print_dataframe(pr_df)
        print("\n--- Consolidated Mean Precision & Recall Comparison ---")
        _print_dataframe(
            summary_df[
                [
                    "Retriever",
                    "Mean_Precision@3",
                    "Mean_Precision@3_Pct",
                    "Mean_Recall@3",
                    "Mean_Recall@3_Pct",
                    "Mean_Precision@5",
                    "Mean_Precision@5_Pct",
                    "Mean_Recall@5",
                    "Mean_Recall@5_Pct",
                ]
            ]
        )

        # 5. Task 75.3 – Reciprocal Rank & MRR
        _print_banner("TASK 75.3 – RECIPROCAL RANK (RR) AND MEAN RECIPROCAL RANK (MRR)")
        print("--- Per-Question Reciprocal Rank Table ---")
        _print_dataframe(
            mrr_df[
                [
                    "Question_ID",
                    "Retriever",
                    "First_Relevant_Chunk",
                    "First_Relevant_Rank",
                    "Reciprocal_Rank",
                ]
            ]
        )
        print("\n--- MRR Comparison Table ---")
        _print_dataframe(summary_df[["Retriever", "MRR"]])
        print(f"\nWhat MRR Rewards That Recall@5 Does Not:\n{MRR_VS_RECALL_EXPLANATION}")

        # 6. Consolidated Overall Summary Table
        _print_banner("CONSOLIDATED RETRIEVER COMPARISON SUMMARY")
        _print_dataframe(
            summary_df[
                [
                    "Retriever",
                    "Hit_Rate@1_Pct",
                    "Hit_Rate@3_Pct",
                    "Hit_Rate@5_Pct",
                    "Mean_Precision@3_Pct",
                    "Mean_Recall@3_Pct",
                    "Mean_Precision@5_Pct",
                    "Mean_Recall@5_Pct",
                    "MRR",
                ]
            ]
        )

        # 7. Task 75.4 – Interpretation & Section 11 Recommendation
        _print_banner("TASK 75.4 – ACADEMIC INTERPRETATION (A–D)")
        interpretations = get_task_75_4_interpretations(summary_df)
        for key in ("A", "B", "C", "D"):
            print(f"\n{interpretations[key]}")

        _print_banner("FINAL RETRIEVER RECOMMENDATION")
        print(get_final_recommendation(summary_df))

        # 8. Export CSV outputs
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        hit_csv = OUTPUTS_DIR / "hit_rate_results.csv"
        pr_csv = OUTPUTS_DIR / "precision_recall_results.csv"
        mrr_csv = OUTPUTS_DIR / "mrr_results.csv"
        summary_csv = OUTPUTS_DIR / "summary_comparison.csv"

        hit_rate_df.to_csv(hit_csv, index=False)
        pr_df.to_csv(pr_csv, index=False)
        mrr_df.to_csv(mrr_csv, index=False)
        summary_df.to_csv(summary_csv, index=False)

        # 9. Generate visualizations
        charts = generate_visualizations(summary_df, OUTPUTS_DIR)

        _print_banner("EXPORTED FILES & GENERATED CHARTS")
        print(f"[CSV] {hit_csv}")
        print(f"[CSV] {pr_csv}")
        print(f"[CSV] {mrr_csv}")
        print(f"[CSV] {summary_csv}")
        for name, path in charts.items():
            print(f"[PNG] ({name}) {path}")

        print("\n[SUCCESS] All tasks completed without errors.")
        return 0

    except DatasetValidationError as exc:
        print(f"[DATASET ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[UNEXPECTED ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

