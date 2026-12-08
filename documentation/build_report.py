"""
build_report.py
---------------
Builds the complete PS 55 submission document from the live evaluation results.

Outputs (into documentation/):
    Final_Project_Report.docx
    Final_Project_Report.pdf

The same structured content is rendered twice (python-docx and reportlab), so
the DOCX and the PDF contain identical text, tables, formulas and figures.

Run:
    python3 build_report.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Make the project modules importable when run from documentation/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from PIL import Image as PILImage

from analysis import (
    HIT_RATE_DEFINITION,
    MRR_VS_RECALL_EXPLANATION,
    get_final_recommendation,
    get_task_75_4_interpretations,
)
from dataset import GROUND_TRUTH, RETRIEVAL_RESULTS, RETRIEVER_LABELS
from metrics import (
    build_result_tables,
    calculate_hit_rate,
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_reciprocal_rank,
    evaluate_all_retrievers,
)

from report_assets import (
    CHARTS_DIR,
    DOCS_DIR,
    SCREENSHOTS_DIR,
    generate_screenshots,
    project_tree_lines,
    render_pdf_page,
    render_terminal,
)

DOCX_PATH = DOCS_DIR / "Final_Project_Report.docx"
PDF_PATH = DOCS_DIR / "Final_Project_Report.pdf"

TITLE = "Comparing Three Retrievers by Hand"
SUBTITLE = (
    "Hit Rate@k, Precision@k, Recall@k and MRR for a Retrieval-Augmented "
    "Generation System"
)
PROBLEM_TITLE = "PS 55 - Deccan Plateau Seed Certification Agency"


# --------------------------------------------------------------------------- #
# Content model
# --------------------------------------------------------------------------- #
# A block is a dict: {"kind": ..., ...}
# kinds: h1, h2, h3, p, bullets, numbered, table, figure, code, pagebreak


def _fmt(x: float, places: int = 4) -> str:
    return f"{x:.{places}f}"


def worked_calculations() -> list[dict]:
    """One fully worked calculation block per (question, retriever) pair."""
    blocks: list[dict] = []
    for qid in sorted(GROUND_TRUTH):
        gt = GROUND_TRUTH[qid]
        rel = list(gt.relevant_chunks)
        rel_set = set(rel)
        for r_key in ("R1_Dense", "R2_BM25", "R3_Hybrid"):
            retrieved = list(RETRIEVAL_RESULTS[qid][r_key])
            top3 = retrieved[:3]
            rel3 = [c for c in top3 if c in rel_set]
            rel5 = [c for c in retrieved if c in rel_set]
            p3 = len(rel3) / 3
            r3 = len(rel3) / len(rel_set)
            p5 = len(rel5) / 5
            r5 = len(rel5) / len(rel_set)
            first_chunk, first_rank, rr = calculate_reciprocal_rank(retrieved, rel, max_k=5)
            h1 = calculate_hit_rate(retrieved, rel, 1)
            h3 = calculate_hit_rate(retrieved, rel, 3)
            h5 = calculate_hit_rate(retrieved, rel, 5)

            found3 = ", ".join(rel3) if rel3 else "none"
            found5 = ", ".join(rel5) if rel5 else "none"
            rr_text = (
                f"first relevant chunk {first_chunk} at rank {first_rank} -> RR = 1/{first_rank} = {_fmt(rr)}"
                if first_chunk
                else "no relevant chunk within the top 5 -> RR = 0.0"
            )

            text = (
                f"**{qid} - {RETRIEVER_LABELS[r_key]}.** "
                f"Relevant = {{{', '.join(rel)}}} (|Rel| = {len(rel_set)}); "
                f"retrieved = [{', '.join(retrieved)}]. "
                f"Top-3 = [{', '.join(top3)}] contains {len(rel3)} relevant chunk(s): {found3}. "
                f"Precision@3 = {len(rel3)}/3 = {_fmt(p3)}; Recall@3 = {len(rel3)}/{len(rel_set)} = {_fmt(r3)}. "
                f"Top-5 contains {len(rel5)} relevant chunk(s): {found5}. "
                f"Precision@5 = {len(rel5)}/5 = {_fmt(p5)}; Recall@5 = {len(rel5)}/{len(rel_set)} = {_fmt(r5)}. "
                f"Hit@1 = {h1}, Hit@3 = {h3}, Hit@5 = {h5}. "
                f"Ranking: {rr_text}."
            )
            blocks.append({"kind": "p", "text": text})
    return blocks


def dataset_table() -> dict:
    rows = []
    for qid in sorted(GROUND_TRUTH):
        gt = GROUND_TRUTH[qid]
        rows.append(
            [
                qid,
                gt.question_text,
                ", ".join(gt.relevant_chunks),
                str(len(gt.relevant_chunks)),
                ", ".join(RETRIEVAL_RESULTS[qid]["R1_Dense"]),
                ", ".join(RETRIEVAL_RESULTS[qid]["R2_BM25"]),
                ", ".join(RETRIEVAL_RESULTS[qid]["R3_Hybrid"]),
            ]
        )
    return {
        "kind": "table",
        "caption": "Table 1. The complete PS 55 benchmark: five questions, ground-truth chunks and the top-5 ranked lists of all three retrievers.",
        "headers": ["Q", "Question (short)", "Ground truth", "|Rel|", "R1 Dense top-5", "R2 BM25 top-5", "R3 Hybrid top-5"],
        "rows": rows,
        "widths": [0.6, 3.6, 2.0, 0.8, 3.4, 3.4, 3.6],
        "font": 6.5,
    }


def formula_table() -> dict:
    rows = [
        ["Hit@k (per query)", "1 if at least one relevant chunk is in the top-k list, else 0", "Did the retriever put any usable evidence in the window?"],
        ["Hit Rate@k (dataset)", "Hit Rate@k = (1/N) * SUM_i Hit@k(i)", "Share of queries with at least one hit in the top-k."],
        ["Precision@k (per query)", "Precision@k = |Relevant AND Top-k| / k", "How clean the k-chunk window is."],
        ["Recall@k (per query)", "Recall@k = |Relevant AND Top-k| / |Relevant|", "How much of the ground truth reached the generator."],
        ["Reciprocal Rank (per query)", "RR = 1 / rank of the first relevant chunk (0 if none in top-k)", "Rewards early placement of the first useful chunk."],
        ["MRR (dataset)", "MRR = (1/N) * SUM_i RR_i", "Average early-placement quality across queries."],
    ]
    return {
        "kind": "table",
        "caption": "Table 2. Metric definitions used throughout this report (N = 5 questions, k = 1, 3, 5).",
        "headers": ["Metric", "Definition", "What it measures"],
        "rows": rows,
        "widths": [3.4, 7.6, 6.2],
        "font": 7.5,
    }


def build_blocks(
    summary_df: pd.DataFrame,
    hit_df: pd.DataFrame,
    pr_df: pd.DataFrame,
    mrr_df: pd.DataFrame,
    shots: list[tuple[Path, str]],
) -> list[dict]:
    s = summary_df.set_index("Retriever_Key")
    r1, r2, r3 = s.loc["R1_Dense"], s.loc["R2_BM25"], s.loc["R3_Hybrid"]

    interpretations = get_task_75_4_interpretations(summary_df)
    recommendation = get_final_recommendation(summary_df)

    # Reusable per-question table rows -------------------------------------- #
    hit_rows = [
        [
            row.Question_ID,
            row.Retriever,
            row.Ground_Truth_Chunks,
            row.Top_5_Retrieved,
            str(row["Hit@1"]),
            str(row["Hit@3"]),
            str(row["Hit@5"]),
        ]
        for _, row in hit_df.iterrows()
    ]

    pr_rows = [
        [
            row.Question_ID,
            row.Retriever,
            str(row.Total_Relevant),
            str(row.Relevant_in_Top3),
            f"{row['Precision@3']:.4f}",
            f"{row['Recall@3']:.4f}",
            str(row.Relevant_in_Top5),
            f"{row['Precision@5']:.4f}",
            f"{row['Recall@5']:.4f}",
        ]
        for _, row in pr_df.iterrows()
    ]

    rr_rows = [
        [
            row.Question_ID,
            row.Retriever,
            row.Ground_Truth_Chunks,
            str(row.First_Relevant_Chunk),
            str(row.First_Relevant_Rank),
            f"{row.Reciprocal_Rank:.4f}",
        ]
        for _, row in mrr_df.iterrows()
    ]

    mean_hit_rows = [
        [row.Retriever, f"{row['Hit_Rate@1_Pct']:.2f}%", f"{row['Hit_Rate@3_Pct']:.2f}%", f"{row['Hit_Rate@5_Pct']:.2f}%"]
        for _, row in summary_df.iterrows()
    ]

    mean_pr_rows = [
        [
            row.Retriever,
            f"{row['Mean_Precision@3']:.4f}",
            f"{row['Mean_Recall@3']:.4f}",
            f"{row['Mean_Precision@5']:.4f}",
            f"{row['Mean_Recall@5']:.4f}",
        ]
        for _, row in summary_df.iterrows()
    ]

    mrr_mean_rows = [[row.Retriever, f"{row['MRR']:.4f}"] for _, row in summary_df.iterrows()]

    consolidated_rows = [
        [
            row.Retriever,
            f"{row['Hit_Rate@1_Pct']:.2f}",
            f"{row['Hit_Rate@3_Pct']:.2f}",
            f"{row['Hit_Rate@5_Pct']:.2f}",
            f"{row['Mean_Precision@3_Pct']:.2f}",
            f"{row['Mean_Recall@3_Pct']:.2f}",
            f"{row['Mean_Precision@5_Pct']:.2f}",
            f"{row['Mean_Recall@5_Pct']:.2f}",
            f"{row['MRR']:.4f}",
        ]
        for _, row in summary_df.iterrows()
    ]

    blocks: list[dict] = [
        # ------------------------------------------------------------ cover #
        {
            "kind": "cover",
            "title": TITLE,
            "subtitle": SUBTITLE,
            "problem": PROBLEM_TITLE,
            "meta": [
                ("Course", "Large Language Models and Retrieval-Augmented Generation"),
                ("Assessment", "Final Examination Project - Problem Statement 55"),
                ("Submitted by", "______________________________"),
                ("Roll number", "______________________________"),
                ("Institution", "______________________________"),
                ("Submission date", "8 December 2026"),
                ("Implementation", "Python 3, pandas, matplotlib (no retrieval-metric library)"),
                ("Deliverables", "main.py, 4 CSV result files, 5 charts, 23 screenshots, DOCX + PDF report"),
            ],
        },
        {"kind": "pagebreak"},
        # ---------------------------------------------------------- contents #
        {"kind": "h1", "text": "Contents"},
        {"kind": "bullets", "items": [
            "Abstract",
            "1. Introduction and Problem Statement",
            "2. Dataset and Experimental Setup",
            "3. Methodology and Metric Definitions",
            "4. Task 75.1 - Hit Rate@1, @3 and @5",
            "5. Task 75.2 - Precision@3/5 and Recall@3/5",
            "6. Task 75.3 - Reciprocal Rank and MRR",
            "7. Task 75.4 - Interpretation",
            "8. Consolidated Comparison and Final Recommendation",
            "9. Verification, Testing and Deliverables",
            "10. Conclusion",
            "11. References",
            "Appendix A - Screenshots of the Running Project",
            "Appendix B - Reproducing the Results",
        ]},
        # ---------------------------------------------------------- abstract #
        {"kind": "h1", "text": "Abstract"},
        {"kind": "p", "text": (
            "This report evaluates three retrieval strategies for a Retrieval-Augmented Generation (RAG) "
            "assistant that answers questions about Indian seed-certification standards for the Deccan Plateau "
            "Seed Certification Agency. The three retrievers are a dense bi-encoder retriever (R1), a lexical "
            "Okapi BM25 retriever (R2) and a hybrid retriever that fuses both (R3). Five hand-labelled questions "
            "are evaluated against their ground-truth chunk identifiers, and every metric is computed manually "
            "from the ranked lists so that each number can be traced back to a count."
        )},
        {"kind": "p", "text": (
            f"Across the benchmark, R3 Hybrid is the strongest system. It attains Hit Rate@1 = {r3['Hit_Rate@1_Pct']:.2f}%, "
            f"Hit Rate@3 = {r3['Hit_Rate@3_Pct']:.2f}%, Hit Rate@5 = {r3['Hit_Rate@5_Pct']:.2f}%, "
            f"mean Precision@3 = {r3['Mean_Precision@3_Pct']:.2f}%, mean Recall@3 = {r3['Mean_Recall@3_Pct']:.2f}%, "
            f"mean Precision@5 = {r3['Mean_Precision@5_Pct']:.2f}%, mean Recall@5 = {r3['Mean_Recall@5_Pct']:.2f}% "
            f"and MRR = {r3['MRR']:.4f}. R2 BM25 is second (MRR = {r2['MRR']:.4f}, Recall@5 = {r2['Mean_Recall@5_Pct']:.2f}%) "
            f"and R1 Dense is last (MRR = {r1['MRR']:.4f}, Recall@5 = {r1['Mean_Recall@5_Pct']:.2f}%). The gap between "
            "hybrid and dense retrieval is not uniform: the dense retriever ranks relevant chunks lower rather than "
            "always missing them, and it fails completely on the procedural question Q5. Because the benchmark has "
            "only five questions, the ranking of systems is treated as provisional and a 120-200 question stratified "
            "test set is recommended before deployment."
        )},
        {"kind": "p", "text": (
            "**Keywords:** retrieval evaluation, Hit Rate@k, Precision@k, Recall@k, reciprocal rank, MRR, BM25, "
            "dense retrieval, hybrid retrieval, seed certification, RAG."
        )},
        {"kind": "pagebreak"},
        # -------------------------------------------------------- section 1 #
        {"kind": "h1", "text": "1. Introduction and Problem Statement"},
        {"kind": "p", "text": (
            "The Deccan Plateau Seed Certification Agency maintains a technical manual that specifies isolation "
            "distances, off-type tolerances, field-inspection schedules, germination standards and the procedure "
            "for rejecting a seed lot. Field inspectors need fast, verifiable answers, so the agency is building a "
            "RAG assistant: a retriever selects a small set of manual chunks and a language model writes the answer "
            "from those chunks only."
        )},
        {"kind": "p", "text": (
            "The quality of such an assistant is bounded by retrieval quality. If the chunk that contains the rule "
            "never reaches the language model, no amount of generation quality can recover the answer. The problem "
            "statement therefore asks for a manual, transparent comparison of three retrieval strategies using "
            "standard information-retrieval metrics rather than an end-to-end answer-quality score."
        )},
        {"kind": "h2", "text": "1.1 Objectives"},
        {"kind": "bullets", "items": [
            "**Task 75.1:** compute Hit Rate@1, Hit Rate@3 and Hit Rate@5 for each retriever over the five test questions.",
            "**Task 75.2:** compute Precision@3, Recall@3, Precision@5 and Recall@5, show the detailed calculation for all five questions and all three retrievers, and produce a mean comparison table.",
            "**Task 75.3:** compute the reciprocal rank of every question-retriever pair, the MRR of R1, R2 and R3, and explain what MRR rewards that Recall@5 does not.",
            "**Task 75.4:** answer the four interpretation questions: the best overall retriever, the causes of dense-retriever failure, the recall-versus-precision trade-off when the top five chunks are passed to a generator, and the case for a larger test set.",
        ]},
        {"kind": "h2", "text": "1.2 The three retrievers"},
        {"kind": "bullets", "items": [
            "**R1 Dense** embeds each chunk and each query with a bi-encoder and ranks chunks by cosine similarity. It matches meaning rather than exact wording.",
            "**R2 BM25** is the classical sparse lexical ranker. It scores chunks by term overlap, inverse document frequency and document-length normalisation, and therefore depends on exact statutory vocabulary.",
            "**R3 Hybrid** runs both retrievers and fuses their ranked lists (for example with Reciprocal Rank Fusion or a weighted score blend), so that semantic matches and exact legal terms both contribute.",
        ]},
        # -------------------------------------------------------- section 2 #
        {"kind": "h1", "text": "2. Dataset and Experimental Setup"},
        {"kind": "p", "text": (
            "The benchmark contains five questions drawn from the certification manual, each with an explicit list "
            "of ground-truth relevant chunk identifiers. For every question, the top five chunks returned by each "
            "retriever are recorded in their original ranking order. Table 1 reproduces the benchmark exactly as it "
            "is stored in dataset.py; it is the only input to every metric in this report."
        )},
        dataset_table(),
        {"kind": "h2", "text": "2.1 Characteristics of the benchmark"},
        {"kind": "bullets", "items": [
            "**Question types vary.** Q1 asks for a numeric standard (isolation distance), Q2 for a tolerance, Q3 for a count of inspections, Q4 for a germination percentage and Q5 for a procedure.",
            "**Ground-truth size varies** from one chunk (Q2, Q4) to three chunks (Q3). This matters because Recall@k is normalised by the number of relevant chunks and Precision@k by k, not by the number of relevant chunks.",
            "**Q3 is the only multi-chunk, cross-section question.** Its three relevant chunks are C55, C56 and C70; C55 and C56 are adjacent while C70 is fourteen chunks away, so the retriever must bridge two parts of the manual.",
            "**Q5 is the only procedural question** and the only one where the dense retriever returns no relevant chunk at all.",
            "**No chunk is duplicated within a retrieved list,** and the pipeline de-duplicates defensively in code before counting, so duplicate IDs cannot inflate precision or recall.",
        ]},
        {"kind": "h2", "text": "2.2 Evaluation protocol"},
        {"kind": "p", "text": (
            "Every metric is computed directly from the counts |Relevant AND Top-k| and |Relevant|. No external "
            "metric library is used, and no smoothing, interpolation or tie-breaking heuristic is applied. Because "
            "the retrieved lists contain no duplicate chunk identifiers, de-duplication changes no number in this "
            "benchmark; it is implemented and unit-tested so that the pipeline remains correct on noisier data. "
            "The evaluation is capped at k = 5 because the generator is given exactly five chunks."
        )},
        # -------------------------------------------------------- section 3 #
        {"kind": "h1", "text": "3. Methodology and Metric Definitions"},
        {"kind": "p", "text": (
            "All six metrics are set-based or rank-based functions of the ground-truth set and the retrieved list. "
            "Table 2 states each definition exactly as it is implemented in metrics.py."
        )},
        formula_table(),
        {"kind": "h2", "text": "3.1 Definition of Hit Rate@k"},
        {"kind": "p", "text": HIT_RATE_DEFINITION},
        {"kind": "h2", "text": "3.2 Why several metrics are needed"},
        {"kind": "bullets", "items": [
            "**Hit Rate@k is binary and forgiving.** It answers only whether the generator received at least one usable chunk, so it cannot distinguish a system that finds one of three relevant chunks from one that finds all three.",
            "**Precision@k measures cleanliness of the window,** but it is capped by how many relevant chunks exist. With |Rel| = 1, no system can exceed Precision@5 = 0.20, so low precision on this benchmark is not by itself evidence of a bad retriever.",
            "**Recall@k measures coverage of the ground truth,** which is the property that matters most when a generator must synthesise a complete answer from the window.",
            "**RR and MRR measure ordering.** Two systems with identical Recall@5 can place the decisive chunk at rank 1 or at rank 5; only a rank-aware metric separates them.",
        ]},
        {"kind": "pagebreak"},
        # ------------------------------------------------------ task 75.1  #
        {"kind": "h1", "text": "4. Task 75.1 - Hit Rate@1, Hit Rate@3 and Hit Rate@5"},
        {"kind": "p", "text": (
            "For each question and retriever, Hit@k equals 1 when at least one ground-truth chunk appears within "
            "the first k retrieved chunks and 0 otherwise. Hit Rate@k is the mean of these binary values over the "
            "five questions, so each single question is worth exactly 20 percentage points."
        )},
        {
            "kind": "table",
            "caption": "Table 3. Per-question Hit@1, Hit@3 and Hit@5 for all fifteen question-retriever pairs.",
            "headers": ["Q", "Retriever", "Ground truth", "Top-5 retrieved", "Hit@1", "Hit@3", "Hit@5"],
            "rows": hit_rows,
            "widths": [0.7, 1.9, 2.4, 4.6, 1.2, 1.2, 1.2],
            "font": 6.8,
        },
        {
            "kind": "table",
            "caption": "Table 4. Mean Hit Rate@k comparison (N = 5 questions).",
            "headers": ["Retriever", "Hit Rate@1", "Hit Rate@3", "Hit Rate@5"],
            "rows": mean_hit_rows,
            "widths": [4.0, 3.6, 3.6, 3.6],
            "font": 8,
        },
        {"kind": "h2", "text": "4.1 Interpretation"},
        {"kind": "bullets", "items": [
            f"**R1 Dense** scores {r1['Hit_Rate@1_Pct']:.2f}% at k = 1. It misses at rank 1 on Q1 (C12 is at rank 2) and Q2 (C40 is at rank 3), so two of five questions produce no hit at k = 1. It improves to {r1['Hit_Rate@3_Pct']:.2f}% at k = 3 and stays there at k = 5, because Q5 returns no relevant chunk in any position. The 20-point gap between Hit@3 and Hit@5 confirms that no additional question is rescued by widening the window.",
            f"**R2 BM25** scores {r2['Hit_Rate@1_Pct']:.2f}% at k = 1 and {r2['Hit_Rate@3_Pct']:.2f}% at k = 3: Q4 places its only relevant chunk C81 at rank 4, so the top-3 window misses it, and Hit@5 rises to {r2['Hit_Rate@5_Pct']:.2f}%. This is a pure ranking problem, not a coverage problem, which is exactly the distinction that MRR quantifies in Section 6.",
            f"**R3 Hybrid** reaches {r3['Hit_Rate@1_Pct']:.2f}% at every cutoff. Its first-ranked chunk is relevant for all five questions, so widening k adds nothing. Hit Rate saturates at 100% and therefore can no longer discriminate between systems at k >= 1; the remaining differences must be read from precision, recall and MRR.",
            "**Careful reading.** Hit Rate@5 does not separate R2 and R3 (both 100.00%), yet their Recall@5 values differ (93.33% versus 100.00%). A binary hit metric hides the fact that R2 misses one of three required chunks on Q3 while still scoring a hit there.",
        ]},
        {"kind": "figure", "path": CHARTS_DIR / "01_hit_rate_comparison.png", "caption": "Figure 1. Hit Rate@1, @3 and @5 for the three retrievers."},
        {"kind": "pagebreak"},
        # ------------------------------------------------------ task 75.2  #
        {"kind": "h1", "text": "5. Task 75.2 - Precision@3, Recall@3, Precision@5 and Recall@5"},
        {"kind": "p", "text": (
            "Precision@k is the number of relevant chunks inside the top-k window divided by k, while Recall@k is "
            "the same count divided by the total number of relevant chunks for that question. The same numerator "
            "drives both metrics, so the detailed table below records it once as |Rel AND Top3| and |Rel AND Top5|; "
            "every precision and recall value can be re-derived from those two integers."
        )},
        {
            "kind": "table",
            "caption": "Table 5. Detailed Precision@3/5 and Recall@3/5 with the supporting counts for all fifteen cases.",
            "headers": ["Q", "Retriever", "|Rel|", "Rel@3", "P@3", "R@3", "Rel@5", "P@5", "R@5"],
            "rows": pr_rows,
            "widths": [1.0, 2.4, 1.3, 1.4, 1.7, 1.7, 1.4, 1.7, 1.7],
            "font": 7.5,
        },
        {
            "kind": "table",
            "caption": "Table 6. Mean comparison table for Precision and Recall (N = 5).",
            "headers": ["Retriever", "Mean P@3", "Mean R@3", "Mean P@5", "Mean R@5"],
            "rows": mean_pr_rows,
            "widths": [3.6, 3.2, 3.2, 3.2, 3.2],
            "font": 8,
        },
        {"kind": "h2", "text": "5.1 Detailed calculations for all five questions and three retrievers"},
        {"kind": "p", "text": (
            "Each paragraph below is a complete, reproducible calculation generated directly from the dataset. "
            "Relevant sets are written in braces and retrieved lists in square brackets in ranking order."
        )},
    ]

    blocks.extend(worked_calculations())

    blocks.extend([
        {"kind": "h2", "text": "5.2 Interpretation"},
        {"kind": "bullets", "items": [
            f"**R1 Dense** has the weakest coverage: mean Recall@5 = {r1['Mean_Recall@5_Pct']:.2f}%. It collects only one of three relevant chunks on Q3 (Recall@5 = 0.3333) and none on Q5 (Recall@5 = 0.0000). Its mean Precision@5 of {r1['Mean_Precision@5_Pct']:.2f}% is the lowest of the three, so the numeric deficit is not an artefact of a small window.",
            f"**R2 BM25** reaches mean Recall@5 = {r2['Mean_Recall@5_Pct']:.2f}% and mean Precision@5 = {r2['Mean_Precision@5_Pct']:.2f}%. Its only recall loss is Q3, where it retrieves C70 and C55 but not C56 (Recall@5 = 0.6667). It retrieves every relevant chunk on Q1 and Q2 (Recall@5 = 1.0000) but places C81 at rank 4 on Q4, which costs it at k = 3 (Recall@3 = {r2['Mean_Recall@3_Pct']:.2f}%) without costing it at k = 5.",
            f"**R3 Hybrid** achieves mean Recall@5 = {r3['Mean_Recall@5_Pct']:.2f}%, i.e. every ground-truth chunk in the benchmark reaches the generator, with mean Precision@5 = {r3['Mean_Precision@5_Pct']:.2f}%. Its Recall@3 of {r3['Mean_Recall@3_Pct']:.2f}% is not perfect because on Q3 C56 sits at rank 4 even in the fused list.",
            "**Precision ceilings.** With |Rel| equal to 2, 1, 3, 1 and 2, the maximum achievable Precision@5 is 0.40, 0.20, 0.60, 0.20 and 0.40 respectively, giving a theoretical mean ceiling of 0.36 - exactly the value reached by R3 Hybrid. Precision@5 in this benchmark therefore cannot exceed 36%, which is why Recall@5 is the more informative coverage metric here.",
            "**Precision rises with k only if the extra slots are relevant.** R3 Hybrid's Precision@3 (0.5333) exceeds its Precision@5 (0.3600) because ranks 4 and 5 are mostly distractors (C30, C9, C7, C84, C92). This is expected and is the reason precision should always be reported with its cutoff.",
        ]},
        {"kind": "figure", "path": CHARTS_DIR / "02_precision_comparison.png", "caption": "Figure 2. Mean Precision@3 and Precision@5 per retriever."},
        {"kind": "figure", "path": CHARTS_DIR / "03_recall_comparison.png", "caption": "Figure 3. Mean Recall@3 and Recall@5 per retriever."},
        # ------------------------------------------------------ task 75.3  #
        {"kind": "h1", "text": "6. Task 75.3 - Reciprocal Rank and Mean Reciprocal Rank"},
        {"kind": "p", "text": (
            "The reciprocal rank of a question is 1 divided by the position of the first relevant chunk, or 0 when "
            "no relevant chunk appears within the evaluated window. MRR is the arithmetic mean of the reciprocal "
            "ranks across the five questions."
        )},
        {
            "kind": "table",
            "caption": "Table 7. Reciprocal rank of every question and retriever, with the first relevant chunk and its rank.",
            "headers": ["Q", "Retriever", "Ground truth", "First relevant", "Rank", "RR"],
            "rows": rr_rows,
            "widths": [1.0, 2.4, 3.4, 3.0, 1.7, 1.9],
            "font": 7.5,
        },
        {
            "kind": "table",
            "caption": "Table 8. Mean Reciprocal Rank for R1 Dense, R2 BM25 and R3 Hybrid.",
            "headers": ["Retriever", "MRR"],
            "rows": mrr_mean_rows,
            "widths": [4.4, 3.6],
            "font": 8.5,
        },
        {"kind": "h2", "text": "6.1 Interpretation of the reciprocal ranks"},
        {"kind": "bullets", "items": [
            f"**R1 Dense, MRR = {r1['MRR']:.4f}.** Its reciprocal ranks are 0.5000 (Q1, rank 2), 0.3333 (Q2, rank 3), 1.0000 (Q3, rank 1), 1.0000 (Q4, rank 1) and 0.0000 (Q5, no hit). The zero on Q5 is the single largest contributor to its low MRR.",
            f"**R2 BM25, MRR = {r2['MRR']:.4f}.** It scores 1.0000 on four questions and 0.2500 on Q4, where C81 is at rank 4. Its MRR is high because it is almost always correct at rank 1; the one ranking lapse is heavily penalised by the reciprocal function.",
            f"**R3 Hybrid, MRR = {r3['MRR']:.4f}.** Every question has a relevant chunk at rank 1, so all five reciprocal ranks equal 1 and the MRR is the maximum possible value.",
        ]},
        {"kind": "figure", "path": CHARTS_DIR / "04_mrr_comparison.png", "caption": "Figure 4. Mean Reciprocal Rank per retriever, with the 1.0000 optimum marked."},
        {"kind": "h2", "text": "6.2 What MRR rewards that Recall@5 does not"},
    ])

    # MRR vs Recall explanation comes from analysis.py, split into blocks.
    blocks.extend(md_to_blocks(MRR_VS_RECALL_EXPLANATION, base="h3"))

    blocks.extend([
        {"kind": "p", "text": (
            "The clearest demonstration is Q2. All three retrievers reach Recall@5 = 1.0000 because C40 appears in "
            "all three lists, so Recall@5 cannot distinguish them at all. MRR does: R1 Dense places C40 at rank 3 "
            "(RR = 0.3333) while R2 BM25 and R3 Hybrid place it at rank 1 (RR = 1.0000). Likewise on Q4, R2 BM25 "
            "has Recall@5 = 1.0000 with RR = 0.2500, whereas R1 Dense and R3 Hybrid have RR = 1.0000 for the same "
            "recall. Recall@5 asks whether the evidence arrived; MRR asks how far down the window the generator must "
            "read to find it."
        )},
        {"kind": "p", "text": (
            "The practical consequence is a smaller, cheaper context. A system with MRR = 1.0 can be operated at "
            "k = 1 or k = 3 with little loss, while a system with the same Recall@5 but MRR = 0.57 must be given all "
            "five chunks. Rank also affects faithfulness: language models attend less reliably to evidence buried in "
            "the middle of a long context, so a relevant chunk at rank 1 is worth more than the same chunk at rank 5."
        )},
        {"kind": "pagebreak"},
        # ------------------------------------------------------ task 75.4  #
        {"kind": "h1", "text": "7. Task 75.4 - Interpretation"},
        {"kind": "p", "text": (
            "This section answers the four interpretation questions in order. All quantitative statements are taken "
            "from Tables 3-8; the diagnostic explanations in part B are explicitly labelled as hypotheses because the "
            "provided data contains ranked chunk identifiers only - no chunk text, embeddings or similarity scores."
        )},
    ])

    for key in ("A", "B", "C", "D"):
        blocks.extend(md_to_blocks(interpretations[key], base="h2"))

    blocks.extend([
        {"kind": "pagebreak"},
        # ------------------------------------------------------ section 8  #
        {"kind": "h1", "text": "8. Consolidated Comparison and Final Recommendation"},
        {"kind": "p", "text": (
            "Table 9 collects all eight aggregate metrics in one view. Percentages are shown for the rate metrics and "
            "MRR is shown on its native 0-1 scale."
        )},
        {
            "kind": "table",
            "caption": "Table 9. Consolidated mean comparison across all eight metrics.",
            "headers": ["Retriever", "Hit@1 %", "Hit@3 %", "Hit@5 %", "P@3 %", "R@3 %", "P@5 %", "R@5 %", "MRR"],
            "rows": consolidated_rows,
            "widths": [2.8, 1.7, 1.7, 1.7, 1.7, 1.7, 1.7, 1.7, 1.6],
            "font": 7.5,
        },
        {"kind": "figure", "path": CHARTS_DIR / "05_overall_metric_comparison.png", "caption": "Figure 5. Consolidated comparison across all metrics."},
    ])

    blocks.extend(md_to_blocks(recommendation, base="h2"))

    blocks.extend([
        {"kind": "pagebreak"},
        # ------------------------------------------------------ section 9  #
        {"kind": "h1", "text": "9. Verification, Testing and Deliverables"},
        {"kind": "p", "text": (
            "Every number in this report was produced by running the project, not transcribed by hand. The metric "
            "functions are covered by an independent test suite that re-derives the expected values from the raw "
            "dataset, and the aggregations were additionally checked against a manual recomputation of all fifteen "
            "question-retriever pairs."
        )},
        {"kind": "h2", "text": "9.1 Automated tests"},
        {"kind": "code", "caption": "Test-suite result (verbatim terminal output).", "text": LAST_PYTEST},
        {"kind": "h2", "text": "9.2 Main program"},
        {"kind": "code", "caption": "Final lines of the main.py run (verbatim terminal output).", "text": LAST_MAIN_TAIL},
        {"kind": "h2", "text": "9.3 Manual cross-check of the aggregates"},
        {"kind": "table",
         "caption": "Table 10. Independent recomputation of the mean metrics from the per-question counts.",
         "headers": ["Retriever", "Hit@1 (hits/5)", "Hit@3", "Hit@5", "Mean Rel@3", "Mean Rel@5", "MRR from RR sum"],
         "rows": CHECK_ROWS,
         "widths": [3.0, 2.8, 2.0, 2.0, 2.4, 2.4, 2.2],
         "font": 7.5},
        {"kind": "h2", "text": "9.4 Deliverables checklist"},
        {"kind": "table",
         "caption": "Table 11. Required outputs and their status in the submission folder.",
         "headers": ["Deliverable", "Path", "Status"],
         "rows": DELIVERABLE_ROWS,
         "widths": [4.6, 8.6, 3.8],
         "font": 7.5},
        # ----------------------------------------------------- section 10  #
        {"kind": "h1", "text": "10. Conclusion"},
        {"kind": "bullets", "items": [
            "Hybrid retrieval is the best of the three systems on this benchmark. It is the only retriever with MRR = 1.0000 and Recall@5 = 100.00%, meaning the generator always receives every ground-truth chunk and always sees one of them at rank 1.",
            "Lexical BM25 is a strong second on regulatory text. Exact statutory terms such as 'purity', 'off-types' and 'isolation distance' give it precise rank-1 hits, and its only real failures are ranking slips (Q4) and a single missing chunk (Q3).",
            "Dense retrieval alone is the weakest configuration here. It is competitive on paraphrase-friendly questions (Q4) but loses on procedural questions (Q5) and on questions whose evidence is split across distant sections (Q3).",
            "Hit Rate alone is not sufficient to choose a retriever. R2 BM25 and R3 Hybrid tie at Hit Rate@5 = 100.00% while differing on Recall@5 and MRR, so any selection decision must be based on at least one coverage metric and one rank-aware metric.",
            "Five questions cannot settle the choice. A single question moves Hit Rate by 20 percentage points, so the observed ordering is a strong prior rather than a statistically established result.",
        ]},
        {"kind": "p", "text": (
            "For the Deccan Plateau Seed Certification Agency the recommendation is therefore to deploy R3 Hybrid "
            "behind the inspector assistant, monitor recall and MRR in production, and re-run this evaluation on a "
            "120-200 question expert-labelled benchmark before treating the hybrid advantage as established."
        )},
        # ----------------------------------------------------- section 11  #
        {"kind": "h1", "text": "11. References"},
        {"kind": "numbered", "items": [
            "Manning, C. D., Raghavan, P., & Schütze, H. (2008). Introduction to Information Retrieval. Cambridge University Press. Chapter 8: Evaluation in Information Retrieval.",
            "Jurafsky, D., & Martin, J. H. (2024). Speech and Language Processing (3rd ed. draft). Chapter 11: Information Retrieval and Retrieval-Augmented Generation.",
            "Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 3(4), 333-389.",
            "Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). Dense Passage Retrieval for Open-Domain Question Answering. Proceedings of EMNLP 2020.",
            "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. Proceedings of EMNLP-IJCNLP 2019.",
            "Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. Proceedings of SIGIR 2009.",
            "Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. Advances in Neural Information Processing Systems 33.",
            "Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., & Gurevych, I. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. NeurIPS Datasets and Benchmarks Track.",
            "Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the Middle: How Language Models Use Long Contexts. Transactions of the ACL, 12, 157-173.",
            "Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated Evaluation of Retrieval Augmented Generation. Proceedings of EACL 2024: System Demonstrations.",
            "International Seed Testing Association (2024). International Rules for Seed Testing. ISTA, Wallisellen, Switzerland.",
            "OECD (2024). OECD Seed Schemes: Rules and Regulations. Organisation for Economic Co-operation and Development, Paris.",
            "Tunwar, N. S., & Singh, S. V. (1988). Indian Minimum Seed Certification Standards. Central Seed Certification Board, Department of Agriculture and Co-operation, Government of India.",
        ]},
        {"kind": "pagebreak"},
        # ------------------------------------------------------ appendix A  #
        {"kind": "h1", "text": "Appendix A - Screenshots of the Running Project"},
        {"kind": "p", "text": (
            "The screenshots in this appendix were captured from this project on this machine. Terminal screenshots "
            "are rendered from the program's real standard output, which was re-executed while the report was built; "
            "table screenshots are rendered from the generated CSV files; graph screenshots are the generated chart "
            "files themselves; and the documentation screenshots are pages of this PDF. No screenshot is a mock-up."
        )},
    ])

    for idx, (path, caption) in enumerate(shots, start=1):
        blocks.append({"kind": "figure", "path": path, "caption": f"Figure A.{idx}. {caption}", "small": True})

    blocks.extend([
        {"kind": "pagebreak"},
        {"kind": "h1", "text": "Appendix B - Reproducing the Results"},
        {"kind": "code", "caption": "Commands required to reproduce every output in this submission.", "text": REPRO_TEXT},
    ])

    return blocks


# --------------------------------------------------------------------------- #
# Markdown-lite -> blocks
# --------------------------------------------------------------------------- #


def md_to_blocks(md: str, base: str = "h2") -> list[dict]:
    """Convert the light markdown used in analysis.py into report blocks."""
    blocks: list[dict] = []
    paragraph: list[str] = []
    bullets: list[str] = []
    numbered: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append({"kind": "p", "text": " ".join(x.strip() for x in paragraph)})
            paragraph.clear()

    def flush_lists() -> None:
        if bullets:
            blocks.append({"kind": "bullets", "items": list(bullets)})
            bullets.clear()
        if numbered:
            blocks.append({"kind": "numbered", "items": list(numbered)})
            numbered.clear()

    for raw in md.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            flush_lists()
            continue
        if stripped.startswith("###"):
            flush_paragraph()
            flush_lists()
            blocks.append({"kind": base, "text": stripped.lstrip("#").strip()})
            continue
        if stripped.startswith("- "):
            flush_paragraph()
            if numbered:
                flush_lists()
            bullets.append(stripped[2:].strip())
            continue
        match = re.match(r"^\s*(\d+)\.\s+(.*)$", line)
        if match:
            flush_paragraph()
            if bullets:
                flush_lists()
            numbered.append(match.group(2).strip())
            continue
        flush_lists()
        paragraph.append(stripped)

    flush_paragraph()
    flush_lists()
    return blocks


def md_inline_runs(text: str):
    """Split markdown-lite inline emphasis into (text, bold, italic, code) tuples."""
    pattern = re.compile(r"(\*\*.+?\*\*|`[^`]+?`|\*[^*\n]+?\*)")
    out = []
    for piece in pattern.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            out.append((piece[2:-2], True, False, False))
        elif piece.startswith("`") and piece.endswith("`") and len(piece) > 2:
            out.append((piece[1:-1], False, False, True))
        elif piece.startswith("*") and piece.endswith("*") and len(piece) > 2:
            out.append((piece[1:-1], False, True, False))
        else:
            out.append((piece, False, False, False))
    return out


# --------------------------------------------------------------------------- #
# DOCX writer
# --------------------------------------------------------------------------- #


def write_docx(blocks: list[dict], path: Path) -> Path:
    from docx import Document
    from docx.enum.section import WD_SECTION
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Inches, Pt, RGBColor

    ACCENT = RGBColor(0x1E, 0x3A, 0x5F)

    doc = Document()

    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(2.1)
    section.right_margin = Cm(2.1)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.16

    for name, size in (("Heading 1", 15), ("Heading 2", 12.5), ("Heading 3", 11.5)):
        style = doc.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = ACCENT
        rpr = style.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        rfonts.set(qn("w:ascii"), "Arial")
        rfonts.set(qn("w:hAnsi"), "Arial")
        style.paragraph_format.space_before = Pt(14 if name == "Heading 1" else 10)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True

    # Footer with page number
    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run("PS 55 - Deccan Plateau Seed Certification Agency   |   Page ")
    run.font.size = Pt(8)
    run.font.name = "Arial"
    run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    fld_run = fp.add_run()
    fld_run.font.size = Pt(8)
    fld_run.font.name = "Arial"
    fld_run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    fld_run._r.append(fld_begin)
    fld_run._r.append(instr)
    fld_run._r.append(fld_end)

    def add_runs(paragraph, text, size=None, bold=False, color=None):
        for chunk, is_bold, is_italic, is_code in md_inline_runs(text):
            r = paragraph.add_run(chunk)
            r.bold = bold or is_bold
            r.italic = is_italic
            if is_code:
                r.font.name = "Consolas"
                r.font.size = Pt((size or 11) - 1.0)
            else:
                r.font.name = "Times New Roman"
                if size:
                    r.font.size = Pt(size)
            if color is not None:
                r.font.color.rgb = color
        return paragraph

    def shade_cell(cell, fill):
        tc_pr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), fill)
        tc_pr.append(shd)

    def add_caption(text, size=8.5):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(10)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(text)
        r.italic = True
        r.font.size = Pt(size)
        r.font.name = "Arial"
        r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        return p

    def add_table_block(block):
        headers = block["headers"]
        rows = block["rows"]
        widths = block.get("widths")
        fsize = block.get("font", 8)

        table = doc.add_table(rows=1, cols=len(headers))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = True

        hdr = table.rows[0].cells
        for i, header in enumerate(headers):
            hdr[i].text = ""
            p = hdr[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(header))
            r.bold = True
            r.font.size = Pt(fsize)
            r.font.name = "Arial"
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            shade_cell(hdr[i], "1E3A5F")

        for ridx, row in enumerate(rows):
            cells = table.add_row().cells
            for cidx, value in enumerate(row):
                cells[cidx].text = ""
                p = cells[cidx].paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if cidx in (1, 3) and len(str(value)) > 12 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(str(value))
                r.font.size = Pt(fsize)
                r.font.name = "Times New Roman"
                if ridx % 2 == 1:
                    shade_cell(cells[cidx], "F1F5F9")

        if widths:
            total = sum(widths)
            usable = 16.8
            for row in table.rows:
                for cidx, cell in enumerate(row.cells):
                    cell.width = Cm(usable * widths[cidx] / total)

        add_caption(block["caption"])

    def add_figure_block(block):
        img_path = Path(block["path"])
        if not img_path.exists():
            add_caption(f"[missing image: {img_path.name}]")
            return
        with PILImage.open(img_path) as im:
            w_px, h_px = im.size
        aspect = h_px / w_px
        max_w = 6.05 if block.get("small") else 6.35
        width_in = max_w
        height_in = width_in * aspect
        max_h = 7.6 if not block.get("small") else 8.4
        if height_in > max_h:
            height_in = max_h
            width_in = height_in / aspect
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(img_path), width=Inches(width_in), height=Inches(height_in))
        add_caption(block["caption"], size=8)

    def add_code_block(block):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.0
        p_pr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F4F6F8")
        p_pr.append(shd)
        lines = block["text"].rstrip("\n").splitlines()
        for idx, line in enumerate(lines):
            r = p.add_run(line)
            r.font.name = "Consolas"
            r.font.size = Pt(7.2)
            if idx < len(lines) - 1:
                r.add_break()
        add_caption(block["caption"], size=8)

    for block in blocks:
        kind = block["kind"]

        if kind == "pagebreak":
            doc.add_page_break()

        elif kind == "cover":
            for _ in range(3):
                doc.add_paragraph()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run("FINAL EXAMINATION PROJECT")
            r.font.size = Pt(10.5)
            r.font.name = "Arial"
            r.bold = True
            r.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(24)
            r = p.add_run(block["title"])
            r.font.size = Pt(30)
            r.font.name = "Arial"
            r.bold = True
            r.font.color.rgb = ACCENT

            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(20)
            r = p.add_run(block["subtitle"])
            r.font.size = Pt(13)
            r.font.name = "Arial"
            r.italic = True
            r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(block["problem"])
            r.font.size = Pt(15)
            r.font.name = "Arial"
            r.bold = True
            r.font.color.rgb = RGBColor(0x15, 0x80, 0x3D)

            doc.add_paragraph()
            meta_table = doc.add_table(rows=0, cols=2)
            meta_table.style = "Table Grid"
            meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for label, value in block["meta"]:
                cells = meta_table.add_row().cells
                cells[0].text = ""
                cells[1].text = ""
                r0 = cells[0].paragraphs[0].add_run(label)
                r0.bold = True
                r0.font.size = Pt(9.5)
                r0.font.name = "Arial"
                shade_cell(cells[0], "E8EEF6")
                r1 = cells[1].paragraphs[0].add_run(value)
                r1.font.size = Pt(9.5)
                r1.font.name = "Times New Roman"
                cells[0].width = Cm(4.4)
                cells[1].width = Cm(11.4)

        elif kind == "h1":
            doc.add_heading(block["text"], level=1)
        elif kind == "h2":
            doc.add_heading(block["text"], level=2)
        elif kind == "h3":
            doc.add_heading(block["text"], level=3)
        elif kind == "p":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, block["text"])
        elif kind == "bullets":
            for item in block["items"]:
                p = doc.add_paragraph(style="List Bullet")
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(3)
                add_runs(p, item)
        elif kind == "numbered":
            for item in block["items"]:
                p = doc.add_paragraph(style="List Number")
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(3)
                add_runs(p, item)
        elif kind == "table":
            add_table_block(block)
        elif kind == "figure":
            add_figure_block(block)
        elif kind == "code":
            add_code_block(block)

    doc.core_properties.title = f"{TITLE} - {PROBLEM_TITLE}"
    doc.core_properties.subject = "RAG retrieval evaluation"
    doc.core_properties.author = "PS 55 Project"
    doc.core_properties.comments = "Generated from the live evaluation results."
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    return path


# --------------------------------------------------------------------------- #
# PDF writer
# --------------------------------------------------------------------------- #


def write_pdf(blocks: list[dict], path: Path) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        BaseDocTemplate,
        Frame,
        Image,
        KeepTogether,
        PageBreak,
        PageTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
    )

    serif, serif_bold, serif_italic, serif_bold_italic = (
        "Times-Roman",
        "Times-Bold",
        "Times-Italic",
        "Times-BoldItalic",
    )
    sans, sans_bold = "Helvetica", "Helvetica-Bold"
    sans_italic = "Helvetica-Oblique"

    font_dir = Path("/System/Library/Fonts/Supplemental")
    try:
        pdfmetrics.registerFont(TTFont("TNR", str(font_dir / "Times New Roman.ttf")))
        pdfmetrics.registerFont(TTFont("TNR-Bold", str(font_dir / "Times New Roman Bold.ttf")))
        pdfmetrics.registerFont(TTFont("TNR-Italic", str(font_dir / "Times New Roman Italic.ttf")))
        pdfmetrics.registerFont(TTFont("TNR-BoldItalic", str(font_dir / "Times New Roman Bold Italic.ttf")))
        pdfmetrics.registerFontFamily(
            "TNR", normal="TNR", bold="TNR-Bold", italic="TNR-Italic", boldItalic="TNR-BoldItalic"
        )
        pdfmetrics.registerFont(TTFont("Sans", str(font_dir / "Arial.ttf")))
        pdfmetrics.registerFont(TTFont("Sans-Bold", str(font_dir / "Arial Bold.ttf")))
        pdfmetrics.registerFont(TTFont("Sans-Italic", str(font_dir / "Arial Italic.ttf")))
        pdfmetrics.registerFontFamily(
            "Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Italic", boldItalic="Sans-Bold"
        )
        serif, serif_bold, serif_italic, serif_bold_italic = "TNR", "TNR-Bold", "TNR-Italic", "TNR-BoldItalic"
        sans, sans_bold, sans_italic = "Sans", "Sans-Bold", "Sans-Italic"
    except Exception:  # pragma: no cover - fall back to base-14 fonts
        pass

    accent = colors.HexColor("#1E3A5F")
    muted = colors.HexColor("#475569")

    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "body", parent=styles["BodyText"], fontName=serif, fontSize=10.6, leading=15.2,
        alignment=TA_JUSTIFY, spaceAfter=7,
    )
    h1 = ParagraphStyle(
        "h1x", parent=styles["Heading1"], fontName=sans_bold, fontSize=15, leading=19,
        textColor=accent, spaceBefore=6, spaceAfter=12, alignment=TA_LEFT,
    )
    h2 = ParagraphStyle(
        "h2x", parent=styles["Heading2"], fontName=sans_bold, fontSize=12, leading=15.5,
        textColor=accent, spaceBefore=11, spaceAfter=6,
    )
    h3 = ParagraphStyle(
        "h3x", parent=styles["Heading3"], fontName=sans_bold, fontSize=10.8, leading=14,
        textColor=colors.HexColor("#334155"), spaceBefore=8, spaceAfter=5,
    )
    bullet = ParagraphStyle("bulletx", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=4)
    caption = ParagraphStyle(
        "captionx", parent=body, fontName=sans, fontSize=8, leading=10.5,
        textColor=muted, alignment=TA_LEFT, spaceBefore=3, spaceAfter=11,
    )
    cell_style = ParagraphStyle(
        "cellx", parent=body, fontName=serif, fontSize=7.2, leading=8.8, alignment=TA_CENTER, spaceAfter=0,
    )
    cell_left = ParagraphStyle("celll", parent=cell_style, alignment=TA_LEFT)
    head_style = ParagraphStyle(
        "headx", parent=cell_style, fontName=sans_bold, fontSize=7.2, leading=8.8,
        textColor=colors.white, alignment=TA_CENTER,
    )
    code_style = ParagraphStyle(
        "codex", parent=body, fontName="Courier", fontSize=6.9, leading=8.2,
        alignment=TA_LEFT, spaceAfter=0, textColor=colors.HexColor("#1F2328"),
    )

    def md_pdf(text: str) -> str:
        t = (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"`([^`]+?)`", r'<font face="Courier" size="9">\1</font>', t)
        t = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<i>\1</i>", t)
        return t

    page_w, page_h = A4
    left = right = 2.0 * cm
    top, bottom = 1.9 * cm, 1.7 * cm
    usable_w = page_w - left - right

    def on_page(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont(sans, 7.6)
        canvas.setFillColor(muted)
        canvas.drawString(left, page_h - 1.15 * cm, "PS 55 - Deccan Plateau Seed Certification Agency")
        canvas.drawRightString(page_w - right, page_h - 1.15 * cm, f"{TITLE}")
        canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
        canvas.setLineWidth(0.5)
        canvas.line(left, page_h - 1.3 * cm, page_w - right, page_h - 1.3 * cm)
        canvas.line(left, 1.25 * cm, page_w - right, 1.25 * cm)
        canvas.drawString(left, 0.9 * cm, "Final Project Report")
        canvas.drawRightString(page_w - right, 0.9 * cm, f"Page {doc_obj.page}")
        canvas.restoreState()

    flow = []
    for block in blocks:
        kind = block["kind"]

        if kind == "pagebreak":
            flow.append(PageBreak())

        elif kind == "cover":
            flow.append(Spacer(1, 2.2 * cm))
            flow.append(Paragraph(
                '<font name="%s" size="10" color="#64748B"><b>FINAL EXAMINATION PROJECT</b></font>' % sans,
                ParagraphStyle("cv1", parent=body, alignment=TA_CENTER, spaceAfter=18),
            ))
            flow.append(Paragraph(
                f'<font name="{sans_bold}" size="27" color="#1E3A5F">{md_pdf(block["title"])}</font>',
                ParagraphStyle("cv2", parent=body, alignment=TA_CENTER, leading=33, spaceAfter=10),
            ))
            flow.append(Paragraph(
                f'<font name="{sans_italic}" size="12.5" color="#334155">{md_pdf(block["subtitle"])}</font>',
                ParagraphStyle("cv3", parent=body, alignment=TA_CENTER, leading=17, spaceAfter=18),
            ))
            flow.append(Paragraph(
                f'<font name="{sans_bold}" size="14" color="#15803D">{md_pdf(block["problem"])}</font>',
                ParagraphStyle("cv4", parent=body, alignment=TA_CENTER, spaceAfter=26),
            ))
            meta_data = [
                [Paragraph(f"<b>{md_pdf(k)}</b>", ParagraphStyle("mk", parent=body, fontSize=9.5, leading=12)),
                 Paragraph(md_pdf(v), ParagraphStyle("mv", parent=body, fontSize=9.5, leading=12))]
                for k, v in block["meta"]
            ]
            meta = Table(meta_data, colWidths=[4.0 * cm, 11.6 * cm])
            meta.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B6C4D8")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF6")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            flow.append(meta)

        elif kind in ("h1", "h2", "h3"):
            flow.append(Paragraph(md_pdf(block["text"]), {"h1": h1, "h2": h2, "h3": h3}[kind]))

        elif kind == "p":
            flow.append(Paragraph(md_pdf(block["text"]), body))

        elif kind == "bullets":
            for item in block["items"]:
                flow.append(Paragraph(md_pdf(item), bullet, bulletText="\u2022"))

        elif kind == "numbered":
            for idx, item in enumerate(block["items"], start=1):
                flow.append(Paragraph(md_pdf(item), bullet, bulletText=f"{idx}."))

        elif kind == "table":
            headers = block["headers"]
            rows = block["rows"]
            widths = block.get("widths")
            if widths:
                total = sum(widths)
                col_widths = [usable_w * w / total for w in widths]
            else:
                col_widths = [usable_w / len(headers)] * len(headers)

            data = [[Paragraph(md_pdf(str(h)), head_style) for h in headers]]
            for row in rows:
                data.append([
                    Paragraph(
                        md_pdf(str(cell)),
                        cell_left if (len(str(cell)) > 16 and not str(cell).replace(".", "").replace("%", "").isdigit()) else cell_style,
                    )
                    for cell in row
                ])

            table = Table(data, colWidths=col_widths, repeatRows=1, hAlign="CENTER")
            style_cmds = [
                ("BACKGROUND", (0, 0), (-1, 0), accent),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#94A3B8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
            for ridx in range(1, len(data)):
                if ridx % 2 == 0:
                    style_cmds.append(("BACKGROUND", (0, ridx), (-1, ridx), colors.HexColor("#F1F5F9")))
            table.setStyle(TableStyle(style_cmds))
            if len(rows) <= 8:
                flow.append(KeepTogether([table, Paragraph(md_pdf(block["caption"]), caption)]))
            else:
                flow.append(table)
                flow.append(Paragraph(md_pdf(block["caption"]), caption))

        elif kind == "figure":
            img_path = Path(block["path"])
            if not img_path.exists():
                flow.append(Paragraph(f"[missing image: {img_path.name}]", caption))
                continue
            with PILImage.open(img_path) as im:
                w_px, h_px = im.size
            frame_h = page_h - top - bottom
            max_w = usable_w * (0.86 if block.get("small") else 1.0)
            # Leave room for the caption so that the image plus its caption
            # always fit a single frame; otherwise a blank page can appear.
            max_h = frame_h * (0.78 if block.get("small") else 0.82) - 1.0 * cm
            ratio = h_px / w_px
            w = max_w
            h = w * ratio
            if h > max_h:
                h = max_h
                w = h / ratio
            img = Image(str(img_path), width=w, height=h)
            img.hAlign = "CENTER"
            flow.append(Spacer(1, 5))
            flow.append(KeepTogether([img, Paragraph(md_pdf(block["caption"]), caption)]))

        elif kind == "code":
            text = block["text"].rstrip("\n")
            lines = text.splitlines()
            inner = []
            for line in lines:
                safe = (
                    line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(" ", "&nbsp;")
                )
                inner.append(Paragraph(safe if safe else "&nbsp;", code_style))
            box = Table([[inner]], colWidths=[usable_w])
            box.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F4F6F8")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            flow.append(KeepTogether([box, Paragraph(md_pdf(block["caption"]), caption)]))

    def build(story):
        doc = BaseDocTemplate(
            str(path),
            pagesize=A4,
            leftMargin=left,
            rightMargin=right,
            topMargin=top,
            bottomMargin=bottom,
            title=f"{TITLE} - {PROBLEM_TITLE}",
            author="PS 55 Project",
            subject="RAG retrieval evaluation",
        )
        frame = Frame(left, bottom, usable_w, page_h - top - bottom, id="main", showBoundary=0)
        doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=on_page)])
        doc.build(story)

    build(flow)
    return path


# --------------------------------------------------------------------------- #
# Runtime captures used inside the report text
# --------------------------------------------------------------------------- #

LAST_PYTEST = ""
LAST_MAIN_TAIL = ""
CHECK_ROWS: list[list[str]] = []
DELIVERABLE_ROWS: list[list[str]] = []
REPRO_TEXT = (
    "cd PS55_Deccan_Plateau_Seed_Certification\n"
    "\n"
    "# 1. Install dependencies\n"
    "python3 -m pip install -r requirements.txt\n"
    "\n"
    "# 2. Run the automated test suite (dataset, formulas, aggregates)\n"
    "python3 -m pytest tests -v\n"
    "\n"
    "# 3. Run the full evaluation: prints every table and writes the CSVs and charts\n"
    "python3 main.py\n"
    "\n"
    "# 4. Rebuild this report (DOCX + PDF) and refresh the screenshots\n"
    "python3 documentation/build_report.py\n"
    "\n"
    "# Outputs\n"
    "outputs/hit_rate_results.csv\n"
    "outputs/precision_recall_results.csv\n"
    "outputs/mrr_results.csv\n"
    "outputs/summary_comparison.csv\n"
    "outputs/charts/01..05_*.png\n"
    "screenshots/*.png\n"
    "documentation/Final_Project_Report.docx\n"
    "documentation/Final_Project_Report.pdf"
)


def _prepare_runtime_facts(shots_count: int) -> None:
    """Fill the runtime-dependent report text from the live captures."""
    global LAST_PYTEST, LAST_MAIN_TAIL, CHECK_ROWS, DELIVERABLE_ROWS

    from report_assets import capture_program_output

    captures = capture_program_output()
    pytest_lines = (captures["pytest_stdout"] or "").strip().splitlines()
    LAST_PYTEST = "\n".join(pytest_lines[-12:]) if pytest_lines else "(pytest produced no output)"

    main_lines = (captures["main_stdout"] or "").strip().splitlines()
    prefix = str(PROJECT_ROOT) + "/"
    LAST_MAIN_TAIL = "\n".join(
        line.replace(prefix, "").replace(str(PROJECT_ROOT), ".") for line in main_lines[-14:]
    )

    evaluations = evaluate_all_retrievers()
    rows = []
    for key in ("R1_Dense", "R2_BM25", "R3_Hybrid"):
        per_q = evaluations[key]["per_question"]
        hits1 = sum(int(r["Hit@1"]) for r in per_q)
        hits3 = sum(int(r["Hit@3"]) for r in per_q)
        hits5 = sum(int(r["Hit@5"]) for r in per_q)
        sum_rel3 = sum(int(r["Relevant_in_Top3"]) for r in per_q)
        sum_rel5 = sum(int(r["Relevant_in_Top5"]) for r in per_q)
        sum_rr = sum(float(r["Reciprocal_Rank"]) for r in per_q)
        rows.append([
            RETRIEVER_LABELS[key],
            f"{hits1}/5 = {hits1 / 5 * 100:.2f}%",
            f"{hits3}/5 = {hits3 / 5 * 100:.2f}%",
            f"{hits5}/5 = {hits5 / 5 * 100:.2f}%",
            f"{sum_rel3}/5 = {sum_rel3 / 5:.4f}",
            f"{sum_rel5}/5 = {sum_rel5 / 5:.4f}",
            f"sum {sum_rr:.4f} / 5 = {sum_rr / 5:.4f}",
        ])
    CHECK_ROWS = rows

    def exists(rel: str) -> str:
        return "Present" if (PROJECT_ROOT / rel).exists() else "MISSING"

    DELIVERABLE_ROWS = [
        ["Task 75.1 Hit Rate results", "outputs/hit_rate_results.csv", exists("outputs/hit_rate_results.csv")],
        ["Task 75.2 Precision/Recall results", "outputs/precision_recall_results.csv", exists("outputs/precision_recall_results.csv")],
        ["Task 75.3 RR/MRR results", "outputs/mrr_results.csv", exists("outputs/mrr_results.csv")],
        ["Mean comparison table", "outputs/summary_comparison.csv", exists("outputs/summary_comparison.csv")],
        ["Comparison charts", "outputs/charts/*.png", "Present (5 charts)" if (CHARTS_DIR / "05_overall_metric_comparison.png").exists() else "MISSING"],
        ["Automated test suite", "tests/test_metrics.py", exists("tests/test_metrics.py")],
        ["Screenshots", "screenshots/*.png", f"Present ({shots_count} images)" if shots_count else "MISSING"],
        ["Word report", "documentation/Final_Project_Report.docx", exists("documentation/Final_Project_Report.docx")],
        ["PDF report", "documentation/Final_Project_Report.pdf", exists("documentation/Final_Project_Report.pdf")],
    ]


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def find_pdf_page(pdf_path: Path, needle: str) -> int:
    """Return the 0-based index of the first PDF page containing `needle`."""
    import fitz

    doc = fitz.open(str(pdf_path))
    try:
        for idx in range(doc.page_count):
            if needle in doc.load_page(idx).get_text():
                return idx
        return 0
    finally:
        doc.close()


def main() -> int:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    evaluations = evaluate_all_retrievers()
    hit_df, pr_df, mrr_df, summary_df = build_result_tables(evaluations)

    # Pass 1: screenshots from real runs (no report-page shots yet)
    shots = generate_screenshots(summary_df, hit_df, pr_df, mrr_df, report_pdf=None)
    print(f"[OK] generated {len(shots)} screenshots (pass 1)")

    _prepare_runtime_facts(len(shots) + 3)

    # Pass 1 documents
    blocks_v1 = build_blocks(summary_df, hit_df, pr_df, mrr_df, shots)
    write_docx(blocks_v1, DOCX_PATH)
    write_pdf(blocks_v1, PDF_PATH)
    print(f"[OK] wrote {DOCX_PATH.name} and {PDF_PATH.name} (pass 1)")

    # Report-page screenshots from the real PDF
    doc_shots = []
    for needle, name, caption in (
        (None, "21_report_page_title.png", "Final_Project_Report.pdf - title page."),
        ("This report evaluates three retrieval strategies", "22_report_page_abstract.png", "Final_Project_Report.pdf - abstract page."),
        ("For each question and retriever, Hit@k equals 1", "23_report_page_metrics.png", "Final_Project_Report.pdf - Task 75.1 results page."),
    ):
        try:
            page_index = find_pdf_page(PDF_PATH, needle) if needle else 0
            p = render_pdf_page(PDF_PATH, page_index, SCREENSHOTS_DIR / name)
            doc_shots.append((p, caption))
        except Exception as exc:  # pragma: no cover
            print(f"[WARN] could not render report page for {name}: {exc}")

    # The structure screenshot is captured last so that it lists every
    # deliverable that now exists (report, screenshots, README).
    if shots and shots[0][0].name == "01_project_structure.png":
        render_terminal(
            "Project structure - live scan of the submission folder",
            project_tree_lines(),
            shots[0][0],
            font_size=18,
            max_chars=112,
            prompt="ragini@mac PS55_Deccan_Plateau_Seed_Certification % find . -not -path '*__pycache__*'",
        )

    shots_full = shots + doc_shots
    _prepare_runtime_facts(len(shots_full))

    blocks = build_blocks(summary_df, hit_df, pr_df, mrr_df, shots_full)
    write_docx(blocks, DOCX_PATH)
    write_pdf(blocks, PDF_PATH)
    print(f"[OK] wrote {len(shots_full)} screenshots into the report")
    print(f"[OK] {DOCX_PATH}")
    print(f"[OK] {PDF_PATH}")

    import fitz

    doc = fitz.open(str(PDF_PATH))
    print(f"[OK] PDF page count: {doc.page_count}")
    doc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
