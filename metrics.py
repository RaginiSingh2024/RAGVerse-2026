"""
metrics.py
----------
Manual, transparent Python implementation of standard information-retrieval
evaluation metrics for RAG systems:
- Hit Rate@k (k = 1, 3, 5)
- Precision@k (k = 3, 5)
- Recall@k (k = 3, 5)
- Reciprocal Rank (RR) and Mean Reciprocal Rank (MRR)

No external retrieval-metric library is used; all formulas are computed
directly from first principles so every intermediate count is verifiable.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from dataset import (
    GROUND_TRUTH,
    RETRIEVAL_RESULTS,
    RETRIEVER_KEYS,
    RETRIEVER_LABELS,
    QuestionGroundTruth,
)


def deduplicate_preserve_order(chunks: Sequence[str]) -> List[str]:
    """
    Remove duplicate chunk IDs while strictly preserving original ranking order.

    Prevents duplicate retrieved chunk IDs from inflating Precision@k or Recall@k.
    """
    seen: set[str] = set()
    unique_chunks: List[str] = []
    for chunk_id in chunks:
        if chunk_id not in seen:
            seen.add(chunk_id)
            unique_chunks.append(chunk_id)
    return unique_chunks


def _top_k_unique(retrieved_chunks: Sequence[str], k: int) -> List[str]:
    """Validate k and return the top-k deduplicated retrieved chunks in order."""
    if k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}.")
    deduped = deduplicate_preserve_order(retrieved_chunks)
    return deduped[:k]


def calculate_hit_rate(
    retrieved_chunks: Sequence[str],
    relevant_chunks: Iterable[str],
    k: int,
) -> int:
    """
    Compute Hit@k for a single question.

    Returns 1 if at least one ground-truth relevant chunk appears within the
    top-k retrieved chunks, else 0.
    """
    relevant_set = set(relevant_chunks)
    if not relevant_set:
        raise ValueError("relevant_chunks cannot be empty.")
    top_k = _top_k_unique(retrieved_chunks, k)
    return 1 if any(chunk in relevant_set for chunk in top_k) else 0


def calculate_precision_at_k(
    retrieved_chunks: Sequence[str],
    relevant_chunks: Iterable[str],
    k: int,
) -> Tuple[int, int, float]:
    """
    Compute Precision@k for a single question.

    Formula:
        Precision@k = (# of relevant chunks in top-k) / k

    Returns:
        (relevant_in_top_k, k, precision_value)
    """
    relevant_set = set(relevant_chunks)
    if not relevant_set:
        raise ValueError("relevant_chunks cannot be empty.")
    top_k = _top_k_unique(retrieved_chunks, k)
    relevant_count = sum(1 for chunk in top_k if chunk in relevant_set)
    precision = relevant_count / k
    return relevant_count, k, precision


def calculate_recall_at_k(
    retrieved_chunks: Sequence[str],
    relevant_chunks: Iterable[str],
    k: int,
) -> Tuple[int, int, float]:
    """
    Compute Recall@k for a single question.

    Formula:
        Recall@k = (# of relevant chunks in top-k) / (Total # of relevant chunks)

    Returns:
        (relevant_in_top_k, total_relevant, recall_value)
    """
    relevant_set = set(relevant_chunks)
    total_relevant = len(relevant_set)
    if total_relevant == 0:
        raise ValueError("relevant_chunks cannot be empty.")
    top_k = _top_k_unique(retrieved_chunks, k)
    relevant_count = sum(1 for chunk in top_k if chunk in relevant_set)
    recall = relevant_count / total_relevant
    return relevant_count, total_relevant, recall


def calculate_reciprocal_rank(
    retrieved_chunks: Sequence[str],
    relevant_chunks: Iterable[str],
    max_k: int = 5,
) -> Tuple[Optional[str], Optional[int], float]:
    """
    Compute Reciprocal Rank (RR) for a single question within top `max_k` results.

    Formula:
        RR = 1 / rank_of_first_relevant_chunk (1-indexed), or 0.0 if none found.

    Returns:
        (first_relevant_chunk_id_or_None, 1_based_rank_or_None, reciprocal_rank)
    """
    relevant_set = set(relevant_chunks)
    if not relevant_set:
        raise ValueError("relevant_chunks cannot be empty.")
    top_k = _top_k_unique(retrieved_chunks, max_k)
    for rank, chunk_id in enumerate(top_k, start=1):
        if chunk_id in relevant_set:
            return chunk_id, rank, 1.0 / rank
    return None, None, 0.0


def calculate_mrr(reciprocal_ranks: Sequence[float]) -> float:
    """
    Compute Mean Reciprocal Rank (MRR) across all evaluated questions.

    Formula:
        MRR = sum(RR_i) / N
    """
    if not reciprocal_ranks:
        raise ValueError("reciprocal_ranks cannot be empty.")
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def evaluate_retriever(
    retriever_key: str,
    ground_truth: Dict[str, QuestionGroundTruth] = GROUND_TRUTH,
    retrieval_results: Dict[str, Dict[str, Tuple[str, ...]]] = RETRIEVAL_RESULTS,
) -> Dict[str, object]:
    """
    Evaluate a single retriever across all questions for Hit@1/3/5,
    Precision@3/5, Recall@3/5, and RR/MRR.
    """
    if retriever_key not in RETRIEVER_LABELS:
        raise KeyError(f"Unknown retriever key: {retriever_key}")

    question_rows: List[Dict[str, object]] = []
    rr_values: List[float] = []

    for qid in sorted(ground_truth.keys()):
        gt = ground_truth[qid]
        retrieved = retrieval_results[qid][retriever_key]
        relevant = gt.relevant_chunks

        hit_1 = calculate_hit_rate(retrieved, relevant, k=1)
        hit_3 = calculate_hit_rate(retrieved, relevant, k=3)
        hit_5 = calculate_hit_rate(retrieved, relevant, k=5)

        rel_top3, _, p_at_3 = calculate_precision_at_k(retrieved, relevant, k=3)
        rel_top5, _, p_at_5 = calculate_precision_at_k(retrieved, relevant, k=5)
        _, total_rel, r_at_3 = calculate_recall_at_k(retrieved, relevant, k=3)
        _, _, r_at_5 = calculate_recall_at_k(retrieved, relevant, k=5)

        first_chunk, first_rank, rr = calculate_reciprocal_rank(retrieved, relevant, max_k=5)
        rr_values.append(rr)

        question_rows.append(
            {
                "Question_ID": qid,
                "Question": gt.question_text,
                "Retriever_Key": retriever_key,
                "Retriever": RETRIEVER_LABELS[retriever_key],
                "Ground_Truth_Chunks": ", ".join(relevant),
                "Total_Relevant": total_rel,
                "Top_5_Retrieved": ", ".join(retrieved),
                "Hit@1": hit_1,
                "Hit@3": hit_3,
                "Hit@5": hit_5,
                "Hit@1_Pct": hit_1 * 100.0,
                "Hit@3_Pct": hit_3 * 100.0,
                "Hit@5_Pct": hit_5 * 100.0,
                "Relevant_in_Top3": rel_top3,
                "Precision@3": round(p_at_3, 6),
                "Precision@3_Pct": round(p_at_3 * 100.0, 2),
                "Recall@3": round(r_at_3, 6),
                "Recall@3_Pct": round(r_at_3 * 100.0, 2),
                "Relevant_in_Top5": rel_top5,
                "Precision@5": round(p_at_5, 6),
                "Precision@5_Pct": round(p_at_5 * 100.0, 2),
                "Recall@5": round(r_at_5, 6),
                "Recall@5_Pct": round(r_at_5 * 100.0, 2),
                "First_Relevant_Chunk": first_chunk if first_chunk is not None else "None",
                "First_Relevant_Rank": first_rank if first_rank is not None else "Not in Top 5",
                "Reciprocal_Rank": round(rr, 6),
            }
        )

    n = len(question_rows)
    mean_metrics = {
        "Retriever_Key": retriever_key,
        "Retriever": RETRIEVER_LABELS[retriever_key],
        "Hit_Rate@1_Pct": round(sum(r["Hit@1"] for r in question_rows) / n * 100.0, 2),
        "Hit_Rate@3_Pct": round(sum(r["Hit@3"] for r in question_rows) / n * 100.0, 2),
        "Hit_Rate@5_Pct": round(sum(r["Hit@5"] for r in question_rows) / n * 100.0, 2),
        "Mean_Precision@3": round(sum(r["Precision@3"] for r in question_rows) / n, 4),
        "Mean_Precision@3_Pct": round(sum(r["Precision@3"] for r in question_rows) / n * 100.0, 2),
        "Mean_Recall@3": round(sum(r["Recall@3"] for r in question_rows) / n, 4),
        "Mean_Recall@3_Pct": round(sum(r["Recall@3"] for r in question_rows) / n * 100.0, 2),
        "Mean_Precision@5": round(sum(r["Precision@5"] for r in question_rows) / n, 4),
        "Mean_Precision@5_Pct": round(sum(r["Precision@5"] for r in question_rows) / n * 100.0, 2),
        "Mean_Recall@5": round(sum(r["Recall@5"] for r in question_rows) / n, 4),
        "Mean_Recall@5_Pct": round(sum(r["Recall@5"] for r in question_rows) / n * 100.0, 2),
        "MRR": round(calculate_mrr(rr_values), 4),
    }

    return {
        "per_question": question_rows,
        "means": mean_metrics,
    }


def evaluate_all_retrievers(
    ground_truth: Dict[str, QuestionGroundTruth] = GROUND_TRUTH,
    retrieval_results: Dict[str, Dict[str, Tuple[str, ...]]] = RETRIEVAL_RESULTS,
) -> Dict[str, Dict[str, object]]:
    """Run full evaluation across R1_Dense, R2_BM25, and R3_Hybrid."""
    return {
        r_key: evaluate_retriever(r_key, ground_truth, retrieval_results)
        for r_key in RETRIEVER_KEYS
    }


def build_result_tables(
    all_evaluations: Dict[str, Dict[str, object]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build structured pandas DataFrames for:
    1. hit_rate_df
    2. precision_recall_df
    3. mrr_df
    4. summary_df
    """
    all_rows: List[Dict[str, object]] = []
    for r_key in RETRIEVER_KEYS:
        all_rows.extend(all_evaluations[r_key]["per_question"])  # type: ignore[arg-type]

    full_df = pd.DataFrame(all_rows)

    hit_rate_df = full_df[
        [
            "Question_ID",
            "Retriever",
            "Ground_Truth_Chunks",
            "Top_5_Retrieved",
            "Hit@1",
            "Hit@1_Pct",
            "Hit@3",
            "Hit@3_Pct",
            "Hit@5",
            "Hit@5_Pct",
        ]
    ].copy()

    precision_recall_df = full_df[
        [
            "Question_ID",
            "Retriever",
            "Total_Relevant",
            "Relevant_in_Top3",
            "Precision@3",
            "Precision@3_Pct",
            "Recall@3",
            "Recall@3_Pct",
            "Relevant_in_Top5",
            "Precision@5",
            "Precision@5_Pct",
            "Recall@5",
            "Recall@5_Pct",
        ]
    ].copy()

    mrr_df = full_df[
        [
            "Question_ID",
            "Retriever",
            "Ground_Truth_Chunks",
            "Top_5_Retrieved",
            "First_Relevant_Chunk",
            "First_Relevant_Rank",
            "Reciprocal_Rank",
        ]
    ].copy()

    summary_df = generate_summary(all_evaluations)
    return hit_rate_df, precision_recall_df, mrr_df, summary_df


def generate_summary(all_evaluations: Dict[str, Dict[str, object]]) -> pd.DataFrame:
    """Create a consolidated comparison DataFrame across all retrievers."""
    mean_rows = [all_evaluations[r_key]["means"] for r_key in RETRIEVER_KEYS]
    return pd.DataFrame(mean_rows)

