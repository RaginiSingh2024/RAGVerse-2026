"""
tests/test_metrics.py
---------------------
Independent verification tests for dataset integrity, duplicate-chunk
protection, per-question calculations, and retriever mean aggregations.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import GROUND_TRUTH, RETRIEVAL_RESULTS, DatasetValidationError, validate_dataset
from metrics import (
    calculate_hit_rate,
    calculate_mrr,
    calculate_precision_at_k,
    calculate_recall_at_k,
    calculate_reciprocal_rank,
    deduplicate_preserve_order,
    evaluate_all_retrievers,
    generate_summary,
)


def test_dataset_validation_passes() -> None:
    validate_dataset(GROUND_TRUTH, RETRIEVAL_RESULTS)


def test_duplicate_protection_preserves_order_and_blocks_inflation() -> None:
    dup_retrieved = ["C12", "C12", "C14", "C13", "C12"]
    assert deduplicate_preserve_order(dup_retrieved) == ["C12", "C14", "C13"]
    rel_top3, k3, p3 = calculate_precision_at_k(dup_retrieved, ["C12", "C13"], k=3)
    assert k3 == 3
    assert rel_top3 == 2  # C12 counted once, plus C13
    assert p3 == pytest.approx(2 / 3)


def test_per_question_expected_calculations() -> None:
    # Q1 R1 Dense: C14, C12, C30, C13, C2 | GT: C12, C13
    q1_r1 = RETRIEVAL_RESULTS["Q1"]["R1_Dense"]
    q1_gt = GROUND_TRUTH["Q1"].relevant_chunks
    assert calculate_hit_rate(q1_r1, q1_gt, 1) == 0
    assert calculate_hit_rate(q1_r1, q1_gt, 3) == 1
    assert calculate_hit_rate(q1_r1, q1_gt, 5) == 1
    assert calculate_precision_at_k(q1_r1, q1_gt, 3)[2] == pytest.approx(1 / 3)
    assert calculate_recall_at_k(q1_r1, q1_gt, 3)[2] == pytest.approx(0.5)
    assert calculate_precision_at_k(q1_r1, q1_gt, 5)[2] == pytest.approx(0.4)
    assert calculate_recall_at_k(q1_r1, q1_gt, 5)[2] == pytest.approx(1.0)
    assert calculate_reciprocal_rank(q1_r1, q1_gt) == ("C12", 2, pytest.approx(0.5))

    # Q3 R3 Hybrid: C55, C70, C71, C56, C57 | GT: C55, C56, C70
    q3_r3 = RETRIEVAL_RESULTS["Q3"]["R3_Hybrid"]
    q3_gt = GROUND_TRUTH["Q3"].relevant_chunks
    assert calculate_precision_at_k(q3_r3, q3_gt, 5)[2] == pytest.approx(0.6)
    assert calculate_recall_at_k(q3_r3, q3_gt, 5)[2] == pytest.approx(1.0)

    # Q5 R1 Dense: C93..C97 | GT: C90, C91
    q5_r1 = RETRIEVAL_RESULTS["Q5"]["R1_Dense"]
    q5_gt = GROUND_TRUTH["Q5"].relevant_chunks
    assert calculate_hit_rate(q5_r1, q5_gt, 5) == 0
    assert calculate_reciprocal_rank(q5_r1, q5_gt) == (None, None, 0.0)


def test_mean_summary_scores_exact() -> None:
    evaluations = evaluate_all_retrievers(GROUND_TRUTH, RETRIEVAL_RESULTS)
    summary = generate_summary(evaluations).set_index("Retriever_Key")

    # R1 Dense
    assert summary.loc["R1_Dense", "Hit_Rate@1_Pct"] == pytest.approx(40.0)
    assert summary.loc["R1_Dense", "Hit_Rate@3_Pct"] == pytest.approx(80.0)
    assert summary.loc["R1_Dense", "Hit_Rate@5_Pct"] == pytest.approx(80.0)
    assert summary.loc["R1_Dense", "Mean_Precision@3_Pct"] == pytest.approx(26.67)
    assert summary.loc["R1_Dense", "Mean_Recall@3_Pct"] == pytest.approx(56.67)
    assert summary.loc["R1_Dense", "Mean_Precision@5_Pct"] == pytest.approx(20.0)
    assert summary.loc["R1_Dense", "Mean_Recall@5_Pct"] == pytest.approx(66.67)
    assert summary.loc["R1_Dense", "MRR"] == pytest.approx(0.5667)

    # R2 BM25
    assert summary.loc["R2_BM25", "Hit_Rate@1_Pct"] == pytest.approx(80.0)
    assert summary.loc["R2_BM25", "Hit_Rate@3_Pct"] == pytest.approx(80.0)
    assert summary.loc["R2_BM25", "Hit_Rate@5_Pct"] == pytest.approx(100.0)
    assert summary.loc["R2_BM25", "Mean_Precision@3_Pct"] == pytest.approx(46.67)
    assert summary.loc["R2_BM25", "Mean_Recall@3_Pct"] == pytest.approx(73.33)
    assert summary.loc["R2_BM25", "Mean_Precision@5_Pct"] == pytest.approx(32.0)
    assert summary.loc["R2_BM25", "Mean_Recall@5_Pct"] == pytest.approx(93.33)
    assert summary.loc["R2_BM25", "MRR"] == pytest.approx(0.85)

    # R3 Hybrid
    assert summary.loc["R3_Hybrid", "Hit_Rate@1_Pct"] == pytest.approx(100.0)
    assert summary.loc["R3_Hybrid", "Hit_Rate@3_Pct"] == pytest.approx(100.0)
    assert summary.loc["R3_Hybrid", "Hit_Rate@5_Pct"] == pytest.approx(100.0)
    assert summary.loc["R3_Hybrid", "Mean_Precision@3_Pct"] == pytest.approx(53.33)
    assert summary.loc["R3_Hybrid", "Mean_Recall@3_Pct"] == pytest.approx(93.33)
    assert summary.loc["R3_Hybrid", "Mean_Precision@5_Pct"] == pytest.approx(36.0)
    assert summary.loc["R3_Hybrid", "Mean_Recall@5_Pct"] == pytest.approx(100.0)
    assert summary.loc["R3_Hybrid", "MRR"] == pytest.approx(1.0)


def test_validation_rejects_duplicates() -> None:
    bad_results = {
        k: dict(v) for k, v in RETRIEVAL_RESULTS.items()
    }
    bad_results["Q1"]["R1_Dense"] = ("C12", "C12", "C14", "C13", "C2")
    with pytest.raises(DatasetValidationError):
        validate_dataset(GROUND_TRUTH, bad_results)

