"""
dataset.py
----------
Stores and validates the exact benchmark dataset for Problem Statement 55:
Deccan Plateau Seed Certification Agency – Comparing Three Retrievers by Hand.

All ground-truth relevant chunk IDs and top-5 ranked retrieval results are
preserved verbatim in their original ranking order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class QuestionGroundTruth:
    """Represents a single evaluation question and its ground-truth chunks."""

    question_id: str
    question_text: str
    relevant_chunks: Tuple[str, ...]


RETRIEVER_KEYS: Tuple[str, ...] = ("R1_Dense", "R2_BM25", "R3_Hybrid")

RETRIEVER_LABELS: Dict[str, str] = {
    "R1_Dense": "R1 Dense",
    "R2_BM25": "R2 BM25",
    "R3_Hybrid": "R3 Hybrid",
}

GROUND_TRUTH: Dict[str, QuestionGroundTruth] = {
    "Q1": QuestionGroundTruth(
        question_id="Q1",
        question_text="Minimum isolation distance for certified hybrid maize seed?",
        relevant_chunks=("C12", "C13"),
    ),
    "Q2": QuestionGroundTruth(
        question_id="Q2",
        question_text="Maximum permitted off-types in foundation-class paddy?",
        relevant_chunks=("C40",),
    ),
    "Q3": QuestionGroundTruth(
        question_id="Q3",
        question_text="How many field inspections are required for hybrid cotton?",
        relevant_chunks=("C55", "C56", "C70"),
    ),
    "Q4": QuestionGroundTruth(
        question_id="Q4",
        question_text="What is the minimum germination standard for soybean?",
        relevant_chunks=("C81",),
    ),
    "Q5": QuestionGroundTruth(
        question_id="Q5",
        question_text="What is the procedure when a seed lot fails the purity test?",
        relevant_chunks=("C90", "C91"),
    ),
}

# Exact top-5 retrieved chunk rankings in original order
RETRIEVAL_RESULTS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "Q1": {
        "R1_Dense": ("C14", "C12", "C30", "C13", "C2"),
        "R2_BM25": ("C12", "C13", "C14", "C9", "C31"),
        "R3_Hybrid": ("C12", "C14", "C13", "C30", "C9"),
    },
    "Q2": {
        "R1_Dense": ("C41", "C42", "C40", "C7", "C3"),
        "R2_BM25": ("C40", "C43", "C8", "C41", "C1"),
        "R3_Hybrid": ("C40", "C41", "C42", "C43", "C7"),
    },
    "Q3": {
        "R1_Dense": ("C55", "C71", "C57", "C58", "C60"),
        "R2_BM25": ("C70", "C2", "C55", "C9", "C11"),
        "R3_Hybrid": ("C55", "C70", "C71", "C56", "C57"),
    },
    "Q4": {
        "R1_Dense": ("C81", "C82", "C80", "C4", "C5"),
        "R2_BM25": ("C80", "C84", "C85", "C81", "C83"),
        "R3_Hybrid": ("C81", "C80", "C82", "C84", "C5"),
    },
    "Q5": {
        "R1_Dense": ("C93", "C94", "C95", "C96", "C97"),
        "R2_BM25": ("C91", "C90", "C92", "C6", "C10"),
        "R3_Hybrid": ("C91", "C93", "C90", "C94", "C92"),
    },
}


class DatasetValidationError(ValueError):
    """Raised when the retrieval evaluation dataset fails integrity checks."""


def validate_dataset(
    ground_truth: Dict[str, QuestionGroundTruth] = GROUND_TRUTH,
    retrieval_results: Dict[str, Dict[str, Tuple[str, ...]]] = RETRIEVAL_RESULTS,
    expected_top_k: int = 5,
) -> None:
    """
    Validate dataset completeness, ordering integrity, and duplicate absence.

    Checks performed:
    1. Ground truth and retrieval results contain the exact same question IDs.
    2. Each question has non-empty text and at least one unique relevant chunk.
    3. Every retriever is present for every question with exact `expected_top_k`
       ranked chunks and no duplicate chunk IDs within a ranked list.
    """
    if not ground_truth:
        raise DatasetValidationError("Ground truth dataset cannot be empty.")

    gt_keys = set(ground_truth.keys())
    ret_keys = set(retrieval_results.keys())
    if gt_keys != ret_keys:
        raise DatasetValidationError(
            f"Question ID mismatch between ground truth ({sorted(gt_keys)}) "
            f"and retrieval results ({sorted(ret_keys)})."
        )

    for qid, gt in ground_truth.items():
        if not gt.question_text.strip():
            raise DatasetValidationError(f"{qid}: question text is empty.")
        if not gt.relevant_chunks:
            raise DatasetValidationError(f"{qid}: relevant_chunks cannot be empty.")
        if len(set(gt.relevant_chunks)) != len(gt.relevant_chunks):
            raise DatasetValidationError(f"{qid}: duplicate chunk IDs in ground truth.")

        q_retrievers = retrieval_results[qid]
        if set(q_retrievers.keys()) != set(RETRIEVER_KEYS):
            raise DatasetValidationError(
                f"{qid}: expected retrievers {RETRIEVER_KEYS}, got {tuple(q_retrievers.keys())}."
            )

        for r_key, chunks in q_retrievers.items():
            if len(chunks) != expected_top_k:
                raise DatasetValidationError(
                    f"{qid} / {r_key}: expected {expected_top_k} chunks, got {len(chunks)}."
                )
            if len(set(chunks)) != len(chunks):
                raise DatasetValidationError(
                    f"{qid} / {r_key}: duplicate chunk IDs detected in {chunks}."
                )


def get_dataset() -> Tuple[Dict[str, QuestionGroundTruth], Dict[str, Dict[str, Tuple[str, ...]]]]:
    """Validate and return the ground-truth and retrieval-results mappings."""
    validate_dataset()
    return GROUND_TRUTH, RETRIEVAL_RESULTS

