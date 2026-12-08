"""
analysis.py
-----------
Academic interpretation, theoretical explanations, and final retriever
recommendation for Problem Statement 55: Deccan Plateau Seed Certification Agency.

Covers:
- Task 75.1: Definition of Hit Rate@k
- Task 75.3: What MRR rewards that Recall@5 does not
- Task 75.4 (A–D): Comprehensive, academically grounded answers
- Section 11: Final Retriever Recommendation based strictly on computed metrics
"""

from __future__ import annotations

from typing import Dict

import pandas as pd


HIT_RATE_DEFINITION = (
    "Hit Rate@k (also called Top-k Retrieval Success Rate) measures the fraction (or "
    "percentage) of test queries for which at least one ground-truth relevant chunk "
    "appears within the top k ranked results returned by a retriever. For an individual "
    "question, Hit@k is binary (1 if at least one relevant chunk is present in the top k, "
    "otherwise 0). Across N questions, Hit Rate@k = (Number of queries with a hit in top k) / N. "
    "It answers a practical RAG question: 'Did the retriever surface at least one useful "
    "starting chunk within the k-chunk window passed to the LLM?'"
)

MRR_VS_RECALL_EXPLANATION = (
    "Mean Reciprocal Rank (MRR) explicitly rewards **rank position (early placement)** of "
    "the very first relevant chunk, whereas Recall@5 is **order-blind (position-insensitive)** "
    "within the top-5 cutoff.\n\n"
    "Specifically:\n"
    "1. In Recall@5, placing a single relevant chunk at Rank 1 scores identically to placing "
    "it at Rank 5 (both yield Recall@5 = 1.0 when Total Relevant = 1). For example, on Q2, "
    "R1 Dense puts C40 at Rank 3 (Recall@5 = 1.00, RR = 0.3333) while R2 BM25 and R3 Hybrid "
    "put C40 at Rank 1 (Recall@5 = 1.00, RR = 1.0000). Similarly, on Q4, R2 BM25 retrieves C81 "
    "at Rank 4 (Recall@5 = 1.00, RR = 0.2500) whereas R1 Dense and R3 Hybrid retrieve C81 at "
    "Rank 1 (Recall@5 = 1.00, RR = 1.0000).\n"
    "2. MRR assigns steep, non-linear penalties as the first relevant result slips down the "
    "ranking (1.0 -> 0.5 -> 0.333 -> 0.25 -> 0.20). In RAG systems, higher ranking of key "
    "evidence reduces 'lost-in-the-middle' attention degradation in LLMs, supports smaller "
    "context windows (e.g., k=1 or k=3), and improves user-facing citation trust."
)


def get_task_75_4_interpretations(summary_df: pd.DataFrame) -> Dict[str, str]:
    """
    Generate structured academic answers for Task 75.4 (A, B, C, D) grounded
    in the calculated summary DataFrame.
    """
    r1 = summary_df.loc[summary_df["Retriever_Key"] == "R1_Dense"].iloc[0]
    r2 = summary_df.loc[summary_df["Retriever_Key"] == "R2_BM25"].iloc[0]
    r3 = summary_df.loc[summary_df["Retriever_Key"] == "R3_Hybrid"].iloc[0]

    part_a = (
        "### A. Which retriever is best overall? Is it best on every metric?\n\n"
        f"**Overall Winner: R3 Hybrid (Dense + BM25)**.\n\n"
        "Comparing all eight computed metrics across the 5-question benchmark:\n"
        f"- **Hit Rate@1**: R3 Hybrid ({r3['Hit_Rate@1_Pct']:.2f}%) > R2 BM25 ({r2['Hit_Rate@1_Pct']:.2f}%) > R1 Dense ({r1['Hit_Rate@1_Pct']:.2f}%)\n"
        f"- **Hit Rate@3**: R3 Hybrid ({r3['Hit_Rate@3_Pct']:.2f}%) > R2 BM25 ({r2['Hit_Rate@3_Pct']:.2f}%) = R1 Dense ({r1['Hit_Rate@3_Pct']:.2f}%)\n"
        f"- **Hit Rate@5**: R3 Hybrid ({r3['Hit_Rate@5_Pct']:.2f}%) = R2 BM25 ({r2['Hit_Rate@5_Pct']:.2f}%) > R1 Dense ({r1['Hit_Rate@5_Pct']:.2f}%)\n"
        f"- **Mean Precision@3**: R3 Hybrid ({r3['Mean_Precision@3_Pct']:.2f}%) > R2 BM25 ({r2['Mean_Precision@3_Pct']:.2f}%) > R1 Dense ({r1['Mean_Precision@3_Pct']:.2f}%)\n"
        f"- **Mean Recall@3**: R3 Hybrid ({r3['Mean_Recall@3_Pct']:.2f}%) > R2 BM25 ({r2['Mean_Recall@3_Pct']:.2f}%) > R1 Dense ({r1['Mean_Recall@3_Pct']:.2f}%)\n"
        f"- **Mean Precision@5**: R3 Hybrid ({r3['Mean_Precision@5_Pct']:.2f}%) > R2 BM25 ({r2['Mean_Precision@5_Pct']:.2f}%) > R1 Dense ({r1['Mean_Precision@5_Pct']:.2f}%)\n"
        f"- **Mean Recall@5**: R3 Hybrid ({r3['Mean_Recall@5_Pct']:.2f}%) > R2 BM25 ({r2['Mean_Recall@5_Pct']:.2f}%) > R1 Dense ({r1['Mean_Recall@5_Pct']:.2f}%)\n"
        f"- **Mean Reciprocal Rank (MRR)**: R3 Hybrid ({r3['MRR']:.4f}) > R2 BM25 ({r2['MRR']:.4f}) > R1 Dense ({r1['MRR']:.4f})\n\n"
        "**Is it best on every metric?**\n"
        "R3 Hybrid achieves the **highest mean score on 7 out of 8 metrics** and **ties with R2 BM25 "
        "at 100.00% on Hit Rate@5** (it is never outperformed by R1 Dense or R2 BM25 on any aggregate "
        "metric). Moreover, because the ground-truth counts are (2, 1, 3, 1, 2) for Q1–Q5, the "
        "theoretical upper bound for Mean Precision@5 is (2/5 + 1/5 + 3/5 + 1/5 + 2/5) / 5 = 36.00%, "
        "which R3 Hybrid achieves exactly. On a per-question level, R2 BM25 ties R3 Hybrid on Q1, Q2, "
        "and Q5, and R1 Dense ties R3 Hybrid on Q4, but only R3 Hybrid sustains top performance across "
        "all five queries simultaneously—demonstrating complementary fusion where Dense rescues Q4 "
        "(Rank 1 vs BM25's Rank 4) while BM25 rescues Q5 and helps surface C70 on Q3."
    )

    part_b = (
        "### B. R1 Dense finds nothing for Q5 and misses C70 for Q3. Why might a dense retriever fail here?\n\n"
        "*Methodological Note (Hypotheses vs. Proven Causes):* Because the provided dataset contains "
        "only chunk IDs and ranked lists—without raw chunk text, embedding vectors, cosine similarity "
        "scores, or model checkpoints—the explanations below are **well-grounded technical hypotheses** "
        "rather than directly measured internal diagnostics.\n\n"
        "**Proven Observations from the Dataset:**\n"
        "- On **Q5** ('procedure when a seed lot fails the purity test'), R1 Dense returns "
        "`[C93, C94, C95, C96, C97]`, missing both `C90` and `C91` completely (Recall@5 = 0, RR = 0).\n"
        "- On **Q3** ('How many field inspections are required for hybrid cotton?'), R1 Dense retrieves "
        "`C55` at Rank 1, but fills Ranks 2–5 with `[C71, C57, C58, C60]`, missing `C56` and `C70`.\n\n"
        "**Technical Hypotheses Explaining Dense Retrieval Failure:**\n"
        "1. **Semantic Similarity vs. Lexical Precision (Topic Confusion):** Dense embeddings map "
        "sentences to dense semantic neighborhoods. On Q5, neighboring chunks `C93–C97` likely belong "
        "to the same 'seed testing / lab rejection / germination failure / re-sampling' section as "
        "`C90–C91` and share high general semantic similarity ('seed lot', 'test', 'standards', "
        "'failure'), causing the embedding model to cluster topically adjacent but procedurally "
        "wrong chunks above `C90–C91`.\n"
        "2. **Exact Terminology and Domain-Specific Keywords:** Seed certification manuals rely heavily "
        "on exact statutory terms ('purity test', 'off-types', 'foundation-class', 'hybrid cotton', "
        "'isolation distance', 'seed lot'). General-purpose dense encoders often smooth over rare "
        "agricultural/regulatory phrases or confuse 'physical purity' vs. 'genetic purity' vs. "
        "'germination failure', whereas BM25 strictly anchors on exact term overlap and inverse "
        "document frequency (IDF).\n"
        "3. **Cross-Sectional Dependency and Chunking Limitations (Why C70 was missed on Q3):** "
        "Notice chunk numbering: `C55` and `C56` are adjacent, while `C70` sits 14 chunks away "
        "(likely a consolidated inspection schedule table, annexure, or cross-referenced rule). "
        "Dense retrieval appears to lock onto the local semantic neighborhood around `C55` (`C57, C58, C60`) "
        "and `C71` (adjacent to `C70`), missing `C70` if `C70` is formatted as a dense tabular rule "
        "or uses terse column headers ('Cotton – Hybrid | 4 inspections') with weak natural-language "
        "sentence structure.\n"
        "4. **Embedding Representation Bottleneck (Single-Vector Compression):** Compressing an entire "
        "chunk of regulatory conditions into a single fixed-dimensional vector dilutes specific numeric "
        "or procedural clauses.\n"
        "5. **Why Keyword (BM25) and Hybrid Perform Better:** BM25 matches exact lexical tokens "
        "('purity', 'fails', 'lot', 'cotton', 'inspections'), directly surfacing `C91, C90` at Ranks 1–2 "
        "on Q5 and `C70` at Rank 1 on Q3. Hybrid retrieval (R3) fuses dense semantic matching (strong on "
        "paraphrased queries like Q4 where BM25 put `C81` at Rank 4) with BM25's exact lexical anchoring "
        "(strong on Q1, Q3, Q5), recovering all relevant chunks."
    )

    part_c = (
        "### C. The generator receives the top 5 chunks. Why does Recall@5 matter more than Precision@5 here, and when does Precision become important?\n\n"
        "**Why Recall@5 Matters More When Passing Top-5 Chunks to the Generator:**\n"
        "1. **Preventing Unrecoverable Information Loss:** An LLM generator can only synthesize accurate "
        "answers from facts present in its prompt context. If a required chunk is missing from the top-5 "
        "window (low Recall@5), the generator faces an information deficit—leading either to incomplete "
        "answers (e.g., on Q3, R1 Dense misses `C56` and `C70`, retrieving only 1/3 of the required "
        "inspection rules) or dangerous hallucinations (inventing purity-failure procedures on Q5 where "
        "R1 Dense has 0% Recall@5).\n"
        "2. **Ceiling Effect on Precision@5 with Few Relevant Chunks:** In focused regulatory QA, most "
        "questions only have 1–3 relevant chunks (here 1, 2, or 3). Consequently, even a **perfect** "
        "top-5 retriever achieves Precision@5 of only 20% on Q2/Q4 and 40% on Q1/Q5. Penalizing a "
        "retriever for low Precision@5 when k=5 exceeds |Relevant| is misleading; Recall@5 directly "
        "verifies whether all necessary regulatory clauses reached the generator.\n"
        "3. **Modern LLM Noise Filtering:** Within a small window of 5 chunks, capable LLMs can usually "
        "ignore 2–4 topically adjacent distractor chunks as long as the true evidence is somewhere in "
        "the context.\n\n"
        "**When Precision@k Becomes Critical:**\n"
        "1. **Tight Token Budgets, Latency, and Cost:** If chunks are long (e.g., 800–1,500 tokens each) "
        "or deployed on edge/mobile devices for field inspectors with strict context limits, irrelevant "
        "chunks waste tokens, increase latency, and inflate inference cost.\n"
        "2. **Contradictory or Near-Miss Distractors (Hallucination & Confusion Risk):** In seed "
        "certification, retrieving 4 chunks about *different crops* or *certified vs. foundation seed* "
        "alongside 1 true chunk increases the risk that the generator blends numbers across classes "
        "(e.g., mixing foundation paddy off-type limits with certified paddy limits).\n"
        "3. **Smaller Context Windows / 'Lost in the Middle' Effects:** When k increases (e.g., top-20) "
        "or smaller open-weight LLMs are used, low precision dilutes attention and degrades answer "
        "faithfulness."
    )

    part_d = (
        "### D. Why five questions are not enough to choose a retriever, and recommended test-set design\n\n"
        "**Why 5 Questions Are Statistically and Operationally Insufficient:**\n"
        "1. **High Variance and Coarse Discretization:** With N = 5, a single question changes Hit Rate "
        "by **20 percentage points** and Recall@5 by up to **20 percentage points**. Observed differences "
        "between R2 BM25 (93.33% Recall@5) and R3 Hybrid (100.00% Recall@5) hinge on a single chunk "
        "(`C56` in Q3) on a single question—far too small for statistical significance (confidence "
        "intervals span ±30–40%).\n"
        "2. **Lack of Query Diversity:** Five questions cannot represent the full linguistic and "
        "structural complexity of a seed certification standards manual.\n"
        "3. **Narrow Crop & Certification-Class Coverage:** The current set touches only 4 crops "
        "(maize, paddy, cotton, soybean) and a fraction of seed classes (breeder, foundation, certified, "
        "truthfully labelled) and operational workflows (isolation, off-types, inspections, germination, "
        "lot failure).\n"
        "4. **Limited Multi-Hop and Edge-Case Representation:** Only Q3 requires synthesizing 3 chunks "
        "across distant sections (`C55, C56, C70`); there are no negative/unanswerable queries, "
        "synonym-heavy colloquial inspector queries, or ambiguous multi-crop queries.\n\n"
        "**Recommended Evaluation Dataset Size and Composition:**\n"
        "- **Recommended Total Size:** **120 to 200 carefully expert-labelled questions** (minimum 100), "
        "partitioned into a **Validation/Development Split (~40%, e.g., 60 questions)** for tuning "
        "hybrid fusion weights (alpha/RRF) and chunk sizes, and a held-out **Test Split (~60%, e.g., "
        "90–140 questions)** for final unbiased retriever selection and paired significance testing "
        "(e.g., paired bootstrap or Wilcoxon signed-rank test).\n"
        "- **Stratified Composition Across Dimensions:**\n"
        "  1. *Crop & Commodity Coverage (25–30%):* Cereals (maize, paddy, wheat, sorghum), pulses, "
        "oilseeds (soybean, groundnut), fibre crops (hybrid cotton), and vegetables.\n"
        "  2. *Certification Classes & Standards (20%):* Breeder, Foundation (Stage I/II), Certified, "
        "including field standards (isolation distance, off-types, volunteer plants) and seed standards "
        "(germination, physical/genetic purity, moisture, inert matter).\n"
        "  3. *Query Type & Lexical vs. Semantic Balance (25%):* Exact-match statutory lookups, "
        "paraphrased/semantic inspector questions (colloquial phrasing without exact manual terms), "
        "short keyword queries, and long multi-clause scenario queries.\n"
        "  4. *Multi-Chunk & Cross-Section Synthesis (15%):* Questions requiring 2–5 chunks spanning "
        "crop chapters, general certification procedures, and annexure tables.\n"
        "  5. *Edge Cases & Adversarial Queries (10–15%):* Numerical boundary conditions, unit "
        "conversions, cross-crop disambiguation traps, and out-of-scope/unanswerable questions."
    )

    return {"A": part_a, "B": part_b, "C": part_c, "D": part_d}


def get_final_recommendation(summary_df: pd.DataFrame) -> str:
    """
    Generate the Section 11 Final Retriever Recommendation strictly grounded in
    computed metrics.
    """
    r1 = summary_df.loc[summary_df["Retriever_Key"] == "R1_Dense"].iloc[0]
    r2 = summary_df.loc[summary_df["Retriever_Key"] == "R2_BM25"].iloc[0]
    r3 = summary_df.loc[summary_df["Retriever_Key"] == "R3_Hybrid"].iloc[0]

    return (
        "### Final Retriever Recommendation\n\n"
        f"**Recommended Retriever:** **R3 Hybrid (Dense + BM25)**\n\n"
        "**Evidence-Based Justification Across All Metrics:**\n"
        f"- **Complete Top-5 Evidence Coverage:** R3 Hybrid achieved **100.00% Recall@5** and "
        f"**100.00% Hit Rate@5**, compared to R2 BM25 ({r2['Mean_Recall@5_Pct']:.2f}% Recall@5, "
        f"{r2['Hit_Rate@5_Pct']:.2f}% Hit@5) and R1 Dense ({r1['Mean_Recall@5_Pct']:.2f}% Recall@5, "
        f"{r1['Hit_Rate@5_Pct']:.2f}% Hit@5). For a RAG assistant advising field inspectors on "
        "regulatory compliance, retrieving 100% of ground-truth chunks within the generator's "
        "top-5 context prevents missed certification rules.\n"
        f"- **Optimal Rank-1 Precision and Ranking Quality:** R3 Hybrid achieved **100.00% Hit Rate@1** "
        f"and a perfect **MRR of {r3['MRR']:.4f}**, meaning the very first chunk shown to the LLM "
        f"was always relevant. By contrast, R2 BM25 scored **MRR = {r2['MRR']:.4f}** (4th-rank delay "
        f"on Q4) and R1 Dense scored **MRR = {r1['MRR']:.4f}** (missed Q5 entirely and ranked Q1/Q2 "
        "relevant chunks at Ranks 2 and 3).\n"
        f"- **Highest Top-k Precision and Early Recall:** R3 Hybrid led in Mean Precision@3 "
        f"({r3['Mean_Precision@3_Pct']:.2f}%), Mean Recall@3 ({r3['Mean_Recall@3_Pct']:.2f}%), "
        f"and achieved the theoretical ceiling on Mean Precision@5 ({r3['Mean_Precision@5_Pct']:.2f}%).\n\n"
        "**Operational Trade-Offs to Consider:**\n"
        "- *System Complexity & Latency:* Hybrid retrieval requires maintaining two indices (vector "
        "database + inverted BM25 index) and executing score normalization / fusion (e.g., Reciprocal "
        "Rank Fusion or weighted linear combination), increasing infrastructure complexity and query "
        "latency slightly compared to standalone BM25.\n"
        "- *Weight Tuning Sensitivity:* Fusion weights between dense and sparse signals must be tuned "
        "on a validation set so lexical precision does not get drowned out on regulatory IDs or vice versa.\n\n"
        "**Dataset Limitation Caveat:**\n"
        "Because this evaluation is based on only **5 test questions**, the superiority of R3 Hybrid "
        "is provisional rather than statistically conclusive. Before production rollout at the Deccan "
        "Plateau Seed Certification Agency, R3 Hybrid should be validated against an expanded "
        "100–200 question benchmark covering diverse crops, seed classes, and adversarial edge cases."
    )
