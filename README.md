# PS 55 - Deccan Plateau Seed Certification Agency

**Comparing Three Retrievers by Hand: Hit Rate@k, Precision@k, Recall@k and MRR for a RAG system**

A manual, fully transparent evaluation of three retrieval strategies (dense, BM25 and hybrid) on a five-question
benchmark drawn from a seed-certification manual. Every metric is computed from first principles in Python; no
information-retrieval metric library is used, so each number can be traced back to a count.

---

## Results at a glance

| Retriever | Hit@1 | Hit@3 | Hit@5 | Mean P@3 | Mean R@3 | Mean P@5 | Mean R@5 | MRR |
|---|---|---|---|---|---|---|---|---|
| R1 Dense | 40.00% | 80.00% | 80.00% | 26.67% | 56.67% | 20.00% | 66.67% | 0.5667 |
| R2 BM25 | 80.00% | 80.00% | 100.00% | 46.67% | 73.33% | 32.00% | 93.33% | 0.8500 |
| **R3 Hybrid** | **100.00%** | **100.00%** | **100.00%** | **53.33%** | **93.33%** | **36.00%** | **100.00%** | **1.0000** |

**Recommended retriever: R3 Hybrid.** It is the only system with Recall@5 = 100.00% and MRR = 1.0000, i.e. the
generator always receives every ground-truth chunk and always sees one of them at rank 1. The benchmark has only
five questions, so the ranking is provisional; the report recommends re-validating on a 120-200 question set.

---

## Project structure

```
PS55_Deccan_Plateau_Seed_Certification/
├── dataset.py              # The benchmark: 5 questions, ground truth, top-5 rankings, validation
├── metrics.py              # Hit@k, Precision@k, Recall@k, RR, MRR + DataFrame builders
├── analysis.py             # Task 75.3 explanation, Task 75.4 (A-D), final recommendation
├── visualizations.py       # Five matplotlib comparison charts
├── main.py                 # Entry point: validates, computes, prints, exports CSVs and charts
├── streamlit_app.py        # Interactive dashboard (imports the modules above, never re-implements them)
├── requirements.txt
├── .streamlit/
│   └── config.toml         # Dashboard theme and server settings
├── tests/
│   ├── test_metrics.py     # 5 tests: dataset integrity, duplicate handling, exact values
│   └── test_streamlit_app.py  # 15 render tests: every page, control and CSV download
├── outputs/
│   ├── hit_rate_results.csv
│   ├── precision_recall_results.csv
│   ├── mrr_results.csv
│   ├── summary_comparison.csv
│   └── charts/01..05_*.png
├── screenshots/            # 23 genuine screenshots used in the report appendix
└── documentation/
    ├── Final_Project_Report.docx
    ├── Final_Project_Report.pdf
    ├── build_report.py     # Rebuilds the DOCX + PDF from live results
    └── report_assets.py    # Screenshot renderer (terminal, source, tables, PDF pages)
```

## Requirements

Python 3.9+ (developed and verified on Python 3.14) with the packages listed in `requirements.txt`:

```bash
python3 -m pip install -r requirements.txt
```

`pandas`, `numpy` and `matplotlib` are needed to run the evaluation; `python-docx`, `reportlab`, `pymupdf`,
`pygments` and `pillow` are only needed to rebuild the report and its screenshots; `pytest` is needed for the tests.
`streamlit` and `plotly` are only needed for the interactive dashboard.

## Usage

```bash
# 1. Run the automated tests (dataset integrity, formulas, exact aggregates)
python3 -m pytest tests -v

# 2. Run the full evaluation
python3 main.py

# 3. Rebuild the report (DOCX + PDF) and refresh the screenshots
python3 documentation/build_report.py

# 4. Launch the interactive dashboard (opens http://localhost:8501)
python3 -m streamlit run streamlit_app.py
```

`main.py` prints the dataset overview, every per-question table, all four Task 75.4 answers and the final
recommendation, then writes the four CSV files and the five charts.

## Interactive dashboard

`streamlit_app.py` is a presentation layer over the same verified modules: it imports `get_dataset()`,
`evaluate_all_retrievers()`, `build_result_tables()`, `get_task_75_4_interpretations()` and
`get_final_recommendation()`. No metric is recomputed by the UI and no result is hardcoded, so the
dashboard and `main.py` always agree.

| Page | What it shows |
|---|---|
| Overview | KPI cards, all eight metrics in one chart, summary table, CSV export |
| Dataset Explorer | Q1-Q5 with the ground truth and the three ranked top-5 lists (relevant chunks highlighted) |
| Hit Rate Analysis | Hit@1/3/5 bars, per-question hit matrix with switchable k, full detail table |
| Precision & Recall | P@3/P@5 and R@3/R@5 bars, precision-recall scatter, fraction-level table |
| MRR Analysis | MRR comparison against the 1.0000 optimum, RR matrix, per-question rank table |
| Retriever Comparison | Radar profile plus per-question bars for any metric, margins and question wins |
| Recommendation | Evidence table, live Section 11 recommendation, Task 75.4 (A-D), export |

```bash
python3 -m streamlit run streamlit_app.py
```

The app then serves at `http://localhost:8501`. Every page, control and CSV button is covered by
`tests/test_streamlit_app.py` (run the whole suite with `python3 -m pytest tests -q`).

> **Local environment note.** This folder name contains a colon (`:`), and `python -m venv` refuses to
> create an environment inside a path containing the `PATH` separator. Create the virtual environment
> elsewhere and point it at this folder, for example
> `python3.13 -m venv /tmp/ps55_venv && /tmp/ps55_venv/bin/python -m pip install -r requirements.txt`,
> then run `/tmp/ps55_venv/bin/python -m streamlit run streamlit_app.py`.

## Task coverage

| Task | Requirement | Where |
|---|---|---|
| 75.1 | Hit Rate@1, @3, @5 | `metrics.calculate_hit_rate`, Table 3/4, Figure 1 |
| 75.2 | Precision@3/5, Recall@3/5, detailed calculations for 5 questions x 3 retrievers, mean comparison table | `metrics.calculate_precision_at_k`, `calculate_recall_at_k`, Tables 5/6, Figures 2/3 |
| 75.3 | RR per question and retriever, MRR for R1/R2/R3, MRR vs Recall@5 | `metrics.calculate_reciprocal_rank`, `calculate_mrr`, Tables 7/8, Figure 4 |
| 75.4 | Four interpretation questions, dense-failure hypotheses, recall vs precision, test-set expansion | `analysis.get_task_75_4_interpretations` |

## Metrics used

| Metric | Formula |
|---|---|
| Hit@k | 1 if at least one relevant chunk is in the top-k list, else 0 |
| Hit Rate@k | `(1/N) * SUM_i Hit@k(i)` |
| Precision@k | `|Relevant AND Top-k| / k` |
| Recall@k | `|Relevant AND Top-k| / |Relevant|` |
| RR | `1 / rank of the first relevant chunk` (0 if absent) |
| MRR | `(1/N) * SUM_i RR_i` |

## Outputs

* `outputs/hit_rate_results.csv` - per-question Hit@1/3/5 (15 rows)
* `outputs/precision_recall_results.csv` - per-question counts plus Precision/Recall at k = 3, 5 (15 rows)
* `outputs/mrr_results.csv` - first relevant chunk, its rank, reciprocal rank (15 rows)
* `outputs/summary_comparison.csv` - mean comparison table (3 rows, 8 metrics)
* `outputs/charts/*.png` - five 300 dpi comparison charts
* `screenshots/*.png` - 23 screenshots of structure, source, terminal runs, tables, charts and the report
* `documentation/Final_Project_Report.pdf` - 40-page report with all calculations, formulas, tables, figures and captions

## Notes on methodology

* k is capped at 5 because the generator receives five chunks.
* Duplicate chunk IDs are removed before counting (unit-tested); this benchmark contains none, so no value changes.
* Precision@5 is structurally capped at 36.00% on this dataset because the mean of |Relevant|/5 is 0.36, which
  R3 Hybrid reaches exactly.
* The dense-retriever explanations in Task 75.4(B) are labelled as hypotheses: the dataset contains ranked chunk
  IDs only, not chunk text, embeddings or similarity scores.

## Deployment (manual)

The project is ready for Streamlit Community Cloud: `streamlit_app.py` sits at the project root,
`.streamlit/config.toml` carries the theme, and `requirements.txt` lists `streamlit` and `plotly`.
No secrets, database or external API is used - the app reads only the checked-in benchmark data.

### 1. Create the GitHub repository

```bash
cd PS55_Deccan_Plateau_Seed_Certification
git init                      # skip if the folder is already a repository
git add .
git commit -m "PS 55: RAG retriever evaluation with Streamlit dashboard"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

Never commit `.venv/`, `__pycache__/`, `.pytest_cache/` or `.streamlit/secrets.toml`; all four are
already covered by `.gitignore`.

### 2. Deploy on Streamlit Community Cloud

1. Open <https://share.streamlit.io>, sign in with GitHub and authorise access to the repository.
2. Choose **Create app -> Deploy a public app from GitHub**.
3. Fill in the form:
   * **Repository:** `<your-user>/<your-repo>`
   * **Branch:** `main`
   * **Main file path:** `streamlit_app.py` - or
     `PS55_Deccan_Plateau_Seed_Certification/streamlit_app.py` if the parent folder is the repository root.
4. Under **Advanced settings** choose Python **3.12** or **3.13**. No system packages are required.
5. Press **Deploy**. The first build installs `requirements.txt` and then starts the app.

No secrets need to be configured. If a build fails, confirm that `requirements.txt` sits in the same
directory as the configured main file path and that the versions resolve for the selected Python version.

## References

See Section 11 of `documentation/Final_Project_Report.pdf` (Manning et al., 2008; Robertson & Zaragoza, 2009;
Karpukhin et al., 2020; Cormack et al., 2009; Lewis et al., 2020; Thakur et al., 2021; Liu et al., 2024; ISTA, 2024).
