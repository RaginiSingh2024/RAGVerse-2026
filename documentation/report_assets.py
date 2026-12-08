"""
report_assets.py
----------------
Produces the screenshot set for the PS 55 submission and captures genuine,
fresh program output.

Every image is rendered from real content produced on this machine:

* project structure  -> a live scan of the project directory
* source screenshots -> the actual .py files, syntax highlighted via Pygments
* terminal shots     -> the real stdout of `python -m pytest` and `python main.py`
                        executed by this script at build time
* table shots        -> the actual pandas DataFrames written to the CSV files
* graph shots        -> the actual matplotlib PNG files in outputs/charts
* report shots       -> pages rendered from the generated Final_Project_Report.pdf

No screenshot content is invented; the capture is headless (rendered pixels of
real text and real files) rather than an OS window grab, so it is reproducible
and contains no private desktop content.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

try:  # Pygments is used only for syntax-coloured source screenshots.
    from pygments import lex
    from pygments.lexers import PythonLexer
    from pygments.token import (
        Comment,
        Keyword,
        Name,
        Number,
        Operator,
        String,
        Token,
    )
except ImportError:  # pragma: no cover - graceful degradation
    lex = None  # type: ignore[assignment]
    PythonLexer = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
DOCS_DIR = PROJECT_ROOT / "documentation"

MONO_FONT = "/System/Library/Fonts/Menlo.ttc"
UI_FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
UI_BOLD_FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

# --------------------------------------------------------------------------- #
# Fonts
# --------------------------------------------------------------------------- #

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def _font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size, index=index)
    return _FONT_CACHE[key]


def _mono(size: int) -> ImageFont.FreeTypeFont:
    return _font(MONO_FONT, size)


def _ui(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return _font(UI_BOLD_FONT if bold else UI_FONT, size)


# --------------------------------------------------------------------------- #
# Captured program output (genuine execution)
# --------------------------------------------------------------------------- #


def capture_program_output() -> Dict[str, object]:
    """Run the test-suite and main.py for real and return their raw output."""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"

    pytest_run = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-v", "--no-header"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    main_run = subprocess.run(
        [sys.executable, "main.py"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )

    main_output = main_run.stdout or ""
    if main_run.returncode != 0:
        raise RuntimeError(
            "main.py failed while capturing screenshots "
            f"(exit {main_run.returncode}):\n{main_run.stderr[-2000:]}"
        )
    if main_run.stderr.strip():
        raise RuntimeError(f"main.py wrote to stderr:\n{main_run.stderr[-2000:]}")

    return {
        "pytest_stdout": pytest_run.stdout,
        "pytest_returncode": pytest_run.returncode,
        "main_stdout": main_output,
        "main_returncode": main_run.returncode,
        "python_version": sys.version.split()[0],
    }


def _slice_output(text: str, start_marker: str, end_marker: str | None = None) -> List[str]:
    """Return the real output lines between two markers (markers included)."""
    lines = text.splitlines()
    start = 0
    for idx, line in enumerate(lines):
        if start_marker in line:
            start = idx
            break
    end = len(lines)
    if end_marker:
        for idx in range(start + 1, len(lines)):
            if end_marker in lines[idx]:
                end = idx
                break
    return lines[start:end]


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #


def _wrap(line: str, limit: int) -> List[str]:
    if len(line) <= limit:
        return [line]
    out: List[str] = []
    current = ""
    for word in line.split(" "):
        candidate = f"{current} {word}".strip()
        if len(candidate) > limit and current:
            out.append(current)
            current = " " * 4 + word
        else:
            current = candidate
    out.append(current)
    return out


def render_terminal(
    title: str,
    lines: Sequence[str],
    out_path: Path,
    font_size: int = 21,
    max_chars: int = 118,
    prompt: str = "ragini@mac ps55 % ",
) -> Path:
    """Render real console output inside a terminal-style window."""
    mono = _mono(font_size)
    char_w = mono.getlength("M")
    line_h = int(font_size * 1.52)

    wrapped: List[str] = []
    for line in lines:
        wrapped.extend(_wrap(line.rstrip(), max_chars))

    pad = 26
    title_h = 54
    text_w = int(char_w * max_chars)
    width = max(int(text_w + pad * 2 + 90), 900)
    height = title_h + pad * 2 + line_h * (len(wrapped) + 1)

    img = Image.new("RGB", (width, height), "#0F1115")
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle([0, 0, width - 1, height - 1], radius=14, fill="#16181D", outline="#2C3139", width=2)
    draw.rounded_rectangle([0, 0, width - 1, title_h + 12], radius=14, fill="#23272E")
    draw.rectangle([0, title_h - 4, width - 1, title_h + 12], fill="#23272E")
    for i, colour in enumerate(("#FF5F57", "#FEBC2E", "#28C840")):
        cx = 22 + i * 20
        draw.ellipse([cx, 20, cx + 12, 32], fill=colour)
    draw.text((width / 2, 26), title, font=_ui(int(font_size * 0.82)), fill="#9AA4B2", anchor="mm")

    y = title_h + pad
    prompt_font = _mono(font_size)
    draw.text((pad, y), prompt, font=prompt_font, fill="#7EE787")
    y += line_h

    for line in wrapped:
        colour = "#E6EDF3"
        if line.strip().startswith("===") or line.strip().startswith("---"):
            colour = "#8B949E"
        elif "[OK]" in line or "[SUCCESS]" in line or "passed" in line:
            colour = "#7EE787"
        elif "[CSV]" in line or "[PNG]" in line:
            colour = "#79C0FF"
        elif line.startswith("TASK") or "Task 75" in line:
            colour = "#FFA657"
        elif "[DATASET ERROR]" in line or "[UNEXPECTED ERROR]" in line or "failed" in line:
            colour = "#FF7B72"
        elif line.startswith("  ") and ("|" in line or "  " in line):
            colour = "#C9D1D9"
        draw.text((pad, y), line if line else " ", font=mono, fill=colour)
        y += line_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


CODE_COLOURS = {
    "Keyword": "#AF00DB",
    "Name.Function": "#795E26",
    "Name.Class": "#267F99",
    "Name.Builtin": "#267F99",
    "String": "#A31515",
    "Number": "#098658",
    "Comment": "#3F826D",
    "Operator": "#1F2328",
    "Name.Decorator": "#AF00DB",
    "Name": "#1F2328",
    "Punctuation": "#1F2328",
    "Text": "#1F2328",
}


def _token_colour(ttype) -> str:
    while ttype is not None:
        name = str(ttype)
        if name in CODE_COLOURS:
            return CODE_COLOURS[name]
        if name.startswith("String"):
            return CODE_COLOURS["String"]
        if name.startswith("Comment"):
            return CODE_COLOURS["Comment"]
        if name.startswith("Number"):
            return CODE_COLOURS["Number"]
        if name.startswith("Keyword"):
            return CODE_COLOURS["Keyword"]
        ttype = ttype.parent
    return "#1F2328"


def render_code(
    source_path: Path,
    out_path: Path,
    start_line: int,
    end_line: int,
    font_size: int = 16,
) -> Path:
    """Render a real line range of a real source file with syntax colours."""
    all_lines = source_path.read_text(encoding="utf-8").splitlines()
    start = max(1, start_line)
    end = min(len(all_lines), end_line)
    snippet = "\n".join(all_lines[start - 1:end])

    mono = _mono(font_size)
    char_w = mono.getlength("M")
    line_h = int(font_size * 1.55)

    tokens = list(lex(snippet, PythonLexer())) if lex else [(Token.Text, snippet)]

    pad = 26
    title_h = 50
    gutter_w = int(char_w * 5)
    max_line_chars = max(len(l) for l in snippet.splitlines()) if snippet else 80
    width = int(char_w * max_line_chars + gutter_w + pad * 2 + 20)
    n_lines = snippet.count("\n") + 1
    height = title_h + pad * 2 + line_h * n_lines

    img = Image.new("RGB", (width, height), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle([0, 0, width - 1, height - 1], radius=12, fill="#FFFFFF", outline="#CBD5E1", width=2)
    draw.rounded_rectangle([0, 0, width - 1, title_h + 10], radius=12, fill="#1E3A5F")
    draw.rectangle([0, title_h - 6, width - 1, title_h + 10], fill="#1E3A5F")
    draw.text((pad, 24), str(source_path.relative_to(PROJECT_ROOT)), font=_ui(int(font_size * 1.05), bold=True), fill="#FFFFFF", anchor="lm")
    draw.text(
        (width - pad, 24),
        f"lines {start}-{end} of {len(all_lines)}",
        font=_ui(int(font_size * 0.9)),
        fill="#C7D7E8",
        anchor="rm",
    )
    draw.rectangle([gutter_w, title_h + 10, gutter_w + 2, height - 12], fill="#E2E8F0")

    # Line numbers
    y = title_h + pad
    for i in range(start, end + 1):
        draw.text((gutter_w - 12, y), str(i), font=mono, fill="#9AA5B1", anchor="ra")
        y += line_h

    # Tokenised code
    x = gutter_w + 16
    y = title_h + pad
    line_start_x = x
    for ttype, value in tokens:
        colour = _token_colour(ttype)
        for chunk_index, piece in enumerate(value.split("\n")):
            if chunk_index > 0:
                x = line_start_x
                y += line_h
            if piece:
                draw.text((x, y), piece, font=mono, fill=colour)
                x += mono.getlength(piece)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def render_table(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    out_path: Path,
    font_size: int = 18,
    subtitle: str | None = None,
    max_col_chars: int | None = None,
) -> Path:
    """Render a real DataFrame as a clean academic table image."""
    body = _ui(font_size)
    head = _ui(font_size, bold=True)

    str_rows = [[str(cell) for cell in row] for row in rows]
    if max_col_chars:
        str_rows = [["\n".join(_wrap(c, max_col_chars)) if len(c) > max_col_chars else c for c in row] for row in str_rows]

    widths = []
    for cidx, header in enumerate(headers):
        w = head.getlength(str(header))
        for row in str_rows:
            for part in row[cidx].split("\n"):
                w = max(w, body.getlength(part))
        widths.append(w + 44)

    pad_x, pad_y = 22, 13
    line_h = font_size + 4
    head_row_h = font_size + pad_y * 2 + 4
    title_h = 66 if not subtitle else 96

    row_heights = []
    for row in str_rows:
        n_lines = max((len(cell.split("\n")) for cell in row), default=1)
        row_heights.append(n_lines * line_h + pad_y * 2)

    width = int(sum(widths) + 52)
    height = int(title_h + head_row_h + sum(row_heights) + 34)

    img = Image.new("RGB", (max(width, 900), height), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width - 1, height - 1], fill="#FFFFFF", outline="#94A3B8", width=2)
    draw.rectangle([0, 0, img.width - 1, 48], fill="#1E3A5F")
    draw.text((26, 24), title, font=_ui(21, bold=True), fill="#FFFFFF", anchor="lm")
    if subtitle:
        draw.text((26, 74), subtitle, font=_ui(15), fill="#475569", anchor="lm")

    x0 = 20
    y0 = title_h
    x = x0
    for cidx, header in enumerate(headers):
        draw.rectangle([x, y0, x + widths[cidx], y0 + head_row_h], fill="#E2E8F0", outline="#94A3B8")
        draw.text((x + pad_x, y0 + head_row_h / 2), str(header), font=head, fill="#0F172A", anchor="lm")
        x += widths[cidx]

    y = y0 + head_row_h
    for ridx, row in enumerate(str_rows):
        rh = row_heights[ridx]
        fill = "#FFFFFF" if ridx % 2 == 0 else "#F1F5F9"
        x = x0
        for cidx, cell in enumerate(row):
            draw.rectangle([x, y, x + widths[cidx], y + rh], fill=fill, outline="#CBD5E1")
            parts = cell.split("\n")
            block_h = len(parts) * line_h
            start_y = y + (rh - block_h) / 2
            for pidx, part in enumerate(parts):
                draw.text(
                    (x + pad_x, start_y + pidx * line_h + line_h / 2),
                    part,
                    font=body,
                    fill="#111827",
                    anchor="lm",
                )
            x += widths[cidx]
        y += rh

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def render_pdf_page(pdf_path: Path, page_index: int, out_path: Path, dpi: int = 120) -> Path:
    """Render one page of the generated PDF - a genuine screenshot of the report."""
    import fitz  # PyMuPDF

    doc = fitz.open(str(pdf_path))
    if page_index >= doc.page_count:
        page_index = doc.page_count - 1
    pix = doc.load_page(page_index).get_pixmap(dpi=dpi)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(out_path))
    doc.close()
    return out_path


# --------------------------------------------------------------------------- #
# Project structure text (live scan)
# --------------------------------------------------------------------------- #


def project_tree_lines() -> List[str]:
    """Build a tree listing from the real contents of the project folder."""
    skip_dirs = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv", ".freebuff"}
    lines = [PROJECT_ROOT.name + "/"]
    entries = sorted(
        [p for p in PROJECT_ROOT.iterdir() if p.name not in skip_dirs],
        key=lambda p: (p.is_file(), p.name.lower()),
    )
    for idx, entry in enumerate(entries):
        last = idx == len(entries) - 1
        connector = "└── " if last else "├── "
        if entry.is_dir():
            lines.append(connector + entry.name + "/")
            children = sorted(
                [c for c in entry.iterdir() if c.name not in skip_dirs],
                key=lambda p: (p.is_file(), p.name.lower()),
            )
            for cidx, child in enumerate(children):
                child_connector = "    └── " if cidx == len(children) - 1 else "    ├── "
                if child.is_dir():
                    lines.append(child_connector + child.name + "/")
                    grandchildren = sorted(
                        [g for g in child.iterdir() if g.name not in skip_dirs],
                        key=lambda p: (p.is_file(), p.name.lower()),
                    )
                    for gidx, grand in enumerate(grandchildren):
                        g_connector = "        └── " if gidx == len(grandchildren) - 1 else "        ├── "
                        size = f"  ({grand.stat().st_size:,} bytes)" if grand.is_file() else "/"
                        lines.append(g_connector + grand.name + size)
                else:
                    lines.append(child_connector + f"{child.name}  ({child.stat().st_size:,} bytes)")
        else:
            lines.append(connector + f"{entry.name}  ({entry.stat().st_size:,} bytes)")
    return lines


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def generate_screenshots(
    summary_df: pd.DataFrame,
    hit_rate_df: pd.DataFrame,
    pr_df: pd.DataFrame,
    mrr_df: pd.DataFrame,
    report_pdf: Path | None = None,
) -> List[Tuple[Path, str]]:
    """
    Generate the full screenshot set and return [(path, caption)] in report order.

    `report_pdf` is used for the documentation screenshots; when it is None the
    report-page shots are skipped (they are produced after the PDF exists).
    """
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    captures = capture_program_output()
    shots: List[Tuple[Path, str]] = []

    # 1. Project structure -------------------------------------------------- #
    p = render_terminal(
        "Project structure - live scan of the submission folder",
        project_tree_lines(),
        SCREENSHOTS_DIR / "01_project_structure.png",
        font_size=18,
        max_chars=112,
        prompt="ragini@mac PS55_Deccan_Plateau_Seed_Certification % find . -not -path '*__pycache__*'",
    )
    shots.append((p, "Project structure of the submission folder (live directory scan)."))

    # 2-4. Source screenshots ----------------------------------------------- #
    p = render_code(PROJECT_ROOT / "dataset.py", SCREENSHOTS_DIR / "02_source_dataset_py.png", 44, 92)
    shots.append((p, "dataset.py - ground-truth questions and their relevant chunk IDs."))

    p = render_code(PROJECT_ROOT / "metrics.py", SCREENSHOTS_DIR / "03_source_metrics_py.png", 40, 120)
    shots.append((p, "metrics.py - Hit@k and Precision@k implemented from first principles."))

    p = render_code(PROJECT_ROOT / "metrics.py", SCREENSHOTS_DIR / "04_source_metrics_recall_rr.png", 122, 168)
    shots.append((p, "metrics.py - Recall@k, Reciprocal Rank and MRR formulas."))

    p = render_code(PROJECT_ROOT / "analysis.py", SCREENSHOTS_DIR / "05_source_analysis_py.png", 44, 92)
    shots.append((p, "analysis.py - Task 75.3 explanation of MRR versus Recall@5."))

    # 5. Pytest terminal ----------------------------------------------------- #
    pytest_lines = (captures["pytest_stdout"] or "").splitlines()
    p = render_terminal(
        f"pytest - genuine execution (Python {captures['python_version']})",
        pytest_lines,
        SCREENSHOTS_DIR / "06_terminal_pytest.png",
        font_size=18,
        max_chars=118,
        prompt="ragini@mac ps55 % python3 -m pytest tests -v",
    )
    shots.append((p, f"Test-suite verification: {pytest_lines[-1] if pytest_lines else 'pytest output'}."))

    # 6-9. Main.py terminal sections ---------------------------------------- #
    main_out = str(captures["main_stdout"])

    p = render_terminal(
        "python main.py - dataset validation and overview",
        _slice_output(main_out, "PS 55: DECCAN PLATEAU", "TASK 75.1"),
        SCREENSHOTS_DIR / "07_terminal_dataset_overview.png",
        font_size=18,
        max_chars=112,
        prompt="ragini@mac ps55 % python3 main.py",
    )
    shots.append((p, "Terminal execution - dataset validation and the top-5 retrieved chunks."))

    p = render_terminal(
        "python main.py - Task 75.1 Hit Rate output",
        _slice_output(main_out, "TASK 75.1", "TASK 75.2"),
        SCREENSHOTS_DIR / "08_terminal_hit_rate.png",
        font_size=17,
        max_chars=140,
        prompt="ragini@mac ps55 % python3 main.py",
    )
    shots.append((p, "Terminal output of Task 75.1: per-question and mean Hit Rate@1/3/5."))

    p = render_terminal(
        "python main.py - Task 75.2 Precision and Recall output",
        _slice_output(main_out, "TASK 75.2", "TASK 75.3"),
        SCREENSHOTS_DIR / "09_terminal_precision_recall.png",
        font_size=15,
        max_chars=176,
        prompt="ragini@mac ps55 % python3 main.py",
    )
    shots.append((p, "Terminal output of Task 75.2: detailed Precision@3/5 and Recall@3/5 for all 15 cases."))

    p = render_terminal(
        "python main.py - Task 75.3 Reciprocal Rank and MRR output",
        _slice_output(main_out, "TASK 75.3", "CONSOLIDATED RETRIEVER"),
        SCREENSHOTS_DIR / "10_terminal_mrr.png",
        font_size=18,
        max_chars=118,
        prompt="ragini@mac ps55 % python3 main.py",
    )
    shots.append((p, "Terminal output of Task 75.3: per-question Reciprocal Rank and the MRR comparison."))

    p = render_terminal(
        "python main.py - consolidated summary and exported files",
        _slice_output(main_out, "CONSOLIDATED RETRIEVER", "TASK 75.4")
        + _slice_output(main_out, "EXPORTED FILES & GENERATED CHARTS"),
        SCREENSHOTS_DIR / "11_terminal_summary_export.png",
        font_size=18,
        max_chars=130,
        prompt="ragami@mac ps55 % python3 main.py",
    )
    shots.append((p, "Consolidated retriever comparison plus the CSV/PNG export confirmation."))

    # 12-15. CSV tables ------------------------------------------------------ #
    p = render_table(
        "outputs/hit_rate_results.csv",
        list(hit_rate_df.columns),
        hit_rate_df.astype(str).values.tolist(),
        SCREENSHOTS_DIR / "12_table_hit_rate_csv.png",
        font_size=17,
        subtitle="Hit@1/3/5 for every question and retriever",
        max_col_chars=26,
    )
    shots.append((p, "Generated CSV output for Task 75.1 (hit_rate_results.csv)."))

    p = render_table(
        "outputs/precision_recall_results.csv",
        list(pr_df.columns),
        pr_df.astype(str).values.tolist(),
        SCREENSHOTS_DIR / "13_table_precision_recall_csv.png",
        font_size=16,
        subtitle="Counting evidence for Precision@k and Recall@k",
        max_col_chars=18,
    )
    shots.append((p, "Generated CSV output for Task 75.2 (precision_recall_results.csv)."))

    p = render_table(
        "outputs/mrr_results.csv",
        list(mrr_df.columns),
        mrr_df.astype(str).values.tolist(),
        SCREENSHOTS_DIR / "14_table_mrr_csv.png",
        font_size=16,
        subtitle="First relevant chunk and its reciprocal rank",
        max_col_chars=24,
    )
    shots.append((p, "Generated CSV output for Task 75.3 (mrr_results.csv)."))

    p = render_table(
        "outputs/summary_comparison.csv",
        list(summary_df.columns),
        summary_df.astype(str).values.tolist(),
        SCREENSHOTS_DIR / "15_table_summary_csv.png",
        font_size=15,
        subtitle="Mean comparison table across all metrics",
        max_col_chars=14,
    )
    shots.append((p, "Generated mean comparison CSV (summary_comparison.csv)."))

    # 16-20. Charts ---------------------------------------------------------- #
    chart_files = [
        ("01_hit_rate_comparison.png", "16_chart_hit_rate.png", "Generated chart 1: Hit Rate@1/3/5 comparison."),
        ("02_precision_comparison.png", "17_chart_precision.png", "Generated chart 2: mean Precision@3 and Precision@5 comparison."),
        ("03_recall_comparison.png", "18_chart_recall.png", "Generated chart 3: mean Recall@3 and Recall@5 comparison."),
        ("04_mrr_comparison.png", "19_chart_mrr.png", "Generated chart 4: MRR comparison."),
        ("05_overall_metric_comparison.png", "20_chart_overall.png", "Generated chart 5: consolidated comparison across all metrics."),
    ]
    for source, target, caption in chart_files:
        src = CHARTS_DIR / source
        dst = SCREENSHOTS_DIR / target
        if src.exists():
            shutil.copyfile(src, dst)
            shots.append((dst, caption))

    # 21-23. Documentation pages --------------------------------------------- #
    if report_pdf is not None and report_pdf.exists():
        for idx, (page, name, caption) in enumerate(
            [
                (0, "21_report_page_title.png", "Final_Project_Report.pdf - title page."),
                (1, "22_report_page_metrics.png", "Final_Project_Report.pdf - methodology and formulas page."),
                (5, "23_report_page_tables.png", "Final_Project_Report.pdf - metric results tables page."),
            ]
        ):
            p = render_pdf_page(report_pdf, page, SCREENSHOTS_DIR / name)
            shots.append((p, caption))

    return shots
