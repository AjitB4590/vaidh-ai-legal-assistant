"""Build the <=2-page PDF Technical Report and a clean, verified submission ZIP.

Strictly excludes:
- `.venv`, `__pycache__`, `.pytest_cache`, `*.pyc`, `.env`, `*.key`, OS junk
- Original `Applied_AI_Student_Pack/` (never modified or duplicated into ZIP)
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_MD = PROJECT_ROOT / "reports" / "TECHNICAL_REPORT.md"
REPORT_PDF = PROJECT_ROOT / "reports" / "Vaidh_Technical_Report.pdf"
ZIP_OUT = PROJECT_ROOT.parent / "vaidh_submission.zip"

EXCLUDE_DIRS = {".venv", "venv", "env", "__pycache__", ".pytest_cache", ".git", ".streamlit"}
EXCLUDE_EXTS = {".pyc", ".pyo", ".tmp", ".key"}
EXCLUDE_FILES = {".env", "Thumbs.db", ".DS_Store"}


def _md_to_html(text: str) -> str:
    lines = text.splitlines()
    out = []
    in_ul = False
    in_ol = False
    in_tbl = False

    def close_all() -> None:
        nonlocal in_ul, in_ol, in_tbl
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False
        if in_tbl:
            out.append("</tbody></table>")
            in_tbl = False

    def inline(s: str) -> str:
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", s)
        return s

    for line in lines:
        st = line.strip()
        if not st:
            close_all()
            continue
        if st == "---":
            close_all()
            out.append("<hr/>")
            continue
        if st.startswith("|"):
            cells = [c.strip() for c in st.strip("|").split("|")]
            if all(re.fullmatch(r"[:\-]+", c) for c in cells):
                continue
            if not in_tbl:
                close_all()
                hdr = "".join(f"<th>{inline(c)}</th>" for c in cells)
                out.append(f"<table><thead><tr>{hdr}</tr></thead><tbody>")
                in_tbl = True
            else:
                row = "".join(f"<td>{inline(c)}</td>" for c in cells)
                out.append(f"<tr>{row}</tr>")
            continue
        if st.startswith("# "):
            close_all()
            out.append(f"<h1>{inline(st[2:])}</h1>")
        elif st.startswith("## "):
            close_all()
            out.append(f"<h2>{inline(st[3:])}</h2>")
        elif st.startswith("- "):
            if not in_ul:
                close_all()
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline(st[2:])}</li>")
        elif re.match(r"^\d+\.\s+", st):
            if not in_ol:
                close_all()
                out.append("<ol>")
                in_ol = True
            body = re.sub(r"^\d+\.\s+", "", st)
            out.append(f"<li>{inline(body)}</li>")
        else:
            close_all()
            out.append(f"<p>{inline(st)}</p>")
    close_all()
    return "\n".join(out)


def build_technical_report_pdf() -> int:
    md_text = REPORT_MD.read_text(encoding="utf-8")
    # Note: replace Devanagari word with romanized gloss inside PDF so built-in Helvetica never drops glyphs
    md_safe = md_text.replace("`नहीं`", "*nahin* (not)").replace("`२O२६`", "2O26 (Devanagari digits)").replace("`certiﬁcate`", "certificate (fi-ligature)")
    # Strip trailing standalone '---' if any so Story doesn't draw an orphan thick bar
    html = _md_to_html(md_safe)
    css = """
    body { font-family: Helvetica, Arial, sans-serif; font-size: 7.7pt; line-height: 1.28; color: #1f2937; }
    h1 { font-size: 13.5pt; color: #7f1d1d; margin: 0 0 3pt 0; border-bottom: 1.5pt solid #7f1d1d; padding-bottom: 2pt; }
    h2 { font-size: 9.2pt; color: #7f1d1d; margin: 6pt 0 2.5pt 0; border-bottom: 0.6pt solid #e5e7eb; padding-bottom: 1pt; }
    p { margin: 2pt 0 3.5pt 0; }
    ul, ol { margin: 2pt 0 3.5pt 13pt; padding: 0; }
    li { margin-bottom: 2pt; }
    hr { border: none; border-top: 0.5pt solid #d1d5db; margin: 3pt 0; }
    code { font-family: Courier, monospace; font-size: 6.7pt; background-color: #f3f4f6; }
    table { width: 100%; border-collapse: collapse; margin: 2.5pt 0 4pt 0; font-size: 6.6pt; }
    th { background-color: #7f1d1d; color: #ffffff; text-align: left; padding: 2pt 3pt; border: 0.4pt solid #7f1d1d; }
    td { padding: 1.8pt 3pt; border: 0.4pt solid #d1d5db; vertical-align: top; }
    """
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (28, 24, -28, -24)
    story = pymupdf.Story(html=html, user_css=css)
    writer = pymupdf.DocumentWriter(str(REPORT_PDF))
    more = True
    pages = 0
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
        pages += 1
    writer.close()
    assert pages <= 2, f"Technical report MUST be <= 2 pages, got {pages}!"
    print(f"PDF Report built: {REPORT_PDF} ({pages} pages, {REPORT_PDF.stat().st_size:,} bytes)")
    return pages


def build_submission_zip() -> None:
    if ZIP_OUT.exists():
        ZIP_OUT.unlink()
    added = 0
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fpath in sorted(PROJECT_ROOT.rglob("*")):
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(PROJECT_ROOT)
            if any(part in EXCLUDE_DIRS for part in rel.parts):
                continue
            if rel.suffix.lower() in EXCLUDE_EXTS or rel.name in EXCLUDE_FILES:
                continue
            zf.write(fpath, arcname=f"vaidh/{rel.as_posix()}")
            added += 1

    # Verify ZIP integrity & check mandatory deliverables inside
    required_inside = [
        "vaidh/app.py",
        "vaidh/README.md",
        "vaidh/requirements.txt",
        "vaidh/reports/Vaidh_Technical_Report.pdf",
        "vaidh/reports/TECHNICAL_REPORT.md",
        "vaidh/reports/DEMO_VIDEO_SCRIPT.md",
        "vaidh/reports/HANDWRITTEN_ANSWERS_GUIDE.md",
        "vaidh/data/curated/reranker_pairs.jsonl",
        "vaidh/data/curated/ner_eval_sample.json",
        "vaidh/models/reranker_config_a/model.pt",
        "vaidh/models/reranker_config_b/model.pt",
        "vaidh/models/meeting_classifier/baseline/config.json",
        "vaidh/models/meeting_classifier/trained/config.json",
        "vaidh/artifacts/registry.json",
        "vaidh/artifacts/chunks.jsonl",
        "vaidh/artifacts/indexes/bm25_index.pkl",
        "vaidh/artifacts/indexes/dense_faiss.index",
        "vaidh/artifacts/graph/legal_graph.json",
        "vaidh/evaluation/task1_metrics.json",
        "vaidh/evaluation/task2_metrics.json",
        "vaidh/evaluation/task3_graphrag_metrics.json",
        "vaidh/evaluation/task4_reranker_metrics.json",
        "vaidh/evaluation/task4_leakage_audit.json",
        "vaidh/evaluation/task5_phase5_metrics.json",
        "vaidh/evaluation/task6_meeting_metrics.json",
        "vaidh/evaluation/task7_dependability_metrics.json",
        "vaidh/logs/phase1_ingestion.log",
        "vaidh/logs/phase2_retrieval.log",
        "vaidh/logs/phase3_graphrag.log",
        "vaidh/logs/phase4_reranker.log",
        "vaidh/logs/phase5_comparison_claims.log",
        "vaidh/logs/phase6_meetings.log",
        "vaidh/logs/phase7_dependability.log",
    ]
    with zipfile.ZipFile(ZIP_OUT, "r") as zf:
        bad_member = zf.testzip()
        assert bad_member is None, f"ZIP CRC failure on: {bad_member}"
        names = set(zf.namelist())
        missing = [r for r in required_inside if r not in names]
        assert not missing, f"Missing mandatory files in ZIP: {missing}"
        has_venv = any("/.venv/" in n or n.startswith("vaidh/.venv/") for n in names)
        assert not has_venv, ".venv must NOT be in ZIP!"

    print(
        f"Submission ZIP verified: {ZIP_OUT} "
        f"({added} files, {ZIP_OUT.stat().st_size / (1024*1024):.2f} MiB, CRC OK, 0 missing mandatory files)"
    )


if __name__ == "__main__":
    build_technical_report_pdf()
    build_submission_zip()
