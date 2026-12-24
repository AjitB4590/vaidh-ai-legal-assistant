# Vaidh AI Legal Assistant — Phase 0 Environment Report

Generated: **2026-12-21** (IST)  
Workspace: `D:\Kanpur\Applied_AI_Student_Pack(5)`  
Project root: `D:\Kanpur\Applied_AI_Student_Pack(5)\vaidh`  
Original dataset root (read-only, untouched): `D:\Kanpur\Applied_AI_Student_Pack(5)\Applied_AI_Student_Pack`

---

## 1. System Hardware & Runtime

| Component | Detected Value | Notes |
| --- | --- | --- |
| **OS** | Windows 10/11 Build 26300 (AMD64, 64-bit) | Reported as `Windows-10-10.0.26300-SP0` by Python |
| **Python (default `python`)** | `3.10.0` (64-bit) at `C:\Users\AJIT\AppData\Local\Programs\Python\Python310\python.exe` | **Recommended** for ML/OCR wheel compatibility |
| **Python (secondary)** | `3.13.0` at `C:\Users\AJIT\AppData\Local\Programs\Python\Python313\python.exe` | `uv 0.9.26` is installed under Python 3.13 Scripts |
| **CPU** | 12th Gen Intel(R) Core(TM) i5-12450H | 12 logical processors |
| **GPU** | Intel(R) UHD Graphics (integrated only) | **No NVIDIA GPU / `nvidia-smi` not found** — use CPU-only PyTorch |
| **RAM** | **15.73 GB** total (`2.33 GB` free / 85% load at check time) | Close heavy apps before indexing/fine-tuning |
| **Disk `C:\`** | `162.32 GB` free / `401.65 GB` total | Sufficient for Python venv & Hugging Face caches |
| **Disk `D:\`** | `162.35 GB` free / `300.00 GB` total | Sufficient for project, models & artifacts |
| **Disk `E:\`** | `196.32 GB` free / `250.00 GB` total | Available if needed |
| **Git** | `C:\Program Files\Git\cmd\git.EXE` | Installed |
| **Env managers** | `uv` installed; `conda` / `poetry` not found | Use `python -m venv .venv` or `uv venv` |

---

## 2. Dataset & File Integrity Verification

All checks were run read-only against `Applied_AI_Student_Pack/`. **Zero original files were modified.**

| Check | Result | Details |
| --- | --- | --- |
| `file_manifest.json` | **PASS (132 / 132)** | 0 missing, 0 byte-size mismatches, 0 SHA-256 mismatches |
| `data/required_inputs.json` | **PASS (124 / 124 paths)** | All referenced PDF, corpus, meeting, eval & reference files exist |
| `data/clean_corpus/documents.jsonl` | **PASS** | `244` records, exactly `1,000,000` whitespace-separated words |
| `data/clean_corpus/splits.jsonl` | **PASS** | `244` rows (`201` train / `30` dev / `10` public_eval / `3` shared) |
| `data/evaluation/retrieval_queries.jsonl` | **PASS** | `10` rows (`Q01–Q10`) |
| `data/evaluation/retrieval_reference_passages.jsonl` | **PASS** | `10` rows (`Q01–Q10`) |
| `data/references/ocr_ground_truth.jsonl` | **PASS** | `2` rows (EN & HI controlled scans) |
| `data/references/claim_checks.jsonl` | **PASS** | `9` rows (`C01–C09`) |
| `data/meetings/meeting_manifest.jsonl` | **PASS** | `100` rows |
| `data/meetings/train.jsonl` | **PASS** | `80` meetings, `3,893` spans |
| `data/meetings/dev.jsonl` | **PASS** | `10` meetings, `316` spans |
| `data/meetings/public_eval.jsonl` | **PASS** | `10` meetings, `337` spans (includes `client_a_meeting.txt`) |
| Meeting span offset verification | **PASS** | `4,546` total spans verified, `0` bad offsets, `0` missing `source_file` |
| Hindi duplicate PDF check | **VERIFIED** | `statute_contract_source_hi.pdf` & `statute_contract_source_hi_duplicate.pdf` share SHA-256 `99F550C80981EDCD063BC82D2A4FCB434E3257A435ED76BDDA7CA1115752B74E` |
| Missing files | **NONE** | Every required dataset file is present and intact |

---

## 3. Python Libraries & External Tools Status

Checked against global `Python 3.10.0`:

### Already Installed (OK)
- PDF & Imaging: `pdfplumber==0.11.1`, `pypdfium2==5.7.0`, `pdfminer.six==20231228`, `pillow==10.3.0`, `PyPDF2==3.0.1`
- Data / Graph / ML utils: `numpy==1.26.4`, `pandas==2.3.3`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `networkx==3.4.2`, `matplotlib==3.10.8`, `psutil==7.2.2`, `tqdm==4.67.3`

### Missing Python Packages (Install in `.venv`)
- **UI:** `streamlit` (or `gradio`)
- **PDF (recommended addition):** `pymupdf` (`fitz`) — fast text extraction & page rendering
- **OCR:** `easyocr` (and/or `pytesseract`, `rapidocr_onnxruntime`), `opencv-python` (installed as a dependency of `easyocr`)
- **Retrieval:** `rank-bm25`, `faiss-cpu`, `rapidfuzz`
- **ML / Transformers (CPU-only):** `torch`, `transformers`, `sentence-transformers`, `accelerate`, `datasets` (optional: `peft` if using LoRA adapters)
- **Testing:** `pytest`

### Missing External CLI / System Tools
- **Tesseract OCR (`tesseract.exe`):** **NOT FOUND** in `PATH` or standard Windows locations (`Program Files`, `Program Files (x86)`, `%LOCALAPPDATA%\Programs`). Both English (`eng`) and Hindi (`hin`) traineddata are unavailable via Tesseract until installed.
- **Poppler (`pdftoppm`):** NOT FOUND in `PATH` — **not required** because `pypdfium2` (already installed) and `pymupdf` render PDF pages to images directly without Poppler.
- **Ghostscript (`gswin64c`):** NOT FOUND (not required).

---

## 4. Compatibility & Setup Notes

1. **Use a dedicated virtual environment (`.venv`) with Python 3.10** inside `vaidh/` so global packages (`tensorflow==2.17.0`, etc.) are not affected.
2. **CPU-only PyTorch:** Because this laptop has **Intel UHD Graphics only** (no NVIDIA GPU), install CPU-only `torch` first to avoid downloading a large unused CUDA wheel.
3. **Hindi + English OCR options:**
   - **Recommended (easiest):** `easyocr` (pure `pip` install inside `.venv`, supports both `'en'` and `'hi'` Devanagari).
   - **Faster CPU alternative:** Install **Tesseract OCR for Windows** (UB Mannheim build), select **Additional language data → Hindi (`hin`)** during install, add `C:\Program Files\Tesseract-OCR` to `PATH`, and use `pytesseract`.
4. **RAM awareness:** Only `2.33 GB` RAM was free during this check (85% load). Close unnecessary browser tabs/apps before running Dense indexing or transformer fine-tuning.
5. **Known PDF quirk (for Phase 1):** `statute_contract_source_hi.pdf` page 2 has a corrupted embedded text layer while its image is clean Hindi Devanagari; both controlled synthetic scan PDFs are image-only. Hindi + English OCR is therefore essential for Phase 1.

---

## 5. Project Folder Structure Created

```text
D:\Kanpur\Applied_AI_Student_Pack(5)\
├── Applied_AI_Student_Pack\        # Original dataset (UNMODIFIED)
└── vaidh\
    ├── src\                        # Core Python modules (__init__.py)
    ├── scripts\                    # Training, evaluation & benchmark scripts
    ├── data\
    │   ├── README.md               # Points to read-only original data
    │   └── curated\                # Student-created Task 3 relevance pairs
    ├── models\
    │   ├── reranker_config_a\      # Frozen reranker checkpoint A
    │   ├── reranker_config_b\      # Frozen reranker checkpoint B
    │   └── meeting_classifier\     # Fine-tuned 12-label meeting model
    ├── artifacts\
    │   ├── indexes\                # Sparse (BM25) & Dense (FAISS/numpy) indexes
    │   ├── graph\                  # Small NetworkX legal graph (10–15 docs)
    │   └── predictions\            # Saved predictions & intermediate outputs
    ├── logs\                       # Training & runtime diagnostic logs
    ├── evaluation\                 # Metric JSONs & tables (Tasks 1–5)
    ├── tests\                      # Verification & regression tests
    ├── reports\                    # Technical report (<= 2 pages)
    ├── .gitignore
    ├── requirements.txt
    └── ENVIRONMENT_REPORT.md
```
