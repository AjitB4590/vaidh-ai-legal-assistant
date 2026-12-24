# Vaidh — AI Legal Assistant

**Exploration Lab, IIT Kanpur · Applied AI Developer Assignment**  
Individual local CPU-only application for legal document ingestion, full-corpus search (BM25 / Dense / Hybrid), GraphRAG citation traversal, trained RankNet passage reranking, dynamic client comparison & claim checking, fine-tuned 12-label legal meeting semantic-role classification, and strict Client A/B isolation.

---

## 1. Architecture Overview

```text
vaidh/
├── app.py                        # Unified Streamlit UI (6 pages, persistent client & version selectors)
├── src/
│   ├── config.py                 # Central portable paths (read-only pack + writable vaidh/ dirs)
│   ├── ingestion.py              # PyMuPDF native extraction, Unicode/Devanagari corruption check, EasyOCR fallback
│   ├── ner.py                    # Dynamic EN/HI NER (PERSON, DATE, AMOUNT, LEGAL_REF) + negation spans
│   ├── registry.py               # SHA-256 duplicate alias detection, v1/v2 version chain, client guard
│   ├── chunking.py               # Paragraph-aware chunker (244 docs -> 5,845 offset-exact chunks)
│   ├── retrieval.py              # BM25Okapi + FAISS (all-MiniLM-L6-v2) + RRF Hybrid + metadata filters
│   ├── rag_answer.py             # Dynamic Q10 petition derivation + 3–5 sentence cited QA + abstention
│   ├── graphrag.py               # 12-doc NetworkX MultiDiGraph + offset-verified edges + filter-aware traversal
│   ├── reranker.py               # PairwiseMLPReranker (RankNet loss) + strict anti-leakage auditor
│   ├── comparison.py             # Dynamic payment comparison (no hardcoding / no review_example.json)
│   ├── claims.py                 # 7-gate content-aware claim checker (supported/unsupported/needs_review)
│   ├── meetings.py               # 12-label contextual meeting loader, macro-F1 scorer & Client A minutes
│   ├── isolation.py              # ScopedWorkspace, ScopedCache, validate_matter_id, safe_execute
│   ├── evaluation_task1.py       # Levenshtein CER, critical-token preservation & NER P/R/F1
│   └── evaluation_task2.py       # Fixed doc-level & passage-overlap Recall@5 / MRR@5
├── scripts/                      # Reproducible end-to-end phase scripts (run_phase1..7, build_reranker_dataset)
├── tests/                        # 41 automated pytest tests (Phases 1–8)
├── data/curated/                 # ner_eval_sample.json (45 gold entities) + reranker_pairs.jsonl (80 rows)
├── models/
│   ├── reranker_config_a/        # Frozen RankNet checkpoint A (hard negatives)
│   ├── reranker_config_b/        # Frozen RankNet checkpoint B (random negatives)
│   └── meeting_classifier/       # baseline/ (untrained 12-label head) + trained/ (Epoch 4 dev-selected)
├── artifacts/                    # Extracted pages, PNG previews, registry, chunks, indexes, graph, predictions
├── evaluation/                   # Saved metrics JSONs for Tasks 1–5 + leakage audit
├── logs/                         # Timestamped logs (phase1..phase7)
└── reports/                      # TECHNICAL_REPORT.md/.pdf (<=2 pp), DEMO_VIDEO_SCRIPT.md, HANDWRITTEN_ANSWERS_GUIDE.md
```

---

## 2. Software, Hardware & Data Placement

- **Tested Hardware:** Windows 10/11 (64-bit), 12th Gen Intel Core i5-12450H (12 logical CPUs), 15.73 GB RAM, Intel UHD Graphics (**CPU-only; no GPU, no paid APIs, no login**).
- **Python:** **3.10.0** (recommended for PyTorch/FAISS/EasyOCR wheel compatibility).
- **Data Placement:** Place the unmodified `Applied_AI_Student_Pack/` folder **adjacent** to `vaidh/`:
  ```text
  <workspace>/
  ├── Applied_AI_Student_Pack/    # Unmodified original dataset (read-only)
  └── vaidh/                      # This project
  ```

---

## 3. Installation & Setup (CPU-Only)

Run in PowerShell from `vaidh/`:

```powershell
# 1. Create & activate Python 3.10 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU-only PyTorch first (avoids large CUDA wheel)
python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

# 3. Install remaining dependencies
pip install -r requirements.txt
```

### One-Time Pretrained Model Downloads (Offline After First Download)
- **EasyOCR (`en`, `hi`):** ~150 MiB total, downloaded automatically to `%USERPROFILE%\.EasyOCR\model\` on first OCR run (~46 s).
- **`sentence-transformers/all-MiniLM-L6-v2`:** ~86.7 MiB, cached in `%USERPROFILE%\.cache\huggingface\hub\`. Used both for dense retrieval (Task 2), frozen reranker features (Task 3), and as the compact base transformer fine-tuned for meeting roles (Task 4.2).
- **Offline mode:** Once cached, set `$env:HF_HUB_OFFLINE = "1"` before running scripts or Streamlit so nothing contacts the internet.

---

## 4. Launch the Application (Streamlit UI)

```powershell
cd <workspace>\vaidh
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\streamlit.exe run app.py
```

Open **`http://localhost:8501`** in your browser.  
- **Reset Demo State:** Click **Reset Demo State** in the left sidebar (restores in-memory Client A active reply to `v1`, clears session uploads and `ScopedCache` without touching persisted files).

---

## 5. Reproducing All Pipelines, Models & Evaluations

All commands run from `vaidh/` using `.venv` (no GPU or paid API needed). Approximate CPU prep times recorded on i5-12450H are noted:

```powershell
$env:HF_HUB_OFFLINE = "1"

# Phase 1 (Task 1): Extract 4 required public PDF pages + 5 client PDFs, duplicate check, NER, chunk 244 docs (~2 min)
.\.venv\Scripts\python.exe scripts\run_phase1.py

# Phase 2 (Task 2.1): Build BM25 + FAISS indexes (5,845 chunks / 244 docs / 1M words), derive Q10, eval Q01–Q10 (~7.5 min)
.\.venv\Scripts\python.exe scripts\run_phase2.py

# Phase 3 (Task 2.2): Build 12-doc NetworkX graph, verify 44/44 edge offsets, compare Graph OFF vs ON (~0.3 s)
.\.venv\Scripts\python.exe scripts\run_phase3.py

# Phase 4 (Task 3): Build 80 curated train-only pairs + leakage audit (~30 s)
.\.venv\Scripts\python.exe scripts\build_reranker_dataset.py

# Phase 4 (Task 3): Tune on val MRR@5, retrain & freeze BOTH rerankers (Config A & B), eval Q01–Q10 (~3 min)
.\.venv\Scripts\python.exe scripts\run_phase4.py

# Phase 5 (Task 4.1): Dynamic Client A comparison (no review_example.json) + C01–C09 claim checks (~0.1 s)
.\.venv\Scripts\python.exe scripts\run_phase5.py

# Phase 6 (Task 4.2): Save baseline, fine-tune all-MiniLM-L6-v2 top-2 layers on 80 train meetings, eval 337 spans, Client A minutes (~12.6 min)
.\.venv\Scripts\python.exe scripts\run_phase6.py

# Phase 7 (Task 5): Isolation matrix, versioning check, before/after Q01–Q10 benchmark & 7 fault simulations (~27 s)
.\.venv\Scripts\python.exe scripts\run_phase7.py

# Run complete regression & Streamlit UI smoke test suite (41 tests, ~18 s)
.\.venv\Scripts\pytest.exe tests\ -v
```

### Loading Saved Checkpoints Directly
- **Frozen Rerankers (Config A & B):** `models/reranker_config_a/model.pt` (`hard_negative`), `models/reranker_config_b/model.pt` (`random_negative`), loaded via `src.reranker.load_reranker_checkpoint()`.
- **Meeting Semantic-Role Classifier:** `models/meeting_classifier/baseline/` (untrained 12-label head) and `models/meeting_classifier/trained/` (Epoch 4 dev-selected checkpoint), loaded via `AutoModelForSequenceClassification.from_pretrained(..., local_files_only=True)`.

---

## 6. Headline Verified Results

| Task | Metric | Result |
| --- | --- | --- |
| Task 1 (OCR) | EN / HI WS-normalized CER | **0.31%** (7/7 critical tokens) / **9.77%** (`नहीं` kept; digits read as Devanagari) |
| Task 1 (NER) | P / R / F1 (5 docs, 45 gold entities) | **0.9778 / 0.9778 / 0.9778** (TP=44, FP=1, FN=1) |
| Task 2.1 (Search) | Sparse / Dense / Hybrid (Q01–Q10) | Doc MRR@5: **0.7167 / 0.8500 / 0.8250** · Pas R@5: **0.80 / 0.60 / 0.80** |
| Task 2.2 (GraphRAG) | 12 docs, 36 nodes, 44 edges (`[Q09, Q01, Q06]`) | OFF = ON (`Doc 1.0/1.0`, `Pas 0.6667/0.4000`); `Q06` answer changed; 9 ambiguous links skipped |
| Task 3 (Reranker) | Hybrid → Config A (hard neg) / Config B (rand) | Doc MRR@5: **0.8250 → 0.8833 / 0.8833** · Pas MRR@5: **0.5150 → 0.5500 / 0.5250** *(Pas R@5: 0.80 → 0.60)* |
| Task 4.1 (Claims) | C01–C09 Accuracy / FAR | **100.0% (9/9)** / **0.0% (0/6)** · C03 `supported`, C04 `unsupported`, C07 blocked (0 leaks) |
| Task 4.2 (Meetings) | 12-class macro-F1 (`public_eval`, n=337) | **0.0591 → 0.7701 (+0.7110)** · micro acc **0.7626** · `[M09]` & `[M10–M11]` safeguards pass |
| Task 5 (Perf/Iso) | Isolation / Failures / Latency (Q01–Q10) | **9/9** iso · **7/7** safe failures · Mean **2,306.2 ms → 56.6 ms** (−97.5%, uncached) · **0.010 ms** warm cache |

---

## 7. Assumptions, Known Limitations & Disclosures

- **Assumptions:** Paths stay relative to `<workspace>/Applied_AI_Student_Pack/`. Client isolation uses matter-ID folder guards inside Python (`matter-a`, `matter-b`) without login/OS RBAC per assignment rules.
- **Known Limitations:**
  1. **Hindi OCR digit conversion:** EasyOCR rendered ASCII digits in `controlled-ocr-hi` as Devanagari digits (`2026` → `२O२६`, `4,80,000` → `४,८०,०००`), preserving `नहीं` but breaking exact ASCII numeric checks without digit normalization.
  2. **`Q10` ligature tokenization:** PyMuPDF extracted `"certiﬁcate"` (`U+FB01`), causing BM25's `[a-z0-9]+` tokenizer to miss `"certificate"` (left unpatched in frozen baseline for honesty).
  3. **Reranker Recall@5 tradeoff:** Config A improved Doc/Pas MRR@5 but lowered Passage Recall@5 (`0.80 → 0.60`) due to small training set (`80` rows / `32` pairs) without within-document wrong-paragraph hard negatives.
  4. **Meeting `FACT` role:** Weakest class (`F1 = 0.4839`), primarily confused with `DOCUMENT_STATUS` (`10` errors). Synthetic templates limit real-world generalization.
  5. **Rule-based claim checks:** Clean `9/9` on `C01–C09`, but unseen paraphrases fall back to `needs_review`; `supported` confirms party assertion only, never payment proof.
  6. **Hindi legal NER gap:** `statute_contract_source_hi.pdf` p.2 uses bare numbered sections without `धारा`, yielding `0` regex entities.
  7. **No unfinished core tasks:** All 5 assignment tasks and UI pages are implemented and passing tests (`41/41`). Optional future work: Devanagari-to-ASCII digit normalizer, NFKC ligature normalization in BM25, larger within-doc reranker dataset, and NLI cross-encoder for claims.
- **Reused Libraries:** PyMuPDF, pdfplumber, pypdfium2, Pillow, EasyOCR, rank-bm25, FAISS-CPU, PyTorch (CPU), Hugging Face Transformers, Sentence-Transformers (`all-MiniLM-L6-v2`), NetworkX, scikit-learn, RapidFuzz, NumPy, Pandas, psutil, Streamlit, pytest.
- **AI Assistance Disclosure:** This project was built with AI coding assistance (architecture scaffolding, boilerplate, debugging, test authoring, and documentation drafting). All datasets, model training runs, evaluation metrics, failure tests, and artifacts were executed and verified locally on the student's machine.
