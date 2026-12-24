# Vaidh — Demo Video Script (3–4 Minutes)

Follows the **exact 5 required highlight points** from the assignment PDF (p.12) while keeping a smooth pace (~**3 min 45 sec** total).

**Before recording:**
```powershell
cd D:\Kanpur\Applied_AI_Student_Pack(5)\vaidh
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\streamlit.exe run app.py
```
Open `http://localhost:8501`, make sure sidebar is set to **Client A (`matter-a`)** and **Reply `v1`**, and keep `statute_contract_source_hi_duplicate.pdf` handy if you want to show live duplicate upload.

---

### Intro — Dashboard (0:00 – 0:25)
- **Screen:** `Dashboard`
- **Action:** Point to KPIs (`244` records / `1,000,000` words / `5,845` chunks), pipeline summary table, and green checkpoint health table.
- **Say:** *"Hi, this is Vaidh, a local CPU-only AI legal assistant built for the IIT Kanpur Applied AI assignment. Everything runs offline with zero paid APIs, strict Client A/B isolation, two genuinely trained models, and 41 passing automated tests. Let me walk through the five key workflows."*

### 1. Document Processing & Source Behind an Extracted Result (0:25 – 1:10)
- **Screen:** `Document Management`
- **Action:**
  1. Select `statute-contract-source-hi@download-snapshot` → point to the orange **corruption warning** (`6.6%` illegal initial matras, `36.1%` detached viramas) and compare **Raw Native Text** (garbled) vs **Selected Text** (clean EasyOCR Hindi) beside the PNG page preview.
  2. Switch dropdown to `matter-a-petition@v1` → show the NER table (`INR 480,000`, `INR 80,000`, `12 February 2026`, `Aster Components`) and open **"Open source context for an entity"** for `INR 80,000`.
  3. *(Quick mention/optional live upload)* Point to `Aliases (Duplicates) = 1` on `statute_contract_source_hi.pdf` (SHA-256 `99f550c8…` matched `statute_contract_source_hi_duplicate.pdf`).
- **Say:** *"In Document Management, native PDF text runs first and a Unicode validity check switches to Hindi/English EasyOCR only when corrupted or image-only—here it automatically caught corrupted Devanagari on Hindi Contract Act page 2. Every extracted NER entity links directly back to its exact page and character offsets, and identical uploads are deduplicated by SHA-256. One honest limitation: on the synthetic Hindi scan, EasyOCR kept the negation `नहीं` but turned ASCII digits into Devanagari digits (`9.77%` CER)."*

### 2. Petition Research, Graph Evidence & Hybrid + Reranker Results (1:10 – 2:00)
- **Screen:** `Legal Search & RAG`
- **Action:**
  1. Pick **"Client A Petition (Auto Q10)"** → show the dynamically derived question from `matter-a-petition@v1` (`offsets 744:828`).
  2. Select **`Hybrid + Reranker A (hard neg ★)`**, check **`GraphRAG ON`**, click **Search Legal Library**.
  3. Show the **3–5 sentence cited answer** (supporting + limiting stance cues), expand **GraphRAG Examined Paths**, and open one ranked passage.
  4. Switch briefly to the **Evaluation Tables** tab → highlight `Q01–Q10` table (**Hybrid Doc MRR@5 `0.8250` → Reranker A `0.8833`**, Passage MRR@5 `0.5150 → 0.5500`, honest Passage Recall@5 drop `0.80 → 0.60`), GraphRAG OFF=ON (`Q06` answer changed), and **0 leakage violations**.
- **Say:** *"Next, in Legal Search, Vaidh reads Client A's petition and derives the research question automatically without hardcoding. Searching all 244 records and 5,845 chunks, our trained RankNet reranker (`Config A`, trained on 80 checked train-only pairs with hard negatives and zero leakage) boosts Doc MRR@5 from `0.8250` to `0.8833` and Passage MRR@5 from `0.5150` to `0.5500`—though honestly Passage Recall@5 dipped from `0.80` to `0.60`, which we report openly. With GraphRAG on, every link shows its verbatim source passage and obeys active metadata filters; for `Q09`, missing court/date metadata never hides the statute. Every sentence cites its passage, and out-of-domain queries abstain."*

### 3. Document Comparison, Claim Checking & Corrected Source (2:00 – 2:45)
- **Screen:** `Client Review`
- **Action:**
  1. Show `petition.pdf` vs `response_v1.pdf`: `INR 80,000` vs `INR 480,000`, petition `payment_date = missing` (not invoice/due date!), response `2026-03-28`.
  2. Open **Evidence · `amount_paid`** to show exact sentences & offsets labeled as party assertions.
  3. Highlight **`C03` (`response_v1` → `SUPPORTED`) vs `C04` (`response_v2` → `UNSUPPORTED`)**, plus `C07` (`wrong_matter_evidence_blocked`, Text Exposed = `Blocked`) and `100%` accuracy / `0%` FAR across `C01–C09`.
  4. In the **sidebar**, switch **Client A Active Reply Version** from **`v1` → `v2`** → show the table update to **`2026-03-30`** while petition date stays `missing` and the old `v1` citation banner still opens `2026-03-28`!
- **Say:** *"In Client Review, comparison values are extracted dynamically—never hardcoded or read from `review_example.json`. Both amounts are labeled as party assertions, not court findings, and the petition's missing receipt date stays `missing`. Our claim checker gets 9/9 with 0% false acceptance on `C01–C09`: crucially, for the exact same 28 March claim, `C03` citing `v1` is supported while `C04` citing `v2` flips to unsupported. Switching the active reply to `v2` updates the date to 30 March while keeping the old `v1` link alive with a newer-version notice."*

### 4. Client A Predicted Semantic Roles & Generated Meeting Minutes (2:45 – 3:15)
- **Screen:** `Meeting Assistant`
- **Action:**
  1. Show **Structured Client A Minutes** → point to the two green safeguard banners (`[M09]` owner/deadline = `"Not stated"`, `[M10–M11]` demand letter excluded from active tasks).
  2. Click **Predicted Semantic Roles** tab (show span IDs, speakers, confidence, offsets).
  3. Click **Baseline vs Fine-Tuned Metrics** tab → show the epoch chart and `0.0591 → 0.7701` macro-F1 jump (+`0.7110`).
- **Say:** *"For Meeting Assistant, we fine-tuned the top two layers and 12-label head of `all-MiniLM-L6-v2` on 80 train meetings, keeping Client A strictly in `public_eval`. Macro-F1 jumped from `0.0591` to `0.7701` across 337 spans; `FACT` was the weakest class at `0.48` F1 due to overlap with `DOCUMENT_STATUS`. Client A's minutes are generated strictly from predicted roles: `[M09]` stays unassigned with `Not stated` owner and deadline, and Meera's `[M10]` demand letter suggestion is kept out of active tasks because `[M11]` declines to authorize it."*

### 5. Client Separation & One Problem Handled by the App (3:15 – 3:50)
- **Screen:** `Performance & Diagnostics` + Sidebar switch to `Client B (matter-b)`
- **Action:**
  1. Switch sidebar **Active Client** to **`Client B — Malabar Trading (matter-b)`**.
  2. Click **`Meeting Assistant`** briefly → show red **`Access Denied`** card (Client B blocked from Client A's `public_eval` meeting!).
  3. Go to **`Performance & Diagnostics`** → click **"Run Live Scope Check for Current Client"** (shows `matter-b` consulted only `matter-b-note@v1` & `matter-b-response@v1`, **0 Client A leaks**!).
  4. Point to the **Before/After Benchmark** chart (`2,306.2 ms → 56.6 ms` uncached, `−97.5%`, warm `ScopedCache` `0.010 ms`, quality identical).
  5. Pick `corrupted_pdf` (or `missing_pdf`) in the **Interactive Failure Simulator** → click **Trigger Simulated Failure** to show structured JSON diagnostics.
- **Say:** *"Finally, switching to Client B immediately blocks Client A's meeting transcript, minutes, and files—even though Client A's meeting is in `public_eval`—and the live `INV-2026-017` check returns zero Client A secrets and a fresh cache miss. Keeping the engine and embeddings resident cut uncached `Q01–Q10` latency by 97.5%—from `2,306 ms` to `56.6 ms`—with identical quality. Triggering a corrupted PDF fails safely with a clear message and diagnostic trace instead of inventing output. All commands to reproduce and reset are in the README. Thanks for watching!"*
