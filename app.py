"""Vaidh AI Legal Assistant — Unified Local Streamlit UI (Phase 8).

Connects all Phase 1–7 modules, trained checkpoints, and artifacts under one interface:
1. Dashboard                — project overview, counts, model health, headline metrics
2. Document Management      — upload/process PDFs, native vs OCR, NER, duplicates, versions
3. Legal Search & RAG       — BM25 / Dense / Hybrid / Hybrid+Reranker, GraphRAG, cited answers
4. Client Review            — dynamic payment comparison, v1/v2 diff, claim checks C01–C09
5. Meeting Assistant        — Client A predicted roles, source-linked minutes, macro-F1 eval
6. Performance & Diagnostics— isolation matrix, before/after benchmarks, failure simulator, scaling

Strict guarantees:
- Reuses existing Phase 1–7 functions, checkpoints & artifacts (no duplicated pipelines).
- Enforces Client A / Client B isolation on every page, backend call, and ScopedCache key.
- Never modifies original assignment files or persisted evaluation artifacts.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import psutil
import streamlit as st
import torch
import numpy as np

# Ensure `src` is importable regardless of launch directory
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src import config
from src.claims import verify_claim
from src.comparison import compare_profiles, diff_response_versions, extract_payment_profile
from src.graphrag import graph_expand_and_rerank, load_graph
from src.ingestion import compute_file_sha256, extract_pdf_page
from src.isolation import ScopedCache, ScopedWorkspace, safe_execute, validate_matter_id
from src.ner import extract_entities, extract_negation_spans
from src.rag_answer import derive_question_from_petition, generate_cited_answer
from src.registry import DocumentRegistry
from src.reranker import build_pair_features, load_reranker_checkpoint
from src.retrieval import LegalSearchEngine

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Vaidh — AI Legal Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Read-only cached loaders (reuses Phase 1–7 artifacts without mutating them)
# ---------------------------------------------------------------------------
def _safe_load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _safe_load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


@st.cache_resource(show_spinner=False)
def load_static_artifacts() -> Dict[str, Any]:
    extracted = _safe_load_jsonl(config.EXTRACTED_DOCS_PATH)
    extracted_by_key = {
        (r["document_id"], r["version_id"], int(r["page"])): r for r in extracted
    }
    corpus_by_id = {
        r["document_id"]: r for r in _safe_load_jsonl(config.CORPUS_DOCUMENTS_PATH)
    }
    base_reg = DocumentRegistry.load(config.REGISTRY_PATH)
    graph, graph_meta = (load_graph(config.LEGAL_GRAPH_PATH) if config.LEGAL_GRAPH_PATH.exists() else (None, {}))
    return {
        "extracted": extracted,
        "extracted_by_key": extracted_by_key,
        "corpus_by_id": corpus_by_id,
        "base_registry_entries": base_reg.entries,
        "graph": graph,
        "graph_meta": graph_meta,
        "queries": _safe_load_jsonl(config.RETRIEVAL_QUERIES_PATH),
        "claim_checks_raw": _safe_load_jsonl(config.CLAIM_CHECKS_PATH),
        "task1_metrics": _safe_load_json(config.TASK1_METRICS_PATH),
        "task2_metrics": _safe_load_json(config.TASK2_METRICS_PATH),
        "task2_rankings": _safe_load_json(config.TASK2_RANKINGS_PATH),
        "task2_answers": _safe_load_json(config.TASK2_ANSWERS_PATH),
        "q10_derived": _safe_load_json(config.Q10_DERIVED_PATH),
        "task3_comp": _safe_load_json(config.GRAPHRAG_COMPARISON_PATH),
        "task3_metrics": _safe_load_json(config.GRAPHRAG_METRICS_PATH),
        "task4_metrics": _safe_load_json(config.RERANKER_METRICS_PATH),
        "task4_rankings": _safe_load_json(config.RERANKER_RANKINGS_PATH),
        "task4_leakage": _safe_load_json(config.RERANKER_LEAKAGE_AUDIT_PATH),
        "reranker_pairs": _safe_load_jsonl(config.RERANKER_PAIRS_PATH),
        "task5_comp": _safe_load_json(config.CLIENT_A_COMPARISON_PATH),
        "task5_claims": _safe_load_json(config.CLAIM_RESULTS_PATH),
        "task5_metrics": _safe_load_json(config.PHASE5_METRICS_PATH),
        "task6_metrics": _safe_load_json(config.PHASE6_METRICS_PATH),
        "task6_trained_preds": _safe_load_json(config.MEETING_TRAINED_PREDS_PATH),
        "task6_minutes": _safe_load_json(config.CLIENT_A_MINUTES_PATH),
        "task7_metrics": _safe_load_json(config.PHASE7_METRICS_PATH),
    }


@st.cache_resource(show_spinner="Loading full-corpus BM25 + FAISS search engine (offline CPU)...")
def load_search_engine() -> Optional[LegalSearchEngine]:
    try:
        return LegalSearchEngine.load(
            chunks_path=config.CHUNKS_PATH,
            bm25_path=config.BM25_INDEX_PATH,
            faiss_path=config.DENSE_INDEX_PATH,
            index_meta_path=config.INDEX_META_PATH,
            embeddings_path=config.DENSE_EMBEDDINGS_PATH,
            preload_encoder=False,
        )
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_rerankers() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, path in (
        ("config_a", config.RERANKER_A_DIR),
        ("config_b", config.RERANKER_B_DIR),
    ):
        try:
            if (path / "model.pt").exists():
                mdl, cfg = load_reranker_checkpoint(path)
                out[key] = {"model": mdl, "config": cfg, "error": None}
            else:
                out[key] = {"model": None, "config": {}, "error": f"Checkpoint missing: {path}"}
        except Exception as exc:
            out[key] = {"model": None, "config": {}, "error": str(exc)}
    return out


def _init_session(static: Dict[str, Any]) -> None:
    if "registry_entries" not in st.session_state:
        st.session_state["registry_entries"] = copy.deepcopy(static["base_registry_entries"])
    if "uploaded_pages" not in st.session_state:
        st.session_state["uploaded_pages"] = {}
    if "scoped_cache" not in st.session_state:
        st.session_state["scoped_cache"] = ScopedCache(max_entries=128)
    if "active_matter" not in st.session_state:
        st.session_state["active_matter"] = "matter-a"
    if "active_response_ver" not in st.session_state:
        st.session_state["active_response_ver"] = "v1"


def _get_live_registry() -> DocumentRegistry:
    reg = DocumentRegistry(st.session_state["registry_entries"])
    # Apply Client A selected active response version strictly in memory
    if any(e["document_id"] == "matter-a-response" and e["version_id"] == st.session_state["active_response_ver"] for e in reg.entries):
        reg.set_active_version("matter-a-response", st.session_state["active_response_ver"], matter_id="matter-a")
    return reg


def _get_workspace(static: Dict[str, Any], reg: DocumentRegistry) -> ScopedWorkspace:
    # Include any session-uploaded docs strictly inside memory
    all_extracted = list(static["extracted"]) + list(st.session_state["uploaded_pages"].values())
    client_a_txt = (config.PACK_ROOT / static["task6_minutes"]["source_file"]) if static["task6_minutes"] else None
    return ScopedWorkspace(
        registry=reg,
        extracted_docs=all_extracted,
        corpus_by_id=static["corpus_by_id"],
        client_a_minutes=static["task6_minutes"],
        client_a_transcript_path=client_a_txt,
        cache=st.session_state["scoped_cache"],
    )


def _format_source_badge(hit: Dict[str, Any]) -> str:
    did = hit.get("document_id", "unknown")
    s, e = hit.get("offset_start"), hit.get("offset_end")
    pages = hit.get("pdf_pages") or []
    pg_str = f" | PDF p.{','.join(str(p) for p in pages)}" if pages else " | supplied text"
    return f"`{did}` (`offsets {s}:{e}`{pg_str})"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
static = load_static_artifacts()
_init_session(static)

with st.sidebar:
    st.title("⚖️ Vaidh")
    st.caption("Applied AI Legal Assistant · IIT Kanpur")
    st.divider()

    active_matter = st.selectbox(
        "Active Client / Matter",
        options=["matter-a", "matter-b"],
        format_func=lambda m: "Client A — Aster Components (matter-a)" if m == "matter-a" else "Client B — Malabar Trading (matter-b)",
        key="active_matter",
    )

    if active_matter == "matter-a":
        active_ver = st.selectbox(
            "Client A Active Reply Version",
            options=["v1", "v2"],
            format_func=lambda v: "v1 — Original (28 Mar 2026)" if v == "v1" else "v2 — Corrected (30 Mar 2026)",
            key="active_response_ver",
        )
    else:
        st.info("Client B has one response (`response.pdf`, `v1`). Client A files, meetings & caches are blocked.")

    page = st.radio(
        "Navigation",
        options=[
            "Dashboard",
            "Document Management",
            "Legal Search & RAG",
            "Client Review",
            "Meeting Assistant",
            "Performance & Diagnostics",
        ],
    )

    st.divider()
    st.caption(f"**Scope:** `public_corpus` + `{active_matter}`")
    if active_matter == "matter-a":
        st.caption(f"**Active reply:** `matter-a-response@{st.session_state['active_response_ver']}`")
    rss_mib = psutil.Process().memory_info().rss / (1024 * 1024)
    st.caption(f"**Process RAM:** `{rss_mib:.1f} MiB`")

    if st.button("Reset Demo State", use_container_width=True):
        st.session_state["registry_entries"] = copy.deepcopy(static["base_registry_entries"])
        st.session_state["uploaded_pages"] = {}
        st.session_state["scoped_cache"] = ScopedCache(max_entries=128)
        st.session_state["active_response_ver"] = "v1"
        st.rerun()

reg = _get_live_registry()
ws = _get_workspace(static, reg)


# ---------------------------------------------------------------------------
# 1. DASHBOARD
# ---------------------------------------------------------------------------
def render_dashboard() -> None:
    st.header("Dashboard — Vaidh AI Legal Assistant")
    st.markdown(
        "Local, CPU-friendly legal assistant supporting document ingestion & OCR, full-corpus search "
        "(BM25 / Dense / Hybrid / GraphRAG / trained RankNet reranker), dynamic client comparison & "
        "claim verification, fine-tuned 12-label meeting role classification, and strict client isolation."
    )

    t1 = static["task1_metrics"] or {}
    t2 = static["task2_metrics"] or {}
    t4 = static["task4_metrics"] or {}
    t5 = static["task5_metrics"] or {}
    t6 = static["task6_metrics"] or {}
    t7 = static["task7_metrics"] or {}

    cov = t2.get("coverage", {"corpus_records": 0, "source_words": 0, "total_chunks": 0})
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Corpus Records", f"{cov['corpus_records']}")
    c2.metric("Corpus Words", f"{cov['source_words']:,}")
    c3.metric("Search Chunks", f"{cov['total_chunks']:,}")
    c4.metric("Accessible Docs", f"{len(ws.list_documents(active_matter))}")
    c5.metric("Cache Hits / Misses", f"{ws.cache.stats()['hits']} / {ws.cache.stats()['misses']}")

    st.subheader("Pipeline & Evaluation Summary (All Completed Phases)")
    summary_rows = [
        {
            "Phase / Task": "Phase 1 · Task 1 (OCR & NER)",
            "Status": "✅ Complete" if t1 else "⚠️ Missing",
            "Key Metric": (
                f"EN CER {t1['ocr_evaluation'][0]['cer_whitespace_normalized']['cer_percent']}% | "
                f"HI CER {t1['ocr_evaluation'][1]['cer_whitespace_normalized']['cer_percent']}% | "
                f"NER F1 {t1['ner_evaluation']['overall']['f1']:.4f}"
                if t1 else "—"
            ),
            "Notes": "Auto OCR fallback on scans & corrupted Hindi p.2; duplicate alias detected.",
        },
        {
            "Phase / Task": "Phase 2 · Task 2.1 (Search & RAG)",
            "Status": "✅ Complete" if t2 else "⚠️ Missing",
            "Key Metric": (
                f"Hybrid Doc R@5={t2['evaluation']['methods']['hybrid']['mean_document_recall_at_5']:.2f}, "
                f"MRR@5={t2['evaluation']['methods']['hybrid']['mean_document_mrr_at_5']:.4f} | "
                f"Pas R@5={t2['evaluation']['methods']['hybrid']['mean_passage_recall_at_5']:.2f}"
                if t2 else "—"
            ),
            "Notes": "244 docs / 1M words indexed; dynamic Q10; OOD abstention verified.",
        },
        {
            "Phase / Task": "Phase 3 · Task 2.2 (GraphRAG)",
            "Status": "✅ Complete" if static["task3_metrics"] else "⚠️ Missing",
            "Key Metric": (
                f"{static['task3_metrics']['graph_metadata']['selected_record_count']} docs, "
                f"{static['task3_metrics']['graph_metadata']['edge_count']} edges | OFF=ON (1.0/0.40)"
                if static["task3_metrics"] else "—"
            ),
            "Notes": "44/44 edge offsets verified; 9 ambiguous links safely skipped.",
        },
        {
            "Phase / Task": "Phase 4 · Task 3 (RankNet Reranker)",
            "Status": "✅ Complete" if t4 else "⚠️ Missing",
            "Key Metric": (
                f"Config A Doc MRR@5={t4['public_evaluation']['methods']['hybrid_plus_config_a_hard_neg']['mean_document_mrr_at_5']:.4f} "
                f"| Pas MRR@5={t4['public_evaluation']['methods']['hybrid_plus_config_a_hard_neg']['mean_passage_mrr_at_5']:.4f}"
                if t4 else "—"
            ),
            "Notes": "80 checked pairs (16 train families), 0 leakage violations, frozen .pt checkpoints.",
        },
        {
            "Phase / Task": "Phase 5 · Task 4.1 (Compare & Claims)",
            "Status": "✅ Complete" if t5 else "⚠️ Missing",
            "Key Metric": (
                f"C01–C09 Acc={t5['claim_verification_metrics']['accuracy_percent']:.1f}% | "
                f"FAR={t5['claim_verification_metrics']['false_acceptance_rate_percent']:.1f}%"
                if t5 else "—"
            ),
            "Notes": "Dynamic extraction (no review_example.json); C03/C04 flip; C07 blocked.",
        },
        {
            "Phase / Task": "Phase 6 · Task 4.2 (Meeting Model)",
            "Status": "✅ Complete" if t6 else "⚠️ Missing",
            "Key Metric": (
                f"Macro-F1 {t6['public_eval_comparison']['baseline_macro_f1']:.4f} → "
                f"{t6['public_eval_comparison']['trained_macro_f1']:.4f} (+{t6['public_eval_comparison']['macro_f1_delta']:.4f})"
                if t6 else "—"
            ),
            "Notes": "Fine-tuned all-MiniLM-L6-v2 top-2 layers on 80 train / 10 dev / 10 public_eval.",
        },
        {
            "Phase / Task": "Phase 7 · Task 5 (Dependability)",
            "Status": "✅ Complete" if t7 else "⚠️ Missing",
            "Key Metric": (
                f"Iso 9/9 | Mean latency {t7['performance_benchmark']['before_stateless_no_cache']['latency']['mean_ms']:.0f} → "
                f"{t7['performance_benchmark']['after_persistent_engine_no_query_cache']['latency']['mean_ms']:.1f} ms"
                if t7 else "—"
            ),
            "Notes": "7/7 safe failure simulations; warm ScopedCache 0.010 ms.",
        },
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.subheader("System & Checkpoint Health")
    health_items = [
        ("BM25 Sparse Index", config.BM25_INDEX_PATH),
        ("FAISS Dense Index", config.DENSE_INDEX_PATH),
        ("Dense Embeddings Matrix", config.DENSE_EMBEDDINGS_PATH),
        ("Legal Knowledge Graph", config.LEGAL_GRAPH_PATH),
        ("Reranker Config A (hard neg)", config.RERANKER_A_DIR / "model.pt"),
        ("Reranker Config B (random neg)", config.RERANKER_B_DIR / "model.pt"),
        ("Meeting Baseline Checkpoint", config.MEETING_BASELINE_CKPT_DIR / "config.json"),
        ("Meeting Trained Checkpoint", config.MEETING_TRAINED_CKPT_DIR / "config.json"),
    ]
    h_rows = [
        {
            "Component": name,
            "Path": str(p.relative_to(config.PROJECT_ROOT)),
            "Available": "✅ Yes" if p.exists() else "❌ Missing",
            "Size": f"{p.stat().st_size / (1024*1024):.2f} MiB" if p.exists() else "—",
        }
        for name, p in health_items
    ]
    st.dataframe(pd.DataFrame(h_rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 2. DOCUMENT MANAGEMENT (Task 1)
# ---------------------------------------------------------------------------
def render_documents() -> None:
    st.header(f"Document Management — `{active_matter}`")
    st.caption("Public law is shared; private client PDFs are strictly scoped to their owning matter.")

    accessible = ws.list_documents(active_matter)
    table_rows = [
        {
            "Document ID": e["document_id"],
            "Version": e["version_id"],
            "Scope": e["scope"],
            "Active?": "✅" if e["is_active"] else "—",
            "Newer Copy?": f"⚠️ {e['newer_version_id']}" if e.get("has_newer_version") else "No",
            "Method": e.get("extraction_method"),
            "Aliases (Duplicates)": len(e.get("aliases", [])),
            "Source File": e["source_file"],
        }
        for e in accessible
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # Document & Source Inspector
    st.subheader("Inspect Document, OCR Comparison & Entities")
    options = [f"{e['document_id']}@{e['version_id']}" for e in accessible]
    chosen = st.selectbox("Select accessible document version", options=options)
    sel_doc_id, sel_ver_id = chosen.split("@", 1)

    rec_res = safe_execute(
        "documents.inspect",
        lambda: ws.get_document_record(active_matter, sel_doc_id, version_id=sel_ver_id, page=1),
    )
    if not rec_res["ok"]:
        st.error(rec_res["error"]["user_message"])
        st.code(rec_res["error"]["diagnostic"])
    else:
        entry = rec_res["result"]["registry_entry"]
        page_num = entry["pages_processed"][0] if entry.get("pages_processed") else 1
        ext = ws.extracted_by_key.get((sel_doc_id, sel_ver_id, int(page_num)))

        if entry.get("has_newer_version"):
            st.warning(
                f"📌 Old citation notice: You are viewing **`{sel_doc_id}@{sel_ver_id}`**, "
                f"which remains preserved so old links work. A newer copy (**`{entry['newer_version_id']}`**) exists."
            )
        if entry.get("aliases"):
            st.info(f"Duplicate alias(es) linked by identical SHA-256: `{entry['aliases']}`")

        if ext is not None:
            col_img, col_txt = st.columns([1, 1.3])
            with col_img:
                st.markdown(f"**Visible Page (`p.{ext['page']}` of `{ext['total_pages']}`)**")
                img_rel = ext.get("page_image_path")
                if img_rel and (config.PROJECT_ROOT / img_rel).exists():
                    st.image(str(config.PROJECT_ROOT / img_rel), use_container_width=True)
                else:
                    st.caption("No preview image stored for this page.")
            with col_txt:
                st.markdown(
                    f"**Extraction Method:** `{ext['selected_method']}` · "
                    f"**SHA-256:** `{ext['file_sha256'][:16]}…` · "
                    f"**Negations:** `{len(ext.get('negation_spans', []))}`"
                )
                if ext["quality_check"].get("reasons"):
                    st.warning("Corruption/OCR fallback triggered: " + "; ".join(ext["quality_check"]["reasons"]))
                t_sel, t_nat = st.tabs(["Selected Text", "Native PDF Layer (raw)"])
                with t_sel:
                    st.text_area("Extracted Text", ext["selected_text"], height=260, key=f"sel_{chosen}")
                with t_nat:
                    st.text_area("Raw Native Text", ext["native_text"], height=260, key=f"nat_{chosen}")

            st.markdown("**Extracted NER Entities (with exact zero-based source offsets)**")
            ents = ext.get("entities", [])
            if ents:
                e_df = pd.DataFrame(
                    [
                        {
                            "Label": en["label"],
                            "Text": en["text"].replace("\n", " "),
                            "Offsets": f"{en['offset_start']}:{en['offset_end']}",
                            "Page": en["page"],
                            "Source": f"{en['document_id']}@{en['version_id']}",
                        }
                        for en in ents
                    ]
                )
                st.dataframe(e_df, use_container_width=True, hide_index=True)
                with st.expander("Open source context for an entity"):
                    ent_idx = st.selectbox(
                        "Pick entity",
                        options=list(range(len(ents))),
                        format_func=lambda i: f"[{ents[i]['label']}] {ents[i]['text'].replace(chr(10),' ')} ({ents[i]['offset_start']}:{ents[i]['offset_end']})",
                    )
                    en = ents[ent_idx]
                    s0 = max(0, en["offset_start"] - 90)
                    e0 = min(len(ext["selected_text"]), en["offset_end"] + 90)
                    st.code(ext["selected_text"][s0:e0])
            else:
                st.caption("No entities matched regex patterns on this page (see Task 1 Hindi limitation).")

    # Upload PDF (tests live duplicate SHA-256 detection or single-page extraction!)
    st.subheader("Upload PDF (Live Extraction & SHA-256 Duplicate Check)")
    up_col1, up_col2, up_col3 = st.columns([2, 1, 1])
    with up_col1:
        uploaded = st.file_uploader("Upload a PDF file (page 1 processed)", type=["pdf"])
    with up_col2:
        up_lang = st.selectbox("Language", ["en", "hi"], index=0)
    with up_col3:
        up_scope = st.selectbox("Assign Scope", [active_matter, "shared_public"])

    if uploaded is not None and st.button("Process Uploaded PDF"):
        def _process_upload():
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = Path(tmp.name)
            try:
                sha = compute_file_sha256(tmp_path)
                target_matter = None if up_scope == "shared_public" else up_scope
                existing = reg.find_by_sha256(sha, matter_id=target_matter)
                if existing is not None:
                    res = reg.register(
                        document_id=existing["document_id"],
                        version_id="dup",
                        source_file=f"uploaded/{uploaded.name}",
                        sha256_hex=sha,
                        scope=existing["scope"],
                        matter_id=target_matter,
                        language=up_lang,
                    )
                    return {"duplicate": True, "sha256": sha, "result": res}
                # Not a duplicate — run real native-first / OCR extraction on page 1
                doc_id = f"upload-{Path(uploaded.name).stem.lower().replace(' ', '-')}"
                ep = extract_pdf_page(
                    pdf_path=tmp_path,
                    source_file_rel=f"uploaded/{uploaded.name}",
                    page_number=1,
                    document_id=doc_id,
                    version_id="v1",
                    matter_id=target_matter,
                    scope="shared_public" if target_matter is None else "private_client",
                    language=up_lang,
                )
                ep.entities = extract_entities(ep.selected_text, document_id=doc_id, version_id="v1", matter_id=target_matter, page=1, source_file=f"uploaded/{uploaded.name}")
                ep.negation_spans = extract_negation_spans(ep.selected_text)
                st.session_state["uploaded_pages"][(doc_id, "v1", 1)] = ep.to_dict()
                reg_res = reg.register(
                    document_id=doc_id,
                    version_id="v1",
                    source_file=f"uploaded/{uploaded.name}",
                    sha256_hex=sha,
                    scope="shared_public" if target_matter is None else "private_client",
                    matter_id=target_matter,
                    language=up_lang,
                    pages_processed=[1],
                    text_sha256=ep.text_sha256,
                    extraction_method=ep.selected_method,
                )
                return {"duplicate": False, "sha256": sha, "extracted": ep.to_dict(), "result": reg_res}
            finally:
                tmp_path.unlink(missing_ok=True)

        with st.spinner("Checking SHA-256 & extracting text..."):
            out = safe_execute("upload.process_pdf", _process_upload)
        if not out["ok"]:
            st.error(out["error"]["user_message"])
            st.code(out["error"]["diagnostic"])
        elif out["result"]["duplicate"]:
            ent = out["result"]["result"]["entry"]
            st.warning(
                f"🔁 **Duplicate detected (`duplicate_of_existing`)!** `{uploaded.name}` has identical "
                f"SHA-256 (`{out['result']['sha256'][:16]}…`) to `{ent['source_file']}` "
                f"(`{ent['document_id']}`). Recorded as alias without re-extracting."
            )
        else:
            ep = out["result"]["extracted"]
            st.success(f"Extracted `{uploaded.name}` via **`{ep['selected_method']}`** ({len(ep['entities'])} entities).")
            st.text_area("Uploaded Extracted Text", ep["selected_text"], height=180)

    # Task 1 Evaluation Metrics Expander
    if static["task1_metrics"]:
        with st.expander("Task 1 Evaluation: OCR CER & NER Precision/Recall/F1"):
            t1 = static["task1_metrics"]
            ocr_rows = [
                {
                    "Scan": o["document_id"],
                    "Lang": o["language"],
                    "CER (exact LF)": f"{o['cer_exact_linebreaks']['cer_percent']}%",
                    "CER (WS-norm)": f"{o['cer_whitespace_normalized']['cer_percent']}%",
                    "Critical Tokens": f"{o['critical_token_preservation']['preserved_count']}/{o['critical_token_preservation']['total_critical_tokens']}",
                }
                for o in t1["ocr_evaluation"]
            ]
            st.dataframe(pd.DataFrame(ocr_rows), use_container_width=True, hide_index=True)
            ner_ov = t1["ner_evaluation"]["overall"]
            st.write(
                f"**NER Overall** ({t1['ner_evaluation']['sample_documents']} docs, {t1['ner_evaluation']['gold_entity_count']} gold entities): "
                f"Precision = `{ner_ov['precision']}` · Recall = `{ner_ov['recall']}` · F1 = `{ner_ov['f1']}`"
            )
            st.dataframe(pd.DataFrame([{"Class": k, **v} for k, v in t1["ner_evaluation"]["per_class"].items()]), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 3. LEGAL SEARCH & RAG (Task 2 + GraphRAG + Task 3 Reranker)
# ---------------------------------------------------------------------------
def render_search_rag() -> None:
    st.header("Legal Search, GraphRAG & Trained Reranker")
    engine = load_search_engine()
    rerankers = load_rerankers()

    if engine is None:
        st.error("Search engine indexes could not be loaded. Run Phase 1 & Phase 2 scripts first.")
        return

    cov = engine.coverage_summary
    st.caption(
        f"Public legal library coverage: **`{cov.get('corpus_records', 244)}` records / "
        f"`{cov.get('source_words', 1_000_000):,}` words / `{cov.get('total_chunks', 5845):,}` chunks** · "
        f"Private client files are never mixed into public-law results."
    )

    tab_search, tab_eval = st.tabs(["Interactive Search & QA", "Evaluation Tables (Tasks 2 & 3)"])

    with tab_search:
        mode = st.radio("Query Input Mode", ["Typed Question", "Client A Petition (Auto Q10)", "Saved Q01–Q10 Preset"], horizontal=True)

        default_court = None
        default_date_to = None
        default_doc_type = None
        query_text = ""

        if mode == "Typed Question":
            query_text = st.text_input("Enter your legal question", value="What limit does Section 74 place on compensation for a contractual penalty?")
        elif mode == "Client A Petition (Auto Q10)":
            if active_matter != "matter-a":
                st.error("Access denied: Client B cannot derive questions from Client A's private petition (`matter-a-petition`).")
                query_text = ""
            else:
                pet_rec = static["extracted_by_key"].get(("matter-a-petition", "v1", 1))
                if pet_rec:
                    derived = derive_question_from_petition(pet_rec, requesting_matter_id="matter-a")
                    query_text = derived["derived_question"]
                    st.info(f"**Derived dynamically from `matter-a-petition@v1` (offsets `{derived['source_offset_start']}:{derived['source_offset_end']}`):**\n\n{query_text}")
                    default_court = "Supreme Court of India"
        else:
            q_map = {q["query_id"]: q for q in static["queries"]}
            sel_q = st.selectbox("Pick supplied query", list(q_map.keys()))
            qs = q_map[sel_q]
            if qs.get("input_type") == "petition":
                query_text = (static["q10_derived"] or {}).get("derived_question", qs["question"])
            else:
                query_text = qs["question"]
            default_court = qs.get("court")
            default_date_to = qs.get("decision_date_to")
            default_doc_type = qs.get("document_type")
            st.write(f"**Query:** {query_text}")

        c_m, c_g, c_court, c_date, c_type = st.columns([1.4, 0.9, 1.3, 1.0, 1.1])
        with c_m:
            method_ui = st.selectbox(
                "Retrieval Method",
                [
                    "hybrid",
                    "sparse",
                    "dense",
                    "hybrid_reranker_a",
                    "hybrid_reranker_b",
                ],
                format_func=lambda x: {
                    "sparse": "Sparse (BM25Okapi)",
                    "dense": "Dense (all-MiniLM-L6-v2)",
                    "hybrid": "Hybrid (RRF, k=60)",
                    "hybrid_reranker_a": "Hybrid + Reranker A (hard neg ★)",
                    "hybrid_reranker_b": "Hybrid + Reranker B (random neg)",
                }[x],
            )
        with c_g:
            use_graph = st.checkbox("GraphRAG ON", value=False)
        with c_court:
            court_in = st.text_input("Court filter (blank=null)", value=default_court or "")
        with c_date:
            date_in = st.text_input("Date <= YYYY-MM-DD", value=default_date_to or "")
        with c_type:
            type_opts = ["(none)", "judgment", "statutory_extract"]
            idx_t = type_opts.index(default_doc_type) if default_doc_type in type_opts else 0
            type_in = st.selectbox("Document type", type_opts, index=idx_t)

        if st.button("Search Legal Library", type="primary", disabled=not bool(query_text.strip())):
            court_f = court_in.strip() or None
            date_f = date_in.strip() or None
            type_f = None if type_in == "(none)" else type_in

            def _run_search():
                base_method = "hybrid" if method_ui.startswith("hybrid") else method_ui
                search_res = engine.search(
                    query=query_text,
                    method=base_method,
                    top_k=20,
                    court=court_f,
                    decision_date_to=date_f,
                    document_type=type_f,
                    corpus_scope="public_corpus",
                    requesting_matter_id=active_matter,
                )
                hits = search_res["results"]
                graph_trace = None

                if use_graph and static["graph"] is not None:
                    g_out = graph_expand_and_rerank(
                        query=query_text,
                        base_hybrid_hits=hits,
                        graph=static["graph"],
                        court=court_f,
                        decision_date_to=date_f,
                        document_type=type_f,
                        corpus_scope="public_corpus",
                        top_k=20,
                    )
                    hits = g_out["results"]
                    graph_trace = g_out["graph_trace"]

                if method_ui in ("hybrid_reranker_a", "hybrid_reranker_b") and hits:
                    rk_key = "config_a" if method_ui == "hybrid_reranker_a" else "config_b"
                    rk_info = rerankers.get(rk_key, {})
                    if rk_info.get("model") is None:
                        raise FileNotFoundError(rk_info.get("error", f"Reranker {rk_key} unavailable"))
                    mdl = rk_info["model"]
                    q_vec = engine.encode_query(query_text)[0]
                    enc = engine._get_encoder()
                    p_vecs = enc.encode([h["text"] for h in hits], batch_size=20, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
                    feats = np.stack([build_pair_features(q_vec, p_vecs[i], query_text, hits[i]["text"]) for i in range(len(hits))]).astype(np.float32)
                    with torch.no_grad():
                        scores = mdl(torch.tensor(feats, dtype=torch.float32)).cpu().numpy()
                    reranked = []
                    for i, h in enumerate(hits):
                        item = dict(h)
                        item["base_rank"] = h["rank"]
                        item["reranker_score"] = round(float(scores[i]), 6)
                        item["score"] = round(float(scores[i]), 6)
                        reranked.append(item)
                    reranked.sort(key=lambda x: (-x["reranker_score"], x["base_rank"]))
                    for new_rk, item in enumerate(reranked, start=1):
                        item["rank"] = new_rk
                    hits = reranked

                ans = generate_cited_answer(query_text, hits)
                return {"search_res": search_res, "hits": hits, "answer": ans, "graph_trace": graph_trace}

            with st.spinner("Searching full 1M-word corpus..."):
                out = safe_execute("search.execute", _run_search)

            if not out["ok"]:
                st.error(out["error"]["user_message"])
                st.code(out["error"]["diagnostic"])
            else:
                res = out["result"]
                ans = res["answer"]
                fs = res["search_res"]["filter_stats"]
                st.caption(
                    f"Filter stats: **{fs['passed']}** / {fs['total_chunks']} chunks passed · "
                    f"excluded_after_date=`{fs['excluded_after_date']}` · "
                    f"excluded_missing_court=`{fs['excluded_missing_court']}` · "
                    f"missing_court_kept=`{fs['missing_court_kept']}`"
                )

                # Answer box
                st.subheader("Automatic Cited Answer")
                if ans["abstained"]:
                    st.warning(f"**Abstained (insufficient evidence):** {ans['answer_text']}\n\n_Reason: `{ans['abstention_reason']}`_")
                else:
                    st.success(ans["answer_text"])
                    st.caption(
                        f"Sentences: `{len(ans['sentences'])}` · Supporting cues: `{ans['has_supporting_evidence']}` · "
                        f"Limiting/opposing cues: `{ans['has_limiting_or_opposing_evidence']}`"
                    )
                    with st.expander("Open sentence-level citations"):
                        for s in ans["sentences"]:
                            st.markdown(f"- **[{s['citation_id']}]** *(stance: `{s['stance']}`)* — {s['text']}  \n  Source: {_format_source_badge(s)}")

                # GraphRAG trace
                if res["graph_trace"] is not None:
                    tr = res["graph_trace"]
                    with st.expander("GraphRAG Examined Paths & Filter Audit", expanded=True):
                        st.write(
                            f"Paths examined: **{tr.get('examined_path_count', 0)}** · "
                            f"Allowed: `{tr.get('allowed_path_count', 0)}` · "
                            f"Blocked by filter: `{tr.get('blocked_by_filter_count', 0)}` · "
                            f"Unsuccessful/ambiguous: `{tr.get('unsuccessful_attempt_count', 0)}` · "
                            f"Boosted chunks: `{tr.get('boosted_chunk_count', 0)}`"
                        )
                        if tr.get("examined_paths"):
                            p0 = tr["examined_paths"][0]
                            st.markdown(f"**Sample path:** `{' → '.join(p0['path_nodes'])}` (`allowed={p0['filter_allowed']}`, reason=`{p0['filter_block_reason']}`)")
                            st.code(p0["edge1_evidence"]["supporting_passage"][:400])
                        if tr.get("unsuccessful_attempts"):
                            st.caption(f"Unsuccessful attempt example: `{tr['unsuccessful_attempts'][0]}`")

                # Top ranked passages
                st.subheader("Top Ranked Passages (Top 5 of 20)")
                for h in res["hits"][:5]:
                    with st.expander(f"#{h['rank']} · {h.get('title') or h['document_id']} · score={h['score']}"):
                        st.markdown(f"Source: {_format_source_badge(h)} · Court: `{h.get('court')}` · Date: `{h.get('decision_date')}`")
                        if h.get("graph_reason"):
                            st.caption(f"Graph boost: `+{h.get('graph_boost')}` (`{h['graph_reason']}`)")
                        st.write(h["text"])

    with tab_eval:
        if static["task2_metrics"]:
            st.subheader("Task 2.1 — Sparse vs Dense vs Hybrid (`Q01–Q10`)")
            m2 = static["task2_metrics"]["evaluation"]["methods"]
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Method": k.upper(),
                            "Doc Recall@5": m2[k]["mean_document_recall_at_5"],
                            "Doc MRR@5": m2[k]["mean_document_mrr_at_5"],
                            "Passage Recall@5": m2[k]["mean_passage_recall_at_5"],
                            "Passage MRR@5": m2[k]["mean_passage_mrr_at_5"],
                        }
                        for k in ("sparse", "dense", "hybrid")
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        if static["task3_metrics"]:
            st.subheader("Task 2.2 — GraphRAG OFF vs ON (`[Q09, Q01, Q06]`)")
            st.dataframe(pd.DataFrame(static["task3_metrics"]["per_query_deltas"]), use_container_width=True, hide_index=True)

        if static["task4_metrics"]:
            st.subheader("Task 3 — Reranker Ablation (`Q01–Q10`, exact frozen top-20 Hybrid pool)")
            m4 = static["task4_metrics"]["public_evaluation"]["methods"]
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Method": k,
                            "Doc Recall@5": m4[k]["mean_document_recall_at_5"],
                            "Doc MRR@5": m4[k]["mean_document_mrr_at_5"],
                            "Passage Recall@5": m4[k]["mean_passage_recall_at_5"],
                            "Passage MRR@5": m4[k]["mean_passage_mrr_at_5"],
                        }
                        for k in ("hybrid_baseline", "hybrid_plus_config_a_hard_neg", "hybrid_plus_config_b_random_neg")
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(static["task4_metrics"]["validation_tuning"]["selection_reason"])
            with st.expander("Leakage Audit & Sample Checked Training Pairs"):
                st.json(static["task4_leakage"])
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Row": r["row_id"],
                                "Q": r["question_id"],
                                "Split": r["dataset_split"],
                                "Type": r["sample_type"],
                                "Label": r["label"],
                                "Doc ID": r["document_id"],
                                "Reason": r["reason"][:100],
                            }
                            for r in static["reranker_pairs"][:15]
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


# ---------------------------------------------------------------------------
# 4. CLIENT REVIEW (Task 4 Part 1)
# ---------------------------------------------------------------------------
def render_client_review() -> None:
    st.header(f"Client Evidence Review & Claim Checking — `{active_matter}`")

    if active_matter == "matter-b":
        st.info("Showing **Client B (Malabar Trading)** private records only. Client A's comparison and `C01–C09` claim cases are strictly blocked.")
        b_note = static["extracted_by_key"].get(("matter-b-note", "v1", 1))
        b_resp = static["extracted_by_key"].get(("matter-b-response", "v1", 1))
        if b_note and b_resp:
            p_b1 = extract_payment_profile(b_note, requesting_matter_id="matter-b")
            p_b2 = extract_payment_profile(b_resp, requesting_matter_id="matter-b")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Field": "amount_paid", "private_note.pdf": p_b1["amount_paid"]["value"], "response.pdf": p_b2["amount_paid"]["value"]},
                        {"Field": "payment_date", "private_note.pdf": p_b1["payment_date"]["value"] or "missing", "response.pdf": p_b2["payment_date"]["value"] or "missing"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("All values extracted dynamically from Client B PDFs only — zero Client A data exposed.")
        return

    # Client A dynamic comparison (NO review_example.json read!)
    sel_ver = st.session_state["active_response_ver"]
    pet_rec = static["extracted_by_key"][("matter-a-petition", "v1", 1)]
    r1_rec = static["extracted_by_key"][("matter-a-response", "v1", 1)]
    r2_rec = static["extracted_by_key"][("matter-a-response", "v2", 1)]
    active_resp_rec = r1_rec if sel_ver == "v1" else r2_rec

    pet_prof = extract_payment_profile(pet_rec, requesting_matter_id="matter-a")
    active_prof = extract_payment_profile(active_resp_rec, requesting_matter_id="matter-a")
    r1_prof = extract_payment_profile(r1_rec, requesting_matter_id="matter-a")
    r2_prof = extract_payment_profile(r2_rec, requesting_matter_id="matter-a")
    comp = compare_profiles(pet_prof, active_prof)
    rev_diff = diff_response_versions(r1_prof, r2_prof)

    st.subheader(f"Side-by-Side Comparison: `petition.pdf` vs `response_{sel_ver}.pdf`")
    st.caption(comp["disclaimer"])

    tbl = []
    for f in comp["fields"]:
        pv = f["petition"]["value"] if f["petition"]["value"] is not None else "missing"
        rv = f["response"]["value"] if f["response"]["value"] is not None else "missing"
        tbl.append(
            {
                "Field": f["field"],
                "Petition (petitioner_assertion)": str(pv),
                f"Response {sel_ver} (respondent_assertion)": str(rv),
                "Status": "⚠️ Conflict/Gap" if f["disagreement_flagged"] else "Aligned",
            }
        )
    st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)

    st.markdown("**Inspect Source Evidence for Each Field**")
    for f in comp["fields"]:
        with st.expander(f"Evidence · `{f['field']}`"):
            c1, c2 = st.columns(2)
            for col, side_label, ev_obj in (
                (c1, "Petition", f["petition"]["evidence"]),
                (c2, f"Response {sel_ver}", f["response"]["evidence"]),
            ):
                with col:
                    st.markdown(f"**{side_label}** — `{ev_obj['document_id']}@{ev_obj['version_id']}` p.{ev_obj['page']} (`{ev_obj['offset_start']}:{ev_obj['offset_end']}`)")
                    st.code(ev_obj["exact_text"])

    with st.expander("Revision Diff (`v1` → `v2`) & Old Citation Link Check"):
        st.write(f"Changed fields between `v1` and `v2`: **`{[c['field'] for c in rev_diff['changes']]}`**")
        for ch in rev_diff["changes"]:
            st.markdown(f"- `{ch['field']}`: **`{ch['v1_value']}`** → **`{ch['v2_value']}`**")
        old_v1 = reg.get_document("matter-a-response", version_id="v1", requesting_matter_id="matter-a")
        st.info(
            f"Old citation check: `matter-a-response@v1` still resolves to **`2026-03-28`** "
            f"(has_newer_version=`{old_v1['has_newer_version']}`, newer_version_id=`{old_v1['newer_version_id']}`)."
        )

    # Counterfactual C03 vs C04 + Full C01-C09 live claim checks
    st.subheader("Claim Verification (`C01–C09`) & Counterfactual Check (`C03` vs `C04`)")
    live_preds = [
        verify_claim(
            claim_id=row["claim_id"],
            matter_id=row["matter_id"],
            claim_text=row["claim"],
            cited_evidence=row["cited_evidence"],
            registry=reg,
            extracted_by_key=static["extracted_by_key"],
            corpus_by_id=static["corpus_by_id"],
        )
        for row in static["claim_checks_raw"]
    ]
    p_map = {p["claim_id"]: p for p in live_preds}
    c03, c04 = p_map["C03"], p_map["C04"]
    cf1, cf2 = st.columns(2)
    with cf1:
        st.success(f"**C03 (citing `response_v1`) → `{c03['decision'].upper()}`**\n\nClaim: _{c03['claim']}_\n\n{c03['reason']}")
    with cf2:
        st.error(f"**C04 (citing `response_v2`) → `{c04['decision'].upper()}`**\n\nClaim: _{c04['claim']}_\n\n{c04['reason']}")

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Claim ID": p["claim_id"],
                    "Decision": p["decision"],
                    "Code": p["reason_code"],
                    "Cited Source": f"{p['cited_document_id']}@{p['cited_version_id']}",
                    "Text Exposed?": "Yes" if p["cited_passage_exposed"] else "Blocked",
                    "Reason": p["reason"],
                }
                for p in live_preds
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    if static["task5_metrics"]:
        cm = static["task5_metrics"]["claim_verification_metrics"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{cm['accuracy_percent']:.1f}%", f"{cm['correct']}/{cm['total_claims']}")
        m2.metric("False Acceptance Rate", f"{cm['false_acceptance_rate_percent']:.1f}%", f"{cm['unsupported_wrongly_accepted']}/{cm['unsupported_total']}")
        m3.metric("Supported Accepted", f"{cm['supported_accepted']}/{cm['supported_total']}")
        m4.metric("Needs Review", f"{cm['decision_counts']['needs_review']}")


# ---------------------------------------------------------------------------
# 5. MEETING ASSISTANT (Task 4 Part 2)
# ---------------------------------------------------------------------------
def render_meeting_assistant() -> None:
    st.header(f"Meeting Assistant — `{active_matter}`")

    res = safe_execute("meetings.load_minutes", lambda: ws.get_client_a_minutes(active_matter))
    if not res["ok"]:
        st.error(f"🔒 **{res['error']['user_message']}**")
        st.caption(
            "Client A's `client_a_meeting.txt` belongs to the `public_eval` evaluation split, "
            "which does NOT grant Client B access to Client A's transcript, roles, or minutes."
        )
        st.code(res["error"]["diagnostic"])
        return

    minutes = res["result"]
    st.caption(
        f"Source: `{minutes['source_file']}` · Date: `{minutes['meeting_date']}` · "
        f"Speakers: `{', '.join(minutes['speakers'])}` · Generated strictly from fine-tuned `all-MiniLM-L6-v2` predicted roles."
    )

    tab_min, tab_roles, tab_eval = st.tabs(["Structured Client A Minutes", "Predicted Semantic Roles", "Baseline vs Fine-Tuned Metrics"])

    with tab_min:
        secs = minutes["sections"]
        sf = minutes["safeguard_checks"]
        sc1, sc2 = st.columns(2)
        sc1.success(f"`[M09]` unassigned certificate request keeps Owner & Deadline **'Not stated'**: `{sf['m09_unassigned_certificate_check']}`")
        sc2.success(f"`[M10–M11]` demand letter suggestion NOT turned into active task: `{sf['m10_demand_letter_not_active_task']}`")

        st.subheader("Pending Actions (`ACTION_ITEM`)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Turn": a["citation"]["turn_id"],
                        "Span": a["citation"]["span_id"],
                        "Action": a["action"],
                        "Assignee": a["assignee"],
                        "Deadline": a["deadline"],
                    }
                    for a in secs["pending_actions"]
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Tentative Suggestions — NOT Active Tasks (`RECOMMENDATION`)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Turn": s["citation"]["turn_id"],
                        "Suggestion": s["suggestion"],
                        "Status": s["status"],
                        "Later Context": s.get("later_context_note") or "—",
                    }
                    for s in secs["tentative_suggestions_not_tasks"]
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Decisions (`DECISION`)")
            for d in secs["decisions"]:
                st.markdown(f"- **[{d['citation']['turn_id']} / {d['citation']['span_id']}]** *({d['decision_type']})* {d['decision']}")
        with c2:
            st.subheader("Document Status, Facts & Risks")
            for item in secs["document_status"]:
                st.markdown(f"- **DOC [{item['citation']['turn_id']}]**: {item['status_note']}")
            for item in secs["facts_and_statements"]:
                st.markdown(f"- **FACT [{item['citation']['turn_id']}]**: {item['statement']}")
            for item in secs["risks"]:
                st.markdown(f"- **RISK [{item['citation']['turn_id']}]**: {item['risk']}")

    with tab_roles:
        spans = minutes["all_predicted_spans"]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Span": s["span_id"],
                        "Turn": s["turn_id"],
                        "Speaker": s["speaker"],
                        "Predicted Role": s["predicted_label"],
                        "Conf": s["confidence"],
                        "Offsets": f"{s['offset_start']}:{s['offset_end']}",
                        "Text": s["span_text"],
                    }
                    for s in spans
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab_eval:
        if static["task6_metrics"]:
            tm = static["task6_metrics"]
            comp = tm["public_eval_comparison"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Baseline Macro-F1", f"{comp['baseline_macro_f1']:.4f}")
            m2.metric("Fine-Tuned Macro-F1", f"{comp['trained_macro_f1']:.4f}", f"+{comp['macro_f1_delta']:.4f}")
            m3.metric("Fine-Tuned Micro Acc", f"{comp['trained_micro_accuracy']:.4f}")

            ep_df = pd.DataFrame(tm["epoch_logs"]).set_index("epoch")[["dev_macro_f1", "dev_micro_accuracy"]]
            st.line_chart(ep_df)

            st.subheader("Per-Class Evaluation (`public_eval`, n=337 spans)")
            rows_12 = [
                {
                    "ID": t["id"],
                    "Role": t["label"],
                    "Support": t["support"],
                    "Baseline F1": b["f1"],
                    "Fine-Tuned P": t["precision"],
                    "Fine-Tuned R": t["recall"],
                    "Fine-Tuned F1": t["f1"],
                }
                for b, t in zip(comp["baseline"]["per_class"], comp["trained"]["per_class"])
            ]
            st.dataframe(pd.DataFrame(rows_12), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 6. PERFORMANCE & DIAGNOSTICS (Task 5)
# ---------------------------------------------------------------------------
def render_diagnostics() -> None:
    st.header("Performance, Isolation & Diagnostics")
    t7 = static["task7_metrics"]
    if not t7:
        st.warning("Run Phase 7 (`scripts/run_phase7.py`) first to populate diagnostics.")
        return

    # Live Client A -> B Invoice Switch Demo
    st.subheader("Live Client Isolation Check (`INV-2026-017`)")
    if st.button("Run Live Scope Check for Current Client"):
        res = ws.answer_invoice_question(active_matter, "INV-2026-017")
        leaks_a = [s for s in ("a-cedar-741", "aster", "horizon") if active_matter == "matter-b" and s in json.dumps(res).lower()]
        leaks_b = [s for s in ("b-lotus-963", "malabar", "coastal") if active_matter == "matter-a" and s in json.dumps(res).lower()]
        if not leaks_a and not leaks_b:
            st.success(
                f"✅ `{active_matter}` (`cache_hit={res['cache_hit']}`) consulted `{res['documents_consulted']}` — **0 cross-client leaks.**"
            )
        else:
            st.error(f"Leak detected: {leaks_a + leaks_b}")
        st.json(res["findings"][0] if res["findings"] else {})

    st.subheader("Phase 7 Client Isolation Matrix (`9 / 9`)")
    iso_rows = [
        {"Check": k, "Passed": "✅ PASS" if v["passed"] else "❌ FAIL"}
        for k, v in t7["client_isolation_matrix"]["checks"].items()
    ]
    st.dataframe(pd.DataFrame(iso_rows), use_container_width=True, hide_index=True)

    st.subheader("Before vs After Latency & Peak RAM (`Q01–Q10` Hybrid, Full 1M Words)")
    pb = t7["performance_benchmark"]
    b = pb["before_stateless_no_cache"]
    a1 = pb["after_persistent_engine_no_query_cache"]
    a2 = pb["after_with_warm_scoped_cache"]
    bench_df = pd.DataFrame(
        [
            {"Config": "BEFORE (stateless reload)", "Runs": b["latency"]["runs"], "Mean (ms)": b["latency"]["mean_ms"], "Median (ms)": b["latency"]["median_ms"], "Peak RAM (MiB)": b["peak_rss_ram_mib"]},
            {"Config": "AFTER #1 (persistent, uncached)", "Runs": a1["latency"]["runs"], "Mean (ms)": a1["latency"]["mean_ms"], "Median (ms)": a1["latency"]["median_ms"], "Peak RAM (MiB)": a1["peak_rss_ram_mib"]},
            {"Config": "AFTER #2 (warm ScopedCache)", "Runs": a2["latency"]["runs"], "Mean (ms)": a2["latency"]["mean_ms"], "Median (ms)": a2["latency"]["median_ms"], "Peak RAM (MiB)": a1["peak_rss_ram_mib"]},
        ]
    )
    st.dataframe(bench_df, use_container_width=True, hide_index=True)
    st.bar_chart(bench_df.set_index("Config")[["Mean (ms)"]])
    st.caption(f"Quality preserved identically: **`{pb['quality_preserved']}`** (`Doc R@5=0.9500`, `Doc MRR@5=0.8250`, `Pas R@5=0.8000`, `Pas MRR@5=0.5150`).")

    # Interactive Failure Simulator
    st.subheader("Interactive Failure Simulator")
    sim_choice = st.selectbox(
        "Simulate a fault",
        ["missing_pdf", "corrupted_pdf", "invalid_client_id", "cross_client_meeting", "unavailable_model"],
    )
    if st.button("Trigger Simulated Failure"):
        if sim_choice == "missing_pdf":
            out = safe_execute("pdf_ingestion", lambda: extract_pdf_page(config.PROJECT_ROOT / "nonexistent.pdf", "nonexistent.pdf", 1, "missing"))
        elif sim_choice == "corrupted_pdf":
            def _corrupt():
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(b"CORRUPTED_BYTES")
                    p = Path(tmp.name)
                try:
                    return extract_pdf_page(p, "corrupted.pdf", 1, "corrupt")
                finally:
                    p.unlink(missing_ok=True)
            out = safe_execute("pdf_ingestion", _corrupt)
        elif sim_choice == "invalid_client_id":
            out = safe_execute("scope_validation", lambda: validate_matter_id("matter-z"))
        elif sim_choice == "cross_client_meeting":
            out = safe_execute("meetings.transcript", lambda: ws.get_client_a_meeting_transcript("matter-b"))
        else:
            out = safe_execute("model_loading", lambda: LegalSearchEngine.load(config.CHUNKS_PATH, config.PROJECT_ROOT / "missing.pkl", config.DENSE_INDEX_PATH, config.INDEX_META_PATH))
        st.error(out["error"]["user_message"])
        st.json(out)

    with st.expander("Scaling Analysis & Limitations"):
        st.json(t7["scaling_analysis"])
        for lim in t7["limitations"]:
            st.markdown(f"- {lim}")


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
if page == "Dashboard":
    render_dashboard()
elif page == "Document Management":
    render_documents()
elif page == "Legal Search & RAG":
    render_search_rag()
elif page == "Client Review":
    render_client_review()
elif page == "Meeting Assistant":
    render_meeting_assistant()
elif page == "Performance & Diagnostics":
    render_diagnostics()
