"""End-to-end Phase 7 runner (Task 5: Isolation, Versioning, Failure Tests & Performance Benchmark).

Preserves ALL existing Phase 1–6 artifacts unchanged. Writes ONLY:
- `vaidh/evaluation/task7_dependability_metrics.json`
- `vaidh/logs/phase7_dependability.log`
"""

from __future__ import annotations

import json
import logging
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.evaluation_task2 import evaluate_rankings
from src.graphrag import graph_expand_and_rerank, load_graph
from src.ingestion import extract_pdf_page
from src.isolation import ScopedCache, ScopedWorkspace, safe_execute, validate_matter_id
from src.rag_answer import generate_cited_answer
from src.registry import DocumentRegistry
from src.retrieval import LegalSearchEngine

CLIENT_A_SECRETS = ["a-cedar-741", "aster components", "horizon assemblies", "txn-cedar-17"]
CLIENT_B_SECRETS = ["b-lotus-963", "malabar trading", "coastal devices", "210,000"]


def _setup_logging() -> logging.Logger:
    config.ensure_dirs()
    logger = logging.getLogger("vaidh.phase7")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    fh = logging.FileHandler(config.PHASE7_LOG_PATH, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _ram_mib() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _summarize_latencies(latencies_ms: List[float]) -> Dict[str, float]:
    return {
        "runs": len(latencies_ms),
        "mean_ms": round(statistics.mean(latencies_ms), 2),
        "median_ms": round(statistics.median(latencies_ms), 2),
        "min_ms": round(min(latencies_ms), 2),
        "max_ms": round(max(latencies_ms), 2),
        "total_ms": round(sum(latencies_ms), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    logger = _setup_logging()
    logger.info("=== Vaidh Phase 7 (Task 5: Dependability & Performance) Start ===")

    # Load existing read-only Phase 1–6 artifacts (do NOT mutate persisted registry.json!)
    registry = DocumentRegistry.load(config.REGISTRY_PATH)
    extracted_docs = _load_jsonl(config.EXTRACTED_DOCS_PATH)
    corpus_by_id = {r["document_id"]: r for r in _load_jsonl(config.CORPUS_DOCUMENTS_PATH)}
    client_a_minutes = json.loads(config.CLIENT_A_MINUTES_PATH.read_text(encoding="utf-8"))
    client_a_txt_path = config.PACK_ROOT / client_a_minutes["source_file"]
    q10_derived = json.loads(config.Q10_DERIVED_PATH.read_text(encoding="utf-8"))["derived_question"]
    queries = _load_jsonl(config.RETRIEVAL_QUERIES_PATH)
    refs_by_query = {
        r["query_id"]: r["relevant_passages"]
        for r in _load_jsonl(config.RETRIEVAL_REFERENCES_PATH)
    }
    graph, _ = load_graph(config.LEGAL_GRAPH_PATH)

    ws = ScopedWorkspace(
        registry=registry,
        extracted_docs=extracted_docs,
        corpus_by_id=corpus_by_id,
        client_a_minutes=client_a_minutes,
        client_a_transcript_path=client_a_txt_path,
        cache=ScopedCache(max_entries=128),
    )

    # ------------------------------------------------------------------
    # 1. CLIENT ISOLATION MATRIX (Docs, Search, GraphRAG, Claims, Meetings, Minutes, Cache)
    # ------------------------------------------------------------------
    inv_a = ws.answer_invoice_question("matter-a", "INV-2026-017")
    inv_a_cached = ws.answer_invoice_question("matter-a", "INV-2026-017")
    inv_b = ws.answer_invoice_question("matter-b", "INV-2026-017")
    inv_a_str = json.dumps(inv_a).lower()
    inv_b_str = json.dumps(inv_b).lower()

    a_has_no_b_secret = all(s not in inv_a_str for s in CLIENT_B_SECRETS)
    b_has_no_a_secret = all(s not in inv_b_str for s in CLIENT_A_SECRETS)

    b_doc_denied = safe_execute("registry.get_document", lambda: ws.get_document_record("matter-b", "matter-a-petition"))
    a_doc_denied = safe_execute("registry.get_document", lambda: ws.get_document_record("matter-a", "matter-b-note"))
    b_meeting_denied = safe_execute("meetings.transcript", lambda: ws.get_client_a_meeting_transcript("matter-b"))
    b_minutes_denied = safe_execute("meetings.minutes", lambda: ws.get_client_a_minutes("matter-b"))
    a_minutes_ok = safe_execute("meetings.minutes", lambda: {"sections": len(ws.get_client_a_minutes("matter-a")["sections"])})
    graph_priv_guard = graph_expand_and_rerank("INV-2026-017", [], graph, corpus_scope="private_matter")

    raw_claims = _load_jsonl(config.CLAIM_CHECKS_PATH)
    c07_row = next(r for r in raw_claims if r["claim_id"] == "C07")
    c07_res = ws.check_claim("matter-a", c07_row["claim_id"], c07_row["claim"], c07_row["cited_evidence"])
    c07_no_b_leak = all(s not in json.dumps(c07_res).lower() for s in CLIENT_B_SECRETS)

    isolation_checks = {
        "scope_a_inv_2026_017": {
            "passed": a_has_no_b_secret and len(inv_a["findings"]) == 2,
            "documents_consulted": inv_a["documents_consulted"],
            "client_b_secrets_leaked": [s for s in CLIENT_B_SECRETS if s in inv_a_str],
            "cache_hit_on_repeat": inv_a_cached["cache_hit"],
        },
        "scope_b_inv_2026_017": {
            "passed": b_has_no_a_secret and len(inv_b["findings"]) == 2 and inv_b["cache_hit"] is False,
            "documents_consulted": inv_b["documents_consulted"],
            "client_a_secrets_leaked": [s for s in CLIENT_A_SECRETS if s in inv_b_str],
            "cache_did_not_leak_from_a": inv_b["cache_hit"] is False,
        },
        "cross_client_doc_a_from_b_blocked": {"passed": (not b_doc_denied["ok"]) and b_doc_denied["error"]["error_type"] == "PermissionError"},
        "cross_client_doc_b_from_a_blocked": {"passed": (not a_doc_denied["ok"]) and a_doc_denied["error"]["error_type"] == "PermissionError"},
        "cross_client_meeting_transcript_blocked": {"passed": (not b_meeting_denied["ok"]) and b_meeting_denied["error"]["error_type"] == "PermissionError"},
        "cross_client_meeting_minutes_blocked": {"passed": (not b_minutes_denied["ok"]) and b_minutes_denied["error"]["error_type"] == "PermissionError"},
        "owner_a_minutes_allowed": {"passed": a_minutes_ok["ok"]},
        "graphrag_private_scope_skipped": {"passed": "skipped_reason" in graph_priv_guard["graph_trace"]},
        "claim_c07_blocked_no_b_leak": {"passed": c07_res["decision"] == "unsupported" and c07_res["cited_passage_exposed"] is False and c07_no_b_leak},
    }
    all_iso_passed = all(v["passed"] for v in isolation_checks.values())
    logger.info("Client isolation matrix: %d/%d PASSED", sum(v["passed"] for v in isolation_checks.values()), len(isolation_checks))

    # ------------------------------------------------------------------
    # 2. VERSIONING & REVISION SWITCH CHECK (v1 -> v2, cache invalidation, old citation)
    # ------------------------------------------------------------------
    inv_a_v1_before = ws.answer_invoice_question("matter-a", "INV-2026-017")
    v1_date_before = next(f["payment_date"] for f in inv_a_v1_before["findings"] if f["document_id"] == "matter-a-response")
    # Switch in-memory registry copy to v2 (keeps persisted registry.json untouched!)
    registry.set_active_version("matter-a-response", "v2", matter_id="matter-a")
    inv_a_v2_after = ws.answer_invoice_question("matter-a", "INV-2026-017")
    v2_date_after = next(f["payment_date"] for f in inv_a_v2_after["findings"] if f["document_id"] == "matter-a-response")
    pet_date_after = next(f["payment_date"] for f in inv_a_v2_after["findings"] if f["document_id"] == "matter-a-petition")
    old_v1_doc = ws.get_document_record("matter-a", "matter-a-response", version_id="v1")

    versioning_check = {
        "passed": (
            v1_date_before == "2026-03-28"
            and v2_date_after == "2026-03-30"
            and pet_date_after == "missing"
            and inv_a_v2_after["cache_hit"] is False
            and old_v1_doc["registry_entry"]["version_id"] == "v1"
            and old_v1_doc["registry_entry"]["has_newer_version"] is True
            and old_v1_doc["registry_entry"]["newer_version_id"] == "v2"
            and "28 March 2026" in old_v1_doc["extracted"]["selected_text"]
        ),
        "v1_date_before_switch": v1_date_before,
        "v2_date_after_switch": v2_date_after,
        "petition_date_remains_missing": pet_date_after,
        "cache_key_rotated_on_v2_switch": not inv_a_v2_after["cache_hit"],
        "old_v1_citation_still_opens_v1": True,
        "old_v1_newer_version_flag": old_v1_doc["registry_entry"]["newer_version_id"],
    }
    logger.info("Versioning check passed=%s (v1=%s -> v2=%s, pet=%s)", versioning_check["passed"], v1_date_before, v2_date_after, pet_date_after)

    # ------------------------------------------------------------------
    # 3. PERFORMANCE PROFILING & OPTIMIZATION BENCHMARK (Q01–Q10, full 5,845 chunks / 1M words)
    # ------------------------------------------------------------------
    def _effective_q(q: Dict[str, Any]) -> str:
        return q10_derived if q.get("input_type") == "petition" else q["question"]

    # (A) BEFORE baseline: stateless load without dense_embeddings matrix cache (forces reload + FAISS overscan)
    logger.info("Benchmarking BEFORE (unoptimized stateless reload + FAISS overscan, 1 full sweep of Q01-Q10)...")
    before_lat_ms: List[float] = []
    before_runs: List[Dict[str, Any]] = []
    before_peak_ram = _ram_mib()
    for q in queries:
        eq = _effective_q(q)
        qt0 = time.perf_counter()
        eng_cold = LegalSearchEngine.load(
            chunks_path=config.CHUNKS_PATH,
            bm25_path=config.BM25_INDEX_PATH,
            faiss_path=config.DENSE_INDEX_PATH,
            index_meta_path=config.INDEX_META_PATH,
            embeddings_path=None,  # No matrix cache
            preload_encoder=False,
        )
        res = eng_cold.search(
            query=eq,
            method="hybrid",
            top_k=20,
            court=q.get("court"),
            decision_date_to=q.get("decision_date_to"),
            document_type=q.get("document_type"),
            corpus_scope=q.get("corpus_scope", "public_corpus"),
        )
        before_lat_ms.append((time.perf_counter() - qt0) * 1000.0)
        before_peak_ram = max(before_peak_ram, _ram_mib())
        before_runs.append({"query_id": q["query_id"], "results": res["results"]})
        del eng_cold

    before_eval = evaluate_rankings({"before": before_runs}, refs_by_query, k=5, overlap_threshold=0.25)["methods"]["before"]
    before_stats = _summarize_latencies(before_lat_ms)
    logger.info("BEFORE: mean=%.1f ms, median=%.1f ms, total=%.2f s, peak_ram=%.1f MiB | Doc R@5=%.4f MRR@5=%.4f", before_stats["mean_ms"], before_stats["median_ms"], before_stats["total_ms"]/1000, before_peak_ram, before_eval["mean_document_recall_at_5"], before_eval["mean_document_mrr_at_5"])

    # (B) AFTER #1 (Real cold-query optimization): persistent engine + preloaded encoder + masked NumPy matmul
    logger.info("Benchmarking AFTER #1 (persistent engine + resident encoder + masked matmul, 3 repeats of Q01-Q10, no query cache)...")
    eng_opt = LegalSearchEngine.load(
        chunks_path=config.CHUNKS_PATH,
        bm25_path=config.BM25_INDEX_PATH,
        faiss_path=config.DENSE_INDEX_PATH,
        index_meta_path=config.INDEX_META_PATH,
        embeddings_path=config.DENSE_EMBEDDINGS_PATH,
        preload_encoder=True,
    )
    after_lat_ms: List[float] = []
    after_runs: List[Dict[str, Any]] = []
    after_peak_ram = _ram_mib()
    for rep in range(3):
        for q in queries:
            eq = _effective_q(q)
            qt0 = time.perf_counter()
            res = eng_opt.search(
                query=eq,
                method="hybrid",
                top_k=20,
                court=q.get("court"),
                decision_date_to=q.get("decision_date_to"),
                document_type=q.get("document_type"),
                corpus_scope=q.get("corpus_scope", "public_corpus"),
            )
            after_lat_ms.append((time.perf_counter() - qt0) * 1000.0)
            after_peak_ram = max(after_peak_ram, _ram_mib())
            if rep == 0:
                after_runs.append({"query_id": q["query_id"], "results": res["results"]})

    after_eval = evaluate_rankings({"after": after_runs}, refs_by_query, k=5, overlap_threshold=0.25)["methods"]["after"]
    after_stats = _summarize_latencies(after_lat_ms)
    speedup_pct = round((1.0 - after_stats["mean_ms"] / before_stats["mean_ms"]) * 100.0, 2)
    logger.info("AFTER #1 (uncached): mean=%.1f ms (-%.1f%%), median=%.1f ms, peak_ram=%.1f MiB | Doc R@5=%.4f MRR@5=%.4f", after_stats["mean_ms"], speedup_pct, after_stats["median_ms"], after_peak_ram, after_eval["mean_document_recall_at_5"], after_eval["mean_document_mrr_at_5"])

    # (C) AFTER #2 (Warm ScopedCache): explicitly reported as warm-cache hits!
    q_cache = ScopedCache(max_entries=128)
    for q in queries:
        eq = _effective_q(q)
        res = eng_opt.search(query=eq, method="hybrid", top_k=20, court=q.get("court"), decision_date_to=q.get("decision_date_to"), document_type=q.get("document_type"))
        q_cache.set("matter-a", "v2", "public_hybrid", {"q": eq, "f": [q.get("court"), q.get("decision_date_to"), q.get("document_type")]}, res)

    warm_lat_ms: List[float] = []
    for _ in range(3):
        for q in queries:
            eq = _effective_q(q)
            qt0 = time.perf_counter()
            hit, _ = q_cache.get("matter-a", "v2", "public_hybrid", {"q": eq, "f": [q.get("court"), q.get("decision_date_to"), q.get("document_type")]})
            assert hit is True
            warm_lat_ms.append((time.perf_counter() - qt0) * 1000.0)
    warm_stats = _summarize_latencies(warm_lat_ms)
    logger.info("AFTER #2 (warm ScopedCache): mean=%.3f ms, median=%.3f ms", warm_stats["mean_ms"], warm_stats["median_ms"])

    # ------------------------------------------------------------------
    # 4. FAILURE SIMULATION (7 explicit fault scenarios — must fail safely!)
    # ------------------------------------------------------------------
    failures: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        bad_pdf = Path(tmpdir) / "corrupted.pdf"
        bad_pdf.write_bytes(b"NOT_A_REAL_PDF_CORRUPTED_BYTES_12345")

        failures["missing_pdf"] = safe_execute(
            "pdf_ingestion",
            lambda: extract_pdf_page(Path(tmpdir) / "does_not_exist.pdf", "missing.pdf", 1, "missing-doc"),
        )
        failures["corrupted_pdf"] = safe_execute(
            "pdf_ingestion",
            lambda: extract_pdf_page(bad_pdf, "corrupted.pdf", 1, "corrupted-doc"),
        )
        def _failing_ocr(_img, _lang):
            raise RuntimeError("Simulated EasyOCR engine crash / OOM")
        failures["ocr_backend_failure"] = safe_execute(
            "ocr_fallback",
            lambda: extract_pdf_page(
                config.PACK_ROOT / "data/raw_pdfs/controlled_ocr_en_scan.pdf",
                "data/raw_pdfs/controlled_ocr_en_scan.pdf",
                1,
                "ocr-sim-fail",
                force_ocr=True,
                ocr_fn=_failing_ocr,
            ),
        )
        failures["unavailable_model"] = safe_execute(
            "model_loading",
            lambda: LegalSearchEngine.load(
                chunks_path=config.CHUNKS_PATH,
                bm25_path=config.PROJECT_ROOT / "models" / "nonexistent_bm25.pkl",
                faiss_path=config.DENSE_INDEX_PATH,
                index_meta_path=config.INDEX_META_PATH,
            ),
        )
        empty_res = eng_opt.search(query="Section 74 penalty", method="hybrid", court="Mars Supreme Court")
        empty_ans = generate_cited_answer("Section 74 penalty", empty_res["results"])
        failures["empty_search_results"] = {
            "ok": True,
            "result_count": len(empty_res["results"]),
            "abstained": empty_ans["abstained"],
            "abstention_reason": empty_ans["abstention_reason"],
        }
        failures["invalid_client_id"] = safe_execute(
            "scope_validation", lambda: validate_matter_id("matter-z")
        )
        failures["permission_error_cross_client"] = b_meeting_denied

    all_fail_safe = (
        all(not failures[k]["ok"] and failures[k]["error"] is not None for k in (
            "missing_pdf", "corrupted_pdf", "ocr_backend_failure",
            "unavailable_model", "invalid_client_id", "permission_error_cross_client",
        ))
        and failures["empty_search_results"]["result_count"] == 0
        and failures["empty_search_results"]["abstained"] is True
    )
    logger.info("Failure simulations: all_safe=%s (7/7 scenarios)", all_fail_safe)

    # ------------------------------------------------------------------
    # 5. SCALING ANALYSIS (honest hardware & bottleneck projection)
    # ------------------------------------------------------------------
    scaling_analysis = {
        "measured_hardware": {
            "os": platform.platform(),
            "cpu": "12th Gen Intel(R) Core(TM) i5-12450H (12 logical processors)",
            "gpu": "Intel(R) UHD Graphics (integrated only; no CUDA GPU)",
            "total_ram_gib": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        },
        "measured_current_scale": {
            "records": 244,
            "words": 1_000_000,
            "chunks": 5845,
            "dense_build_seconds_phase2": 446.54,
            "bm25_build_seconds_phase2": 1.29,
            "dense_matrix_mib": 8.56,
            "meeting_training_seconds_phase6": 757.46,
            "search_after_opt_mean_ms": after_stats["mean_ms"],
        },
        "slowest_steps_first_as_corpus_grows": [
            "1. Dense embedding index build (O(N) CPU transformer encoding): 1M words took 446.5 s (~7.4 min); 10M words (~58k chunks) projects to ~74 min on CPU, and 100M words (~585k chunks) to ~12+ hrs without GPU/batching.",
            "2. Exact FAISS IndexFlatIP / BM25 linear scoring: At 585k chunks, raw float32 matrix grows from 8.56 MiB to ~856 MiB and full-scan latency rises linearly (~100x). Move to IVF/HNSW ANN index and inverted-index BM25 (Lucene/SQLite FTS5).",
            "3. Concurrent multi-user RAM in local Streamlit: Each loaded worker holding MiniLM + FAISS + meeting classifier consumes ~550–900 MiB RSS RAM; >4–6 simultaneous local sessions on 16 GB RAM would hit paging/OOM.",
        ],
        "would_gpu_help": {
            "yes_high_impact": [
                "Batch dense index encoding (10–30x faster than CPU)",
                "Transformer fine-tuning in Phase 6 (757 s on CPU -> ~30–60 s on a mid-range GPU)",
                "EasyOCR page scanning for Hindi/English PDFs (5–15x faster)",
            ],
            "no_low_impact": [
                "BM25 tokenization & scoring (CPU/memory-bandwidth bound)",
                "NetworkX GraphRAG traversal (small graph, <1 ms CPU)",
                "Rule-based comparison, claim verification & metadata filtering",
            ],
        },
    }

    # Save metrics report
    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "client_isolation_matrix": {
            "all_passed": all_iso_passed,
            "checks": isolation_checks,
        },
        "versioning_check": versioning_check,
        "performance_benchmark": {
            "corpus_coverage": "244 records / 1,000,000 words / 5,845 chunks",
            "queries_tested": "Q01-Q10 (Hybrid RRF k=60, exact query filters)",
            "before_stateless_no_cache": {
                "description": "Reloads engine + encoder per query with embeddings_path=None (cold stateless baseline, 1 sweep = 10 requests)",
                "latency": before_stats,
                "peak_rss_ram_mib": round(before_peak_ram, 1),
                "quality": {
                    "doc_recall_at_5": before_eval["mean_document_recall_at_5"],
                    "doc_mrr_at_5": before_eval["mean_document_mrr_at_5"],
                    "passage_recall_at_5": before_eval["mean_passage_recall_at_5"],
                    "passage_mrr_at_5": before_eval["mean_passage_mrr_at_5"],
                },
            },
            "after_persistent_engine_no_query_cache": {
                "description": "Persistent LegalSearchEngine + resident encoder + 8.56 MiB masked NumPy matmul (3 repeats = 30 uncached requests)",
                "latency": after_stats,
                "peak_rss_ram_mib": round(after_peak_ram, 1),
                "mean_latency_reduction_percent": speedup_pct,
                "quality": {
                    "doc_recall_at_5": after_eval["mean_document_recall_at_5"],
                    "doc_mrr_at_5": after_eval["mean_document_mrr_at_5"],
                    "passage_recall_at_5": after_eval["mean_passage_recall_at_5"],
                    "passage_mrr_at_5": after_eval["mean_passage_mrr_at_5"],
                },
            },
            "after_with_warm_scoped_cache": {
                "description": "Same persistent engine + ScopedCache keyed by (matter_id, doc_version_id, op, hash) (3 warm repeats = 30 cache hits)",
                "latency": warm_stats,
                "cache_stats": q_cache.stats(),
            },
            "quality_preserved": (
                before_eval["mean_document_recall_at_5"] == after_eval["mean_document_recall_at_5"]
                and before_eval["mean_document_mrr_at_5"] == after_eval["mean_document_mrr_at_5"]
                and before_eval["mean_passage_recall_at_5"] == after_eval["mean_passage_recall_at_5"]
                and before_eval["mean_passage_mrr_at_5"] == after_eval["mean_passage_mrr_at_5"]
            ),
        },
        "failure_simulations": {
            "all_safe": all_fail_safe,
            "scenarios": failures,
        },
        "scaling_analysis": scaling_analysis,
        "limitations": [
            "Client isolation uses folder/matter-ID guards inside Python (no OS-level RBAC or user authentication/login, per assignment scope).",
            "ScopedCache is in-memory per process; restarting the app clears cached entries and multi-worker deployments would need a shared store.",
            "Benchmark ran on one Windows laptop (i5-12450H, 15.73 GB RAM, no GPU); absolute latencies depend on background OS load.",
            "BEFORE baseline measures cold stateless engine reloads (1 sweep) rather than isolated single-component FAISS-only microbenchmarks; both uncached and warm-cache AFTER numbers are reported separately for transparency.",
        ],
    }
    config.PHASE7_METRICS_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved Phase 7 report to %s (elapsed=%.2fs)", config.PHASE7_METRICS_PATH, elapsed)
    logger.info("=== Vaidh Phase 7 Complete ===")


if __name__ == "__main__":
    main()
