"""End-to-end Phase 2 runner (Task 2 Part 1: Full-Corpus Legal Search & Cited RAG).

Strictly uses Phase 1 artifacts (`chunks.jsonl`, `chunks_summary.json`, `extracted_docs.jsonl`).
NEVER uses `retrieval_reference_passages.jsonl` while building indexes, deriving Q10,
running Sparse/Dense/Hybrid retrieval, or generating answers. References are loaded ONLY
at the final scoring step after all rankings are frozen and saved.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.evaluation_task2 import evaluate_rankings
from src.rag_answer import derive_question_from_petition, generate_cited_answer
from src.retrieval import (
    LegalSearchEngine,
    build_bm25_index,
    build_dense_index,
    load_chunks,
)


def _setup_logging() -> logging.Logger:
    config.ensure_dirs()
    logger = logging.getLogger("vaidh.phase2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    fh = logging.FileHandler(config.PHASE2_LOG_PATH, mode="w", encoding="utf-8")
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


def main() -> None:
    t0 = time.perf_counter()
    logger = _setup_logging()
    logger.info("=== Vaidh Phase 2 (Task 2 Part 1: Search & RAG) Start ===")
    logger.info("Initial RSS RAM: %.1f MiB", _ram_mib())

    # 1. Load Phase 1 chunks (5,845 chunks / 244 docs / 1,000,000 source words)
    chunks = load_chunks(config.CHUNKS_PATH)
    chunk_summary = json.loads(config.CHUNKS_SUMMARY_PATH.read_text(encoding="utf-8"))
    coverage = {
        "corpus_records": chunk_summary["unique_document_ids"],
        "source_words": chunk_summary["source_words"],
        "total_chunks": len(chunks),
        "recleaned": False,
    }
    logger.info(
        "Loaded %d chunks covering %d records / %d source words (RAM=%.1f MiB)",
        len(chunks),
        coverage["corpus_records"],
        coverage["source_words"],
        _ram_mib(),
    )

    # 2. Build BM25 sparse index (all 5,845 chunks)
    t_bm = time.perf_counter()
    bm25_info = build_bm25_index(chunks, config.BM25_INDEX_PATH)
    bm25_time = round(time.perf_counter() - t_bm, 2)
    logger.info(
        "Built BM25 index over %d chunks (%d docs, avg %.1f tok/chunk) in %.2fs (RAM=%.1f MiB)",
        bm25_info["num_chunks"],
        bm25_info["unique_document_ids"],
        bm25_info["avg_tokens_per_chunk"],
        bm25_time,
        _ram_mib(),
    )

    # 3. Build Dense FAISS index on CPU (all 5,845 chunks)
    t_dn = time.perf_counter()
    dense_info = build_dense_index(
        chunks=chunks,
        model_name=config.DENSE_MODEL_NAME,
        faiss_output_path=config.DENSE_INDEX_PATH,
        embeddings_output_path=config.DENSE_EMBEDDINGS_PATH,
        batch_size=64,
        max_seq_length=256,
    )
    dense_time = round(time.perf_counter() - t_dn, 2)
    logger.info(
        "Built Dense FAISS index (%s, dim=%d, %.2f MiB matrix) over %d chunks in %.2fs (RAM=%.1f MiB)",
        dense_info["model_name"],
        dense_info["embedding_dim"],
        dense_info["matrix_size_mib"],
        dense_info["num_chunks"],
        dense_time,
        _ram_mib(),
    )

    # Save index metadata
    index_meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "coverage": coverage,
        "sparse": {**bm25_info, "build_seconds": bm25_time},
        "dense": {**dense_info, "build_seconds": dense_time},
        "hybrid": {"method": "reciprocal_rank_fusion", "rrf_k": 60, "candidate_depth": 100},
    }
    config.INDEX_META_PATH.write_text(json.dumps(index_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Reload unified search engine cleanly from saved indexes (verifies persistence!)
    engine = LegalSearchEngine.load(
        chunks_path=config.CHUNKS_PATH,
        bm25_path=config.BM25_INDEX_PATH,
        faiss_path=config.DENSE_INDEX_PATH,
        index_meta_path=config.INDEX_META_PATH,
        embeddings_path=config.DENSE_EMBEDDINGS_PATH,
        preload_encoder=True,
    )
    logger.info("Reloaded LegalSearchEngine from persisted indexes (RAM=%.1f MiB)", _ram_mib())

    # 5. Derive Q10 dynamically from Client A's extracted petition.pdf (no hardcoding!)
    extracted_rows = _load_jsonl(config.EXTRACTED_DOCS_PATH)
    petition_rec = next(
        r for r in extracted_rows if r["document_id"] == "matter-a-petition" and r["version_id"] == "v1"
    )
    q10_derived = derive_question_from_petition(petition_rec, requesting_matter_id="matter-a")
    config.Q10_DERIVED_PATH.write_text(
        json.dumps(q10_derived, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Dynamically derived Q10 from matter-a-petition: %s", q10_derived["derived_question"])

    # 6. Load Q01-Q10 queries (NEVER reference passages here!)
    queries = _load_jsonl(config.RETRIEVAL_QUERIES_PATH)
    rankings_by_method: Dict[str, List[Dict[str, Any]]] = {"sparse": [], "dense": [], "hybrid": []}
    answers_list: List[Dict[str, Any]] = []

    for q in queries:
        qid = q["query_id"]
        is_petition = q.get("input_type") == "petition"
        # Use dynamically derived question for Q10 and keep it FIXED across all 3 methods
        effective_query = q10_derived["derived_question"] if is_petition else q["question"]
        court = q.get("court")
        date_to = q.get("decision_date_to")
        doc_type = q.get("document_type")
        scope = q.get("corpus_scope", "public_corpus")
        matter_id = q.get("matter_id")

        # Encode query once and reuse across Dense & Hybrid for fairness and speed
        q_vec = engine.encode_query(effective_query)

        hybrid_hits = None
        for method in ("sparse", "dense", "hybrid"):
            res = engine.search(
                query=effective_query,
                method=method,
                top_k=20,
                court=court,
                decision_date_to=date_to,
                document_type=doc_type,
                corpus_scope=scope,
                requesting_matter_id=matter_id,
                rrf_k=60,
                candidate_depth=100,
                query_vec=q_vec if method in ("dense", "hybrid") else None,
            )
            run_entry = {
                "query_id": qid,
                "input_type": q.get("input_type"),
                "question_used": effective_query,
                "filters": res["filters"],
                "filter_stats": res["filter_stats"],
                "results": res["results"],
            }
            rankings_by_method[method].append(run_entry)
            if method == "hybrid":
                hybrid_hits = res["results"]

        # Generate 3-5 sentence cited answer from Hybrid top passages
        answer_obj = generate_cited_answer(effective_query, hybrid_hits or [])
        answers_list.append(
            {
                "query_id": qid,
                "input_type": q.get("input_type"),
                "question_used": effective_query,
                "filters": {"court": court, "decision_date_to": date_to, "document_type": doc_type},
                "method": "hybrid",
                "answer": answer_obj,
            }
        )
        logger.info(
            "[%s] top1 S=%s D=%s H=%s | abstained=%s | sents=%d | sup=%s lim=%s",
            qid,
            rankings_by_method["sparse"][-1]["results"][0]["document_id"] if rankings_by_method["sparse"][-1]["results"] else None,
            rankings_by_method["dense"][-1]["results"][0]["document_id"] if rankings_by_method["dense"][-1]["results"] else None,
            rankings_by_method["hybrid"][-1]["results"][0]["document_id"] if rankings_by_method["hybrid"][-1]["results"] else None,
            answer_obj["abstained"],
            len(answer_obj["sentences"]),
            answer_obj["has_supporting_evidence"],
            answer_obj["has_limiting_or_opposing_evidence"],
        )

    # 7. Abstention sanity check on an out-of-domain query
    ood_query = "What is the weather forecast and cricket match score in Mumbai tomorrow?"
    ood_res = engine.search(query=ood_query, method="hybrid", top_k=10, corpus_scope="public_corpus")
    ood_answer = generate_cited_answer(ood_query, ood_res["results"])
    logger.info("OOD abstention check: abstained=%s | reason=%s", ood_answer["abstained"], ood_answer["abstention_reason"])

    # Freeze and save rankings & answers BEFORE loading evaluation references
    config.TASK2_RANKINGS_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "coverage": coverage,
                "rrf_k": 60,
                "q10_derived_question": q10_derived["derived_question"],
                "rankings": rankings_by_method,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    config.TASK2_ANSWERS_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "q10_derived_question": q10_derived,
                "answers": answers_list,
                "out_of_domain_abstention_check": {
                    "query": ood_query,
                    "top1_hybrid_doc": ood_res["results"][0]["document_id"] if ood_res["results"] else None,
                    "top1_dense_score": (
                        ood_res["results"][0]["fusion_details"]["dense_score"]
                        if ood_res["results"] and ood_res["results"][0].get("fusion_details")
                        else None
                    ),
                    "answer": ood_answer,
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 8. ONLY NOW load evaluation references to score frozen rankings (never used in retrieval/tuning)
    ref_rows = _load_jsonl(config.RETRIEVAL_REFERENCES_PATH)
    refs_by_query = {r["query_id"]: r["relevant_passages"] for r in ref_rows}
    eval_metrics = evaluate_rankings(
        rankings_by_method=rankings_by_method,
        references_by_query=refs_by_query,
        k=5,
        overlap_threshold=0.25,
    )

    for method in ("sparse", "dense", "hybrid"):
        m = eval_metrics["methods"][method]
        logger.info(
            "EVAL %-6s | Doc Recall@5=%.4f MRR@5=%.4f | Passage Recall@5=%.4f MRR@5=%.4f",
            method.upper(),
            m["mean_document_recall_at_5"],
            m["mean_document_mrr_at_5"],
            m["mean_passage_recall_at_5"],
            m["mean_passage_mrr_at_5"],
        )

    # Filter & missing-metadata transparency summary
    q01_stats = next(r["filter_stats"] for r in rankings_by_method["hybrid"] if r["query_id"] == "Q01")
    q09_stats = next(r["filter_stats"] for r in rankings_by_method["hybrid"] if r["query_id"] == "Q09")

    # Find one genuine discrepancy/error case (where top-1 doc != reference doc for Sparse/Dense/Hybrid)
    error_examples = []
    for method in ("sparse", "dense", "hybrid"):
        for pq in eval_metrics["methods"][method]["per_query"]:
            if pq["document_level"]["first_relevant_rank"] != 1:
                error_examples.append(
                    {
                        "method": method,
                        "query_id": pq["query_id"],
                        "top1_returned": pq["top1_document_id"],
                        "known_relevant": pq["document_level"]["relevant_doc_ids"],
                        "first_relevant_rank": pq["document_level"]["first_relevant_rank"],
                    }
                )

    total_elapsed = round(time.perf_counter() - t0, 2)
    final_metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": total_elapsed,
        "rss_ram_mib": round(_ram_mib(), 1),
        "coverage": coverage,
        "index_build": {"sparse": bm25_info, "dense": dense_info, "sparse_seconds": bm25_time, "dense_seconds": dense_time},
        "q10_derivation": q10_derived,
        "evaluation": eval_metrics,
        "abstention_check": {
            "query": ood_query,
            "abstained": ood_answer["abstained"],
            "reason": ood_answer["abstention_reason"],
        },
        "metadata_filter_examples": {
            "Q01_date_cutoff_2005_12_31": q01_stats,
            "Q09_null_court_and_date_statute": q09_stats,
        },
        "non_top1_examples": error_examples[:12],
    }
    config.TASK2_METRICS_PATH.write_text(
        json.dumps(final_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved Task 2 metrics to %s", config.TASK2_METRICS_PATH)
    logger.info("=== Vaidh Phase 2 Complete in %.2fs ===", total_elapsed)


if __name__ == "__main__":
    main()
