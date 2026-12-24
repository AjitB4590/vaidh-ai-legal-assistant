"""End-to-end Phase 3 runner (Task 2 Part 2: Small NetworkX GraphRAG Experiment).

1. Builds a source-backed legal knowledge graph from 12 public corpus records
   (3 statutory extracts + 9 judgments; zero private client files).
2. Verifies EVERY edge's `supporting_passage` matches original source offsets verbatim.
3. Compares Graph OFF (frozen Phase 2 Hybrid) vs Graph ON (Hybrid + GraphRAG) on
   three chosen queries including Q09: [Q09, Q01, Q06].
4. Generates side-by-side cited answers (same answer generator, fixed settings) and
   scores both OFF and ON with the exact Phase 2 Recall@5 & MRR@5 rules.
5. Saves graph JSON, comparison predictions, evaluation metrics, and log inside `vaidh/`.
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
from src.graphrag import (
    GRAPH_RECORD_IDS,
    GRAPH_TEST_QUERIES,
    build_legal_graph,
    graph_expand_and_rerank,
    load_graph,
    save_graph,
)
from src.rag_answer import generate_cited_answer


def _setup_logging() -> logging.Logger:
    config.ensure_dirs()
    logger = logging.getLogger("vaidh.phase3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    fh = logging.FileHandler(config.PHASE3_LOG_PATH, mode="w", encoding="utf-8")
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
    logger.info("=== Vaidh Phase 3 (Task 2 Part 2: GraphRAG Experiment) Start ===")
    logger.info("Initial RSS RAM: %.1f MiB", _ram_mib())

    # 1. Build public legal knowledge graph (12 records)
    g, graph_meta = build_legal_graph(
        corpus_documents_path=config.CORPUS_DOCUMENTS_PATH,
        selected_doc_ids=GRAPH_RECORD_IDS,
    )
    save_graph(g, graph_meta, config.LEGAL_GRAPH_PATH)
    logger.info(
        "Built legal graph: %d records | %d nodes (%s) | %d edges (%s) | ambiguous_skipped=%d | unconnected=%s",
        graph_meta["selected_record_count"],
        graph_meta["node_count"],
        graph_meta["node_types"],
        graph_meta["edge_count"],
        graph_meta["edge_relations"],
        len(graph_meta["ambiguous_or_skipped_links"]),
        graph_meta["unconnected_document_ids"],
    )

    # 2. Reload from JSON to verify persistence & audit every edge offset against original text
    g_loaded, meta_loaded = load_graph(config.LEGAL_GRAPH_PATH)
    orig_texts: Dict[str, str] = {}
    target_set = set(GRAPH_RECORD_IDS)
    for row in _load_jsonl(config.CORPUS_DOCUMENTS_PATH):
        if row["document_id"] in target_set:
            orig_texts[row["document_id"]] = row["text"]

    verified_edges = 0
    for u, v, data in g_loaded.edges(data=True):
        sdid = data["source_document_id"]
        txt = orig_texts[sdid]
        s, e = data["offset_start"], data["offset_end"]
        assert txt[s:e] == data["supporting_passage"], f"Edge evidence mismatch: {u}->{v}"
        verified_edges += 1
    logger.info("Verified exact source offsets for %d / %d graph edges", verified_edges, g_loaded.number_of_edges())

    # 3. Load frozen Phase 2 Hybrid rankings + queries (never tuning on references!)
    phase2_rankings = json.loads(config.TASK2_RANKINGS_PATH.read_text(encoding="utf-8"))["rankings"]["hybrid"]
    queries_by_id = {q["query_id"]: q for q in _load_jsonl(config.RETRIEVAL_QUERIES_PATH)}

    off_runs: List[Dict[str, Any]] = []
    on_runs: List[Dict[str, Any]] = []
    side_by_side: List[Dict[str, Any]] = []

    for qid in GRAPH_TEST_QUERIES:
        q_spec = queries_by_id[qid]
        base_run = next(r for r in phase2_rankings if r["query_id"] == qid)
        question = base_run["question_used"]
        court = q_spec.get("court")
        date_to = q_spec.get("decision_date_to")
        doc_type = q_spec.get("document_type")
        scope = q_spec.get("corpus_scope", "public_corpus")

        # Graph OFF (exact frozen Phase 2 Hybrid results)
        off_hits = base_run["results"]
        off_answer = generate_cited_answer(question, off_hits)
        off_runs.append(
            {
                "query_id": qid,
                "question_used": question,
                "filters": base_run["filters"],
                "filter_stats": base_run["filter_stats"],
                "results": off_hits,
            }
        )

        # Graph ON (same query, same filters, same base pool, same answer feature)
        expanded = graph_expand_and_rerank(
            query=question,
            base_hybrid_hits=off_hits,
            graph=g_loaded,
            court=court,
            decision_date_to=date_to,
            document_type=doc_type,
            corpus_scope=scope,
            graph_boost_weight=0.008,
            top_k=20,
        )
        on_hits = expanded["results"]
        on_answer = generate_cited_answer(question, on_hits)
        on_runs.append(
            {
                "query_id": qid,
                "question_used": question,
                "filters": base_run["filters"],
                "filter_stats": base_run["filter_stats"],
                "results": on_hits,
            }
        )

        trace = expanded["graph_trace"]
        logger.info(
            "[%s] paths=%d (allowed=%d, blocked_by_filter=%d, unsuccessful=%d) | boosted_chunks=%d | top1 OFF=%s ON=%s",
            qid,
            trace["examined_path_count"],
            trace["allowed_path_count"],
            trace["blocked_by_filter_count"],
            trace["unsuccessful_attempt_count"],
            trace["boosted_chunk_count"],
            off_hits[0]["document_id"] if off_hits else None,
            on_hits[0]["document_id"] if on_hits else None,
        )

        side_by_side.append(
            {
                "query_id": qid,
                "question": question,
                "filters": {"court": court, "decision_date_to": date_to, "document_type": doc_type},
                "graph_trace": trace,
                "graph_off_top5": [
                    {"rank": h["rank"], "document_id": h["document_id"], "chunk_id": h["chunk_id"], "score": h["score"]}
                    for h in off_hits[:5]
                ],
                "graph_on_top5": [
                    {
                        "rank": h["rank"],
                        "document_id": h["document_id"],
                        "chunk_id": h["chunk_id"],
                        "base_score": h["base_hybrid_score"],
                        "graph_boost": h["graph_boost"],
                        "graph_reason": h["graph_reason"],
                        "score": h["score"],
                    }
                    for h in on_hits[:5]
                ],
                "answer_graph_off": off_answer,
                "answer_graph_on": on_answer,
                "answer_changed": off_answer["answer_text"] != on_answer["answer_text"],
            }
        )

    # 4. ONLY NOW score frozen OFF vs ON outputs against reference passages (same Phase 2 rules)
    refs_by_query = {
        r["query_id"]: r["relevant_passages"]
        for r in _load_jsonl(config.RETRIEVAL_REFERENCES_PATH)
    }
    eval_res = evaluate_rankings(
        rankings_by_method={"hybrid_graph_off": off_runs, "hybrid_graph_on": on_runs},
        references_by_query=refs_by_query,
        k=5,
        overlap_threshold=0.25,
    )

    off_m = eval_res["methods"]["hybrid_graph_off"]
    on_m = eval_res["methods"]["hybrid_graph_on"]
    logger.info(
        "EVAL GRAPH OFF | Doc R@5=%.4f MRR@5=%.4f | Pas R@5=%.4f MRR@5=%.4f",
        off_m["mean_document_recall_at_5"],
        off_m["mean_document_mrr_at_5"],
        off_m["mean_passage_recall_at_5"],
        off_m["mean_passage_mrr_at_5"],
    )
    logger.info(
        "EVAL GRAPH ON  | Doc R@5=%.4f MRR@5=%.4f | Pas R@5=%.4f MRR@5=%.4f",
        on_m["mean_document_recall_at_5"],
        on_m["mean_document_mrr_at_5"],
        on_m["mean_passage_recall_at_5"],
        on_m["mean_passage_mrr_at_5"],
    )

    # Build plain-English per-query delta notes
    deltas: List[Dict[str, Any]] = []
    for off_pq, on_pq, sbs in zip(off_m["per_query"], on_m["per_query"], side_by_side):
        d_mrr_delta = round(on_pq["document_level"]["mrr_at_k"] - off_pq["document_level"]["mrr_at_k"], 4)
        p_mrr_delta = round(on_pq["passage_level"]["mrr_at_k"] - off_pq["passage_level"]["mrr_at_k"], 4)
        if p_mrr_delta > 0 or d_mrr_delta > 0:
            outcome = "improved"
        elif p_mrr_delta < 0 or d_mrr_delta < 0:
            outcome = "worse"
        else:
            outcome = "unchanged"
        deltas.append(
            {
                "query_id": off_pq["query_id"],
                "outcome": outcome,
                "doc_mrr_off": off_pq["document_level"]["mrr_at_k"],
                "doc_mrr_on": on_pq["document_level"]["mrr_at_k"],
                "doc_mrr_delta": d_mrr_delta,
                "passage_mrr_off": off_pq["passage_level"]["mrr_at_k"],
                "passage_mrr_on": on_pq["passage_level"]["mrr_at_k"],
                "passage_mrr_delta": p_mrr_delta,
                "passage_rank_off": off_pq["passage_level"]["first_relevant_rank"],
                "passage_rank_on": on_pq["passage_level"]["first_relevant_rank"],
                "answer_changed": sbs["answer_changed"],
                "paths_examined": sbs["graph_trace"]["examined_path_count"],
                "blocked_by_filter": sbs["graph_trace"]["blocked_by_filter_count"],
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    config.GRAPHRAG_COMPARISON_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "graph_test_queries": GRAPH_TEST_QUERIES,
                "graph_boost_weight": 0.008,
                "comparisons": side_by_side,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    config.GRAPHRAG_METRICS_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": elapsed,
                "rss_ram_mib": round(_ram_mib(), 1),
                "graph_metadata": meta_loaded,
                "verified_edge_offsets": verified_edges,
                "evaluation": eval_res,
                "per_query_deltas": deltas,
                "unsupported_or_ambiguous_audit": {
                    "ambiguous_or_skipped_count": len(meta_loaded["ambiguous_or_skipped_links"]),
                    "unconnected_documents": meta_loaded["unconnected_document_ids"],
                    "similar_name_pairs_kept_distinct": meta_loaded["similar_name_pairs_kept_distinct"],
                    "examples": meta_loaded["ambiguous_or_skipped_links"][:10],
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    logger.info("Saved GraphRAG artifacts & metrics in %.2fs", elapsed)
    logger.info("=== Vaidh Phase 3 Complete ===")


if __name__ == "__main__":
    main()
