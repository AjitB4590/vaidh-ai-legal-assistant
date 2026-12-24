"""Task 2 evaluation metrics: Recall@5 and MRR@5 (document-level & passage-overlap).

Matching rules are FIXED before comparison and applied identically across all methods:
1. Document-level: deduplicate ranked results by `document_id` preserving highest rank,
   take top K (=5), and match against unique known-positive reference `document_id`s.
2. Passage-level: require identical `document_id` AND `text_sha256`, and require
   character overlap `overlap_len / ref_len >= overlap_threshold` (default 0.25).
   Count each reference passage at most once.
"""

from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple


def _overlap_length(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def score_query_document_level(
    results: List[Dict[str, Any]],
    relevant_passages: List[Dict[str, Any]],
    k: int = 5,
) -> Dict[str, Any]:
    """Deduplicated document_id Recall@k and MRR@k."""
    rel_docs: Set[str] = {p["document_id"] for p in relevant_passages}
    seen_docs: List[str] = []
    for hit in results:
        did = hit["document_id"]
        if did not in seen_docs:
            seen_docs.append(did)
        if len(seen_docs) >= k:
            break

    matched = [d for d in seen_docs if d in rel_docs]
    first_rank = next((i + 1 for i, d in enumerate(seen_docs) if d in rel_docs), None)
    recall = (len(matched) / len(rel_docs)) if rel_docs else 0.0
    mrr = (1.0 / first_rank) if first_rank is not None else 0.0

    return {
        "top_k_doc_ids": seen_docs,
        "relevant_doc_ids": sorted(rel_docs),
        "matched_doc_ids": matched,
        "first_relevant_rank": first_rank,
        "recall_at_k": round(recall, 4),
        "mrr_at_k": round(mrr, 4),
    }


def score_query_passage_level(
    results: List[Dict[str, Any]],
    relevant_passages: List[Dict[str, Any]],
    k: int = 5,
    overlap_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Source-span overlap Recall@k and MRR@k (same doc_id + sha256 + >= threshold overlap)."""
    top_k = results[:k]
    matched_ref_indices: Set[int] = set()
    first_rank: int | None = None
    best_overlaps: Dict[int, float] = {}

    for rank, hit in enumerate(top_k, start=1):
        hit_matched = False
        for r_idx, ref in enumerate(relevant_passages):
            if hit["document_id"] != ref["document_id"]:
                continue
            if hit.get("text_sha256") != ref.get("text_sha256"):
                continue
            ref_len = max(1, int(ref["offset_end"]) - int(ref["offset_start"]))
            ov = _overlap_length(
                int(hit["offset_start"]),
                int(hit["offset_end"]),
                int(ref["offset_start"]),
                int(ref["offset_end"]),
            )
            ratio = ov / ref_len
            if ratio > best_overlaps.get(r_idx, 0.0):
                best_overlaps[r_idx] = ratio
            if ratio >= overlap_threshold:
                hit_matched = True
                matched_ref_indices.add(r_idx)
        if hit_matched and first_rank is None:
            first_rank = rank

    total_refs = len(relevant_passages)
    recall = (len(matched_ref_indices) / total_refs) if total_refs > 0 else 0.0
    mrr = (1.0 / first_rank) if first_rank is not None else 0.0

    return {
        "k": k,
        "overlap_threshold": overlap_threshold,
        "num_references": total_refs,
        "matched_reference_count": len(matched_ref_indices),
        "first_relevant_rank": first_rank,
        "best_overlap_ratios": {str(i): round(v, 4) for i, v in sorted(best_overlaps.items())},
        "recall_at_k": round(recall, 4),
        "mrr_at_k": round(mrr, 4),
    }


def evaluate_rankings(
    rankings_by_method: Dict[str, List[Dict[str, Any]]],
    references_by_query: Dict[str, List[Dict[str, Any]]],
    k: int = 5,
    overlap_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Compute per-query and mean Recall@k / MRR@k across all methods."""
    summary: Dict[str, Any] = {
        "matching_rules": {
            "document_level": f"deduplicated document_id match within top {k}",
            "passage_level": (
                f"same document_id + text_sha256 + overlap_len/ref_len >= {overlap_threshold:.2f} "
                f"within top {k}; each reference counted once"
            ),
        },
        "methods": {},
    }

    for method, query_runs in rankings_by_method.items():
        per_query: List[Dict[str, Any]] = []
        doc_recalls, doc_mrrs = [], []
        pas_recalls, pas_mrrs = [], []

        for run in query_runs:
            qid = run["query_id"]
            refs = references_by_query.get(qid, [])
            d_score = score_query_document_level(run["results"], refs, k=k)
            p_score = score_query_passage_level(
                run["results"], refs, k=k, overlap_threshold=overlap_threshold
            )
            doc_recalls.append(d_score["recall_at_k"])
            doc_mrrs.append(d_score["mrr_at_k"])
            pas_recalls.append(p_score["recall_at_k"])
            pas_mrrs.append(p_score["mrr_at_k"])
            per_query.append(
                {
                    "query_id": qid,
                    "top1_document_id": run["results"][0]["document_id"] if run["results"] else None,
                    "document_level": d_score,
                    "passage_level": p_score,
                    "filter_stats": run.get("filter_stats"),
                }
            )

        n = len(per_query) or 1
        summary["methods"][method] = {
            "num_queries": len(per_query),
            "mean_document_recall_at_5": round(sum(doc_recalls) / n, 4),
            "mean_document_mrr_at_5": round(sum(doc_mrrs) / n, 4),
            "mean_passage_recall_at_5": round(sum(pas_recalls) / n, 4),
            "mean_passage_mrr_at_5": round(sum(pas_mrrs) / n, 4),
            "per_query": per_query,
        }
    return summary
