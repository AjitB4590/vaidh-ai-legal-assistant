"""Pytest verification suite for Phase 2 (Task 2 Part 1: Legal Search & Cited RAG)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.rag_answer import derive_question_from_petition, generate_cited_answer
from src.retrieval import LegalSearchEngine, filter_chunks_with_stats, rrf_fuse, validate_scope_access


def test_index_artifacts_cover_all_5845_chunks_and_244_records():
    assert config.BM25_INDEX_PATH.exists()
    assert config.DENSE_INDEX_PATH.exists()
    assert config.DENSE_EMBEDDINGS_PATH.exists()
    assert config.INDEX_META_PATH.exists()

    meta = json.loads(config.INDEX_META_PATH.read_text(encoding="utf-8"))
    assert meta["coverage"]["corpus_records"] == 244
    assert meta["coverage"]["source_words"] == 1_000_000
    assert meta["coverage"]["total_chunks"] == 5845
    assert meta["sparse"]["num_chunks"] == 5845
    assert meta["dense"]["num_chunks"] == 5845
    assert meta["sparse"]["unique_document_ids"] == 244
    assert meta["dense"]["unique_document_ids"] == 244


def test_q10_dynamically_derived_and_fixed_across_methods():
    q10 = json.loads(config.Q10_DERIVED_PATH.read_text(encoding="utf-8"))
    assert q10["document_id"] == "matter-a-petition"
    assert q10["derived_question"].endswith("?")
    assert "no-dues" in q10["derived_question"].lower() or "certificate" in q10["derived_question"].lower()
    # Verify source sentence comes verbatim from extracted petition
    extracted = [json.loads(l) for l in config.EXTRACTED_DOCS_PATH.open(encoding="utf-8") if l.strip()]
    pet = next(r for r in extracted if r["document_id"] == "matter-a-petition")
    s, e = q10["source_offset_start"], q10["source_offset_end"]
    assert pet["selected_text"][s:e] == q10["source_sentence"]

    # Client B MUST be denied deriving from Client A's petition
    with pytest.raises(PermissionError):
        derive_question_from_petition(pet, requesting_matter_id="matter-b")

    # Exact same derived question used across Sparse, Dense, and Hybrid
    rankings = json.loads(config.TASK2_RANKINGS_PATH.read_text(encoding="utf-8"))["rankings"]
    used = {
        method: next(r["question_used"] for r in rankings[method] if r["query_id"] == "Q10")
        for method in ("sparse", "dense", "hybrid")
    }
    assert used["sparse"] == used["dense"] == used["hybrid"] == q10["derived_question"]


def test_all_q01_q10_ranked_and_filter_compliant():
    data = json.loads(config.TASK2_RANKINGS_PATH.read_text(encoding="utf-8"))
    queries = {
        q["query_id"]: q
        for q in (json.loads(l) for l in config.RETRIEVAL_QUERIES_PATH.open(encoding="utf-8") if l.strip())
    }
    assert set(data["rankings"].keys()) == {"sparse", "dense", "hybrid"}

    for method, runs in data["rankings"].items():
        qids = [r["query_id"] for r in runs]
        assert qids == [f"Q{i:02d}" for i in range(1, 11)], f"Missing queries in {method}"
        for run in runs:
            q_spec = queries[run["query_id"]]
            assert len(run["results"]) > 0
            assert len(run["results"]) <= 20
            for hit in run["results"]:
                # Strict public corpus scope (no private client docs ever!)
                assert hit["corpus_scope"] == "public_corpus"
                assert not hit["document_id"].startswith("matter-")
                # Metadata filter compliance
                if q_spec.get("court"):
                    assert hit["court"] == q_spec["court"]
                if q_spec.get("decision_date_to"):
                    assert hit["decision_date"] is not None
                    assert hit["decision_date"] <= q_spec["decision_date_to"]
                if q_spec.get("document_type"):
                    assert hit["document_type"] == q_spec["document_type"]

    # Q09 must retain statute-contract-extract despite null court/date metadata
    q09_h = next(r for r in data["rankings"]["hybrid"] if r["query_id"] == "Q09")
    assert any(h["document_id"] == "statute-contract-extract" for h in q09_h["results"][:5])


def test_cited_answers_and_abstention():
    ans_data = json.loads(config.TASK2_ANSWERS_PATH.read_text(encoding="utf-8"))
    assert len(ans_data["answers"]) == 10
    for entry in ans_data["answers"]:
        ans = entry["answer"]
        if not ans["abstained"]:
            assert 1 <= len(ans["sentences"]) <= 5
            assert len(ans["citations"]) >= 1
            for s in ans["sentences"]:
                assert any(c["citation_id"] == s["citation_id"] for c in ans["citations"])

    # Out-of-domain query must abstain cleanly
    assert ans_data["out_of_domain_abstention_check"]["answer"]["abstained"] is True


def test_task2_metrics_file_complete():
    metrics = json.loads(config.TASK2_METRICS_PATH.read_text(encoding="utf-8"))
    for method in ("sparse", "dense", "hybrid"):
        m = metrics["evaluation"]["methods"][method]
        assert m["num_queries"] == 10
        assert 0.0 <= m["mean_document_recall_at_5"] <= 1.0
        assert 0.0 <= m["mean_document_mrr_at_5"] <= 1.0
        assert 0.0 <= m["mean_passage_recall_at_5"] <= 1.0
        assert 0.0 <= m["mean_passage_mrr_at_5"] <= 1.0
    # Date & court filters actually excluded later-date judgments and missing-court statutes on Q01
    q01_f = metrics["metadata_filter_examples"]["Q01_date_cutoff_2005_12_31"]
    assert q01_f["excluded_after_date"] > 0
    assert q01_f["excluded_missing_court"] == 34
    # Q09 kept missing court/date statute chunks
    q09_f = metrics["metadata_filter_examples"]["Q09_null_court_and_date_statute"]
    assert q09_f["missing_court_kept"] > 0
    assert q09_f["missing_date_kept"] > 0


def test_scope_isolation_and_rrf_unit():
    # Cross-client access blocked
    with pytest.raises(PermissionError):
        validate_scope_access("private_matter", requesting_matter_id="matter-b", target_matter_id="matter-a")
    # Public access allowed
    validate_scope_access("public_corpus", requesting_matter_id="matter-b")
    # RRF promotes docs appearing near top of both lists
    fused = rrf_fuse([(10, 5.0), (20, 4.0)], [(20, 0.9), (30, 0.8)], k=60, top_n=3)
    assert fused[0][0] == 20
    # Abstention on empty results
    ab = generate_cited_answer("Section 74 penalty", [])
    assert ab["abstained"] is True
    # Filter null metadata rule
    sample = [
        {"court": "Supreme Court of India", "decision_date": "2000-01-01", "document_type": "judgment"},
        {"court": "Supreme Court of India", "decision_date": "2020-01-01", "document_type": "judgment"},
        {"court": None, "decision_date": None, "document_type": "statutory_extract"},
    ]
    allowed_date, st1 = filter_chunks_with_stats(sample, court="Supreme Court of India", decision_date_to="2005-12-31")
    assert allowed_date == [0]
    assert st1["excluded_after_date"] == 1 and st1["excluded_missing_court"] == 1
    allowed_statute, st2 = filter_chunks_with_stats(sample, court=None, decision_date_to=None, document_type="statutory_extract")
    assert allowed_statute == [2]
    assert st2["missing_court_kept"] == 1 and st2["missing_date_kept"] == 1
