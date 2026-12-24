"""Pytest verification suite for Phase 3 (Task 2 Part 2: GraphRAG Experiment)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.graphrag import (
    GRAPH_RECORD_IDS,
    GRAPH_TEST_QUERIES,
    build_legal_graph,
    graph_expand_and_rerank,
    load_graph,
)


def test_graph_size_scope_and_no_private_docs():
    assert config.LEGAL_GRAPH_PATH.exists()
    g, meta = load_graph(config.LEGAL_GRAPH_PATH)
    assert 10 <= meta["selected_record_count"] <= 15
    assert meta["selected_record_count"] == 12
    assert len(meta["statutory_extracts"]) >= 1
    assert len(meta["judgments"]) >= 1
    assert meta["corpus_scope"] == "public_corpus_only"
    assert "statute-contract-extract" in meta["selected_document_ids"]

    for nid, attrs in g.nodes(data=True):
        assert not nid.startswith("doc:matter-")
        if attrs.get("node_type") == "document":
            assert attrs.get("corpus_scope") == "public_corpus"
            assert not attrs["document_id"].startswith("matter-")

    # Refuses private client document IDs explicitly
    with pytest.raises(PermissionError):
        build_legal_graph(
            config.CORPUS_DOCUMENTS_PATH,
            selected_doc_ids=GRAPH_RECORD_IDS[:11] + ["matter-a-petition"],
        )


def test_every_graph_edge_has_verbatim_source_evidence():
    g, _ = load_graph(config.LEGAL_GRAPH_PATH)
    assert g.number_of_edges() > 0

    originals = {}
    with config.CORPUS_DOCUMENTS_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                if d["document_id"] in set(GRAPH_RECORD_IDS):
                    originals[d["document_id"]] = d

    for u, v, attrs in g.edges(data=True):
        sdid = attrs["source_document_id"]
        assert sdid in originals
        orig = originals[sdid]
        assert attrs["text_sha256"] == orig["text_sha256"]
        s, e = attrs["offset_start"], attrs["offset_end"]
        assert 0 <= s < e <= len(orig["text"])
        assert orig["text"][s:e] == attrs["supporting_passage"]
        assert "interpretation_note" in attrs


def test_similar_names_not_merged():
    _, meta = load_graph(config.LEGAL_GRAPH_PATH)
    # The two Maula Bux records MUST stay as distinct document nodes
    g, _ = load_graph(config.LEGAL_GRAPH_PATH)
    assert "doc:sc-7e4e483983b04ca5" in g
    assert "doc:sc-26aa2adfaf277f30" in g
    assert any(
        set(pair) == {"sc-7e4e483983b04ca5", "sc-26aa2adfaf277f30"}
        for pair in meta["similar_name_pairs_kept_distinct"]
    )


def test_comparison_covers_q09_and_two_more_with_filter_compliance():
    comp = json.loads(config.GRAPHRAG_COMPARISON_PATH.read_text(encoding="utf-8"))
    assert comp["graph_test_queries"] == GRAPH_TEST_QUERIES
    assert "Q09" in comp["graph_test_queries"]
    assert len(comp["comparisons"]) == 3

    for item in comp["comparisons"]:
        qid = item["query_id"]
        filters = item["filters"]
        # Q09 must keep statute-contract-extract even though court/date are null
        if qid == "Q09":
            assert any(h["document_id"] == "statute-contract-extract" for h in item["graph_on_top5"])
        # Q01 must NOT bypass court/date filters to inject the statute into top5
        if qid == "Q01":
            assert filters["document_type"] is None and filters["decision_date_to"] == "2005-12-31"
            assert all(h["document_id"] != "statute-contract-extract" for h in item["graph_on_top5"])
            assert item["graph_trace"]["blocked_by_filter_count"] >= 1
        # Both OFF and ON answers exist and preserve citations when not abstained
        for key in ("answer_graph_off", "answer_graph_on"):
            ans = item[key]
            if not ans["abstained"]:
                assert len(ans["citations"]) >= 1
                assert 1 <= len(ans["sentences"]) <= 5


def test_metrics_file_and_private_scope_guard():
    metrics = json.loads(config.GRAPHRAG_METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["verified_edge_offsets"] == metrics["graph_metadata"]["edge_count"]
    for m_key in ("hybrid_graph_off", "hybrid_graph_on"):
        m = metrics["evaluation"]["methods"][m_key]
        assert m["num_queries"] == 3
        assert 0.0 <= m["mean_document_recall_at_5"] <= 1.0
        assert 0.0 <= m["mean_document_mrr_at_5"] <= 1.0
        assert 0.0 <= m["mean_passage_recall_at_5"] <= 1.0
        assert 0.0 <= m["mean_passage_mrr_at_5"] <= 1.0

    # Private scope bypass guard: graph expansion must NOT touch private queries
    g, _ = load_graph(config.LEGAL_GRAPH_PATH)
    res = graph_expand_and_rerank("Section 74", [], g, corpus_scope="private_matter")
    assert "skipped_reason" in res["graph_trace"]
