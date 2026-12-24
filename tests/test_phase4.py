"""Pytest verification suite for Phase 4 (Task 3: Passage Reranker & Ablation)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.reranker import load_reranker_checkpoint


def test_curated_dataset_size_and_structure():
    assert config.RERANKER_PAIRS_PATH.exists()
    rows = [json.loads(l) for l in config.RERANKER_PAIRS_PATH.open(encoding="utf-8") if l.strip()]
    assert len(rows) >= 60
    assert len(rows) == 80

    qids = {r["question_id"] for r in rows}
    fams = {r["case_family_id"] for r in rows}
    assert len(qids) >= 10
    assert len(fams) >= 5

    # Every question has positives, hard negatives, and random negatives
    for qid in qids:
        sub = [r for r in rows if r["question_id"] == qid]
        types = {r["sample_type"] for r in sub}
        assert types == {"positive", "hard_negative", "random_negative"}
        assert all(r["reason"] and r["exact_passage"] for r in sub)


def test_zero_leakage_audit_passed():
    audit = json.loads(config.RERANKER_LEAKAGE_AUDIT_PATH.read_text(encoding="utf-8"))
    assert audit["passed"] is True
    assert audit["violation_count"] == 0
    assert audit["train_questions"] >= 10
    assert audit["val_questions"] >= 3
    assert len(audit["val_case_families"]) >= 2
    assert audit["train_val_family_overlap"] == []
    assert audit["train_val_document_overlap"] == []


def test_both_frozen_checkpoints_exist_and_load():
    for ckpt_dir, expected_neg in (
        (config.RERANKER_A_DIR, "hard_negative"),
        (config.RERANKER_B_DIR, "random_negative"),
    ):
        assert (ckpt_dir / "model.pt").exists()
        model, cfg = load_reranker_checkpoint(ckpt_dir)
        assert cfg["negative_type"] == expected_neg
        assert cfg["frozen_before_public_eval"] is True
        assert model.input_dim == 774


def test_same_frozen_hybrid_pool_used_across_all_three_orders():
    data = json.loads(config.RERANKER_RANKINGS_PATH.read_text(encoding="utf-8"))
    assert data["pool_policy"] == "exact_frozen_phase2_hybrid_top20_no_gold_injection"
    r = data["rankings"]
    assert set(r.keys()) == {
        "hybrid_baseline",
        "hybrid_plus_config_a_hard_neg",
        "hybrid_plus_config_b_random_neg",
    }
    phase2_h = json.loads(config.TASK2_RANKINGS_PATH.read_text(encoding="utf-8"))["rankings"]["hybrid"]
    for i in range(10):
        qid = phase2_h[i]["query_id"]
        base_pool_ids = {h["chunk_id"] for h in phase2_h[i]["results"]}
        for key in r:
            run = next(x for x in r[key] if x["query_id"] == qid)
            assert {h["chunk_id"] for h in run["results"]} == base_pool_ids
            assert len(run["results"]) <= 20


def test_metrics_report_both_recall_and_mrr_and_val_selection():
    m = json.loads(config.RERANKER_METRICS_PATH.read_text(encoding="utf-8"))
    assert m["validation_tuning"]["preferred_config"] in {"config_a_hard_neg", "config_b_random_neg"}
    assert m["dataset_summary"]["leakage_audit_passed"] is True
    for key in (
        "hybrid_baseline",
        "hybrid_plus_config_a_hard_neg",
        "hybrid_plus_config_b_random_neg",
    ):
        ev = m["public_evaluation"]["methods"][key]
        assert ev["num_queries"] == 10
        for field in (
            "mean_document_recall_at_5",
            "mean_document_mrr_at_5",
            "mean_passage_recall_at_5",
            "mean_passage_mrr_at_5",
        ):
            assert 0.0 <= ev[field] <= 1.0
    # Training loss genuinely decreased from epoch 1 to final epoch for both configs
    logs = m["final_training_logs"]
    assert logs["config_a_hard_neg_last5"][-1]["train_ranknet_loss"] < logs["config_a_hard_neg_epoch1"]["train_ranknet_loss"]
    assert logs["config_b_random_neg_last5"][-1]["train_ranknet_loss"] < logs["config_b_random_neg_epoch1"]["train_ranknet_loss"]
