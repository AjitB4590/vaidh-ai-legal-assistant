"""Pytest verification suite for Phase 6 (Task 4 Part 2: Meeting Classifier & Client A Minutes)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.meetings import generate_client_a_minutes


def test_checkpoints_predictions_and_metrics_exist():
    assert (config.MEETING_BASELINE_CKPT_DIR / "config.json").exists()
    assert (config.MEETING_TRAINED_CKPT_DIR / "config.json").exists()
    assert config.MEETING_BASELINE_PREDS_PATH.exists()
    assert config.MEETING_TRAINED_PREDS_PATH.exists()
    assert config.CLIENT_A_MINUTES_PATH.exists()
    assert config.PHASE6_METRICS_PATH.exists()
    assert config.PHASE6_LOG_PATH.exists()


def test_exact_splits_client_a_excluded_and_337_eval_spans():
    m = json.loads(config.PHASE6_METRICS_PATH.read_text(encoding="utf-8"))
    sc = m["split_counts"]
    assert sc["train_meetings"] == 80 and sc["train_spans"] == 3893
    assert sc["dev_meetings"] == 10 and sc["dev_spans"] == 316
    assert sc["public_eval_meetings"] == 10 and sc["public_eval_spans"] == 337
    assert sc["client_a_in_train_or_dev"] is False

    bp = json.loads(config.MEETING_BASELINE_PREDS_PATH.read_text(encoding="utf-8"))
    tp = json.loads(config.MEETING_TRAINED_PREDS_PATH.read_text(encoding="utf-8"))
    assert len(bp["predictions"]) == 337
    assert len(tp["predictions"]) == 337
    # Exact same spans evaluated in baseline vs fine-tuned
    b_ids = [(r["meeting_id"], r["span_id"]) for r in bp["predictions"]]
    t_ids = [(r["meeting_id"], r["span_id"]) for r in tp["predictions"]]
    assert b_ids == t_ids


def test_macro_f1_all_12_labels_and_improvement():
    m = json.loads(config.PHASE6_METRICS_PATH.read_text(encoding="utf-8"))
    comp = m["public_eval_comparison"]
    assert len(m["architecture_and_training"]["label_order"]) == 12
    assert len(comp["baseline"]["per_class"]) == 12
    assert len(comp["trained"]["per_class"]) == 12
    # Check exact equal average of 12 per-class F1 scores
    for key in ("baseline", "trained"):
        avg = sum(c["f1"] for c in comp[key]["per_class"]) / 12.0
        assert abs(avg - comp[key]["macro_f1"]) < 0.002
    assert comp["trained_macro_f1"] > comp["baseline_macro_f1"]


def test_client_a_minutes_citations_safeguards_and_isolation():
    minutes = json.loads(config.CLIENT_A_MINUTES_PATH.read_text(encoding="utf-8"))
    assert minutes["matter_id"] == "matter-a"
    assert minutes["generated_from"] == "fine_tuned_minilm_l6_predicted_roles_only"

    # Verify every minute entry has exact transcript offsets matching client_a_meeting.txt
    txt = (config.PACK_ROOT / minutes["source_file"]).read_text(encoding="utf-8")
    for sec_name, entries in minutes["sections"].items():
        for e in entries:
            c = e["citation"]
            assert txt[c["offset_start"]:c["offset_end"]] == c["source_text"], f"Offset mismatch in {sec_name}"

    # Verify [M09] unassigned certificate request keeps assignee & deadline as "Not stated"
    m09_actions = [a for a in minutes["sections"]["pending_actions"] if a["citation"]["turn_id"] == "M09"]
    for a in m09_actions:
        assert a["assignee"] == "Not stated"
        assert a["deadline"] == "Not stated"

    # Verify [M10-M11] demand letter is NOT turned into an active task
    for a in minutes["sections"]["pending_actions"]:
        assert "demand letter" not in a["action"].lower()

    # Verify Client B cannot access Client A's minutes generator
    with pytest.raises(PermissionError):
        generate_client_a_minutes(
            predicted_spans=minutes["all_predicted_spans"],
            transcript_text=txt,
            meeting_meta={"meeting_id": "matter-a-meeting", "matter_id": "matter-a", "source_file": minutes["source_file"]},
            requesting_matter_id="matter-b",
        )
