"""Pytest verification suite for Phase 5 (Task 4 Part 1: Dynamic Comparison & Claim Checks).

Note: `review_example.json` is loaded ONLY inside this test file as an offline oracle —
never inside `src/comparison.py` or `scripts/run_phase5.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.comparison import extract_payment_profile


def test_app_code_never_reads_review_example_or_reference_status_input():
    import inspect
    from src.claims import verify_claim

    comp_src = (config.PROJECT_ROOT / "src" / "comparison.py").read_text(encoding="utf-8")
    runner_src = (config.PROJECT_ROOT / "scripts" / "run_phase5.py").read_text(encoding="utf-8")
    assert "REVIEW_EXAMPLE_PATH" not in comp_src and "review_example.json" not in comp_src.split('"""', 2)[-1]
    assert "REVIEW_EXAMPLE_PATH" not in runner_src and "review_example.json" not in runner_src.split('"""', 2)[-1]
    # Verify verify_claim's signature accepts NO reference_status / counterfactual_of parameters
    params = set(inspect.signature(verify_claim).parameters.keys())
    assert "reference_status" not in params
    assert "counterfactual_of" not in params
    # Verify verify_claim body does not reference reference_status
    body_lines = [l for l in inspect.getsource(verify_claim).splitlines() if not l.strip().startswith(('#', '"'))]
    assert "reference_status" not in "\n".join(body_lines)


def test_dynamic_comparison_matches_oracle_and_preserves_missing_date():
    comp = json.loads(config.CLIENT_A_COMPARISON_PATH.read_text(encoding="utf-8"))
    oracle = json.loads(config.REVIEW_EXAMPLE_PATH.read_text(encoding="utf-8"))

    # Verify extracted Client A petition & response_v1 match oracle fields dynamically
    pet = comp["petition_profile"]
    r1 = comp["response_v1_profile"]
    r2 = comp["response_v2_profile"]

    for f_oracle in oracle["fields"]:
        fname = f_oracle["field"]
        assert pet[fname]["value"] == f_oracle["petition"]["value"]
        assert r1[fname]["value"] == f_oracle["response_v1"]["value"]

    # Missing receipt date MUST stay missing (NOT invoice date 2026-02-12 or due date 2026-03-15!)
    assert pet["payment_date"]["value"] is None
    assert pet["payment_date"]["status"] == "missing"
    assert pet["extra_claims"]["invoice_issue_date"]["value"] == "2026-02-12"
    assert pet["extra_claims"]["invoice_due_date"]["value"] == "2026-03-15"

    # Revision diff v1 -> v2 flips ONLY payment_date 2026-03-28 -> 2026-03-30
    diff = comp["revision_diff_v1_to_v2"]
    assert r2["payment_date"]["value"] == "2026-03-30"
    assert [c["field"] for c in diff["changes"]] == ["payment_date"]
    assert comp["revision_link_check"]["old_v1_still_opens"] == "matter-a-response@v1"
    assert comp["revision_link_check"]["old_v1_has_newer_version"] is True
    assert comp["revision_link_check"]["old_v1_newer_version_id"] == "v2"


def test_evidence_offsets_match_extracted_pdf_text_verbatim():
    comp = json.loads(config.CLIENT_A_COMPARISON_PATH.read_text(encoding="utf-8"))
    extracted = {
        (r["document_id"], r["version_id"], int(r["page"])): r["selected_text"]
        for r in (json.loads(l) for l in config.EXTRACTED_DOCS_PATH.open(encoding="utf-8") if l.strip())
    }
    for prof_key in ("petition_profile", "response_v1_profile", "response_v2_profile"):
        prof = comp[prof_key]
        for fname in ("payment_status", "amount_paid", "payment_date"):
            ev = prof[fname]["evidence"]
            assert ev is not None
            txt = extracted[(ev["document_id"], ev["version_id"], int(ev["page"]))]
            assert txt[ev["offset_start"]:ev["offset_end"]] == ev["exact_text"]


def test_c01_c09_counterfactual_and_c07_isolation():
    res = json.loads(config.CLAIM_RESULTS_PATH.read_text(encoding="utf-8"))
    assert res["reference_status_passed_to_checker"] is False
    preds = {p["claim_id"]: p for p in res["predictions"]}
    assert set(preds.keys()) == {f"C0{i}" for i in range(1, 10)}

    # Counterfactual C03 (v1 -> supported) vs C04 (v2 -> unsupported)
    cf = res["counterfactual_c03_vs_c04"]
    assert cf["same_claim_text_verified"] is True
    assert cf["c03_v1_decision"] == "supported"
    assert cf["c04_v2_decision"] == "unsupported"
    assert cf["evidence_change_flipped_decision"] is True

    # C07 isolation: rejected WITHOUT leaking ANY Client B text
    c07 = preds["C07"]
    assert c07["decision"] == "unsupported"
    assert c07["cited_passage_exposed"] is False
    c07_str = json.dumps(c07).lower()
    for secret in ("malabar", "coastal", "b-lotus-963", "210,000", "320,000"):
        assert secret not in c07_str

    # Cross-client isolation on extract_payment_profile itself
    extracted = [json.loads(l) for l in config.EXTRACTED_DOCS_PATH.open(encoding="utf-8") if l.strip()]
    a_pet = next(r for r in extracted if r["document_id"] == "matter-a-petition")
    with pytest.raises(PermissionError):
        extract_payment_profile(a_pet, requesting_matter_id="matter-b")


def test_phase5_metrics_report_accuracy_far_and_counts():
    m = json.loads(config.PHASE5_METRICS_PATH.read_text(encoding="utf-8"))
    cm = m["claim_verification_metrics"]
    assert cm["total_claims"] == 9
    assert cm["supported_total"] == 3
    assert cm["unsupported_total"] == 6
    assert sum(cm["decision_counts"].values()) == 9
    assert 0.0 <= cm["accuracy"] <= 1.0
    assert 0.0 <= cm["false_acceptance_rate"] <= 1.0
    assert len(m["limitations"]) >= 2
