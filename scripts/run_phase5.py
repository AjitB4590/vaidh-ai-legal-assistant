"""End-to-end Phase 5 runner (Task 4 Part 1: Dynamic Comparison & Claim Verification).

STRICT GUARANTEES:
- NEVER reads `review_example.json`.
- NEVER passes `reference_status` or `counterfactual_of` to `verify_claim`.
- C07 rejects Client B evidence without exposing ANY Client B private text.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.claims import score_claim_predictions, verify_claim
from src.comparison import compare_profiles, diff_response_versions, extract_payment_profile
from src.registry import DocumentRegistry


def _setup_logging() -> logging.Logger:
    config.ensure_dirs()
    logger = logging.getLogger("vaidh.phase5")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    fh = logging.FileHandler(config.PHASE5_LOG_PATH, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    t0 = time.perf_counter()
    logger = _setup_logging()
    logger.info("=== Vaidh Phase 5 (Task 4 Part 1: Comparison & Claim Checks) Start ===")

    # 1. Load Phase 1 registry & extracted documents (ZERO reference files read here!)
    registry = DocumentRegistry.load(config.REGISTRY_PATH)
    extracted_rows = _load_jsonl(config.EXTRACTED_DOCS_PATH)
    extracted_by_key = {(r["document_id"], r["version_id"], int(r["page"])): r for r in extracted_rows}

    corpus_by_id: Dict[str, Dict[str, Any]] = {}
    for row in _load_jsonl(config.CORPUS_DOCUMENTS_PATH):
        corpus_by_id[row["document_id"]] = row

    # 2. Dynamic extraction & comparison for Client A (petition vs v1, petition vs v2, v1 vs v2 diff)
    pet_rec = extracted_by_key[("matter-a-petition", "v1", 1)]
    r1_rec = extracted_by_key[("matter-a-response", "v1", 1)]
    r2_rec = extracted_by_key[("matter-a-response", "v2", 1)]

    pet_prof = extract_payment_profile(pet_rec, requesting_matter_id="matter-a")
    r1_prof = extract_payment_profile(r1_rec, requesting_matter_id="matter-a")
    r2_prof = extract_payment_profile(r2_rec, requesting_matter_id="matter-a")

    comp_v1 = compare_profiles(pet_prof, r1_prof)
    comp_v2 = compare_profiles(pet_prof, r2_prof)
    rev_diff = diff_response_versions(r1_prof, r2_prof)

    # Also verify old v1 citation still resolves with newer_version notice after activating v2 (in-memory)
    sim_reg = DocumentRegistry.load(config.REGISTRY_PATH)
    sim_reg.set_active_version("matter-a-response", "v2", matter_id="matter-a")
    old_v1_entry = sim_reg.get_document("matter-a-response", version_id="v1", requesting_matter_id="matter-a")
    active_entry = sim_reg.get_document("matter-a-response", requesting_matter_id="matter-a")

    comparison_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_mode": "dynamic_extraction_from_phase1_pdf_text_no_review_example_read",
        "petition_profile": pet_prof,
        "response_v1_profile": r1_prof,
        "response_v2_profile": r2_prof,
        "comparison_petition_vs_v1": comp_v1,
        "comparison_petition_vs_v2": comp_v2,
        "revision_diff_v1_to_v2": rev_diff,
        "revision_link_check": {
            "active_after_switch": f"{active_entry['document_id']}@{active_entry['version_id']}",
            "old_v1_still_opens": f"{old_v1_entry['document_id']}@{old_v1_entry['version_id']}",
            "old_v1_has_newer_version": old_v1_entry["has_newer_version"],
            "old_v1_newer_version_id": old_v1_entry["newer_version_id"],
        },
    }
    config.CLIENT_A_COMPARISON_PATH.write_text(
        json.dumps(comparison_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Client A dynamic comparison: pet(status=%s, amt=%s, date=%s) | v1(status=%s, amt=%s, date=%s) | v2(status=%s, amt=%s, date=%s)",
        pet_prof["payment_status"]["value"],
        pet_prof["amount_paid"]["value"],
        pet_prof["payment_date"]["status"],
        r1_prof["payment_status"]["value"],
        r1_prof["amount_paid"]["value"],
        r1_prof["payment_date"]["value"],
        r2_prof["payment_status"]["value"],
        r2_prof["amount_paid"]["value"],
        r2_prof["payment_date"]["value"],
    )

    # 3. Run Claim Checker on C01–C09 (strip reference_status & counterfactual_of BEFORE calling checker!)
    raw_claims = _load_jsonl(config.CLAIM_CHECKS_PATH)
    predictions: List[Dict[str, Any]] = []
    for row in raw_claims:
        pred = verify_claim(
            claim_id=row["claim_id"],
            matter_id=row["matter_id"],
            claim_text=row["claim"],
            cited_evidence=row["cited_evidence"],
            registry=registry,
            extracted_by_key=extracted_by_key,
            corpus_by_id=corpus_by_id,
        )
        predictions.append(pred)
        logger.info(
            "  [%s] decision=%-12s | code=%s",
            pred["claim_id"],
            pred["decision"],
            pred["reason_code"],
        )

    # Verify C07 zero Client B text leak programmatically!
    c07 = next(p for p in predictions if p["claim_id"] == "C07")
    c07_serialized = json.dumps(c07, ensure_ascii=False).lower()
    forbidden_b_tokens = ["malabar", "coastal", "b-lotus-963", "210,000", "320,000"]
    c07_leaks = [tok for tok in forbidden_b_tokens if tok in c07_serialized]
    assert not c07_leaks, f"CLIENT B LEAK DETECTED IN C07: {c07_leaks}"

    # Counterfactual check C03 vs C04 (same claim text, v1 -> v2!)
    c03 = next(p for p in predictions if p["claim_id"] == "C03")
    c04 = next(p for p in predictions if p["claim_id"] == "C04")
    counterfactual_check = {
        "fixed_claim_text": c03["claim"],
        "same_claim_text_verified": c03["claim"] == c04["claim"],
        "c03_v1_decision": c03["decision"],
        "c03_v1_reason": c03["reason"],
        "c04_v2_decision": c04["decision"],
        "c04_v2_reason": c04["reason"],
        "evidence_change_flipped_decision": c03["decision"] == "supported" and c04["decision"] == "unsupported",
    }

    # Save predictions BEFORE scoring
    config.CLAIM_RESULTS_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "reference_status_passed_to_checker": False,
                "c07_client_b_leak_check": {"passed": True, "checked_tokens": forbidden_b_tokens, "leaks": []},
                "counterfactual_c03_vs_c04": counterfactual_check,
                "predictions": predictions,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 4. ONLY NOW score predictions against reference_status
    score = score_claim_predictions(predictions, raw_claims)
    elapsed = round(time.perf_counter() - t0, 2)
    logger.info(
        "CLAIM EVAL (n=%d): Accuracy=%.2f%% (%d/%d) | FAR=%.2f%% (%d/%d) | Supported accepted=%d/%d | Counts=%s",
        score["total_claims"],
        score["accuracy_percent"],
        score["correct"],
        score["total_claims"],
        score["false_acceptance_rate_percent"],
        score["unsupported_wrongly_accepted"],
        score["unsupported_total"],
        score["supported_accepted"],
        score["supported_total"],
        score["decision_counts"],
    )

    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "comparison_summary": {
            "petition": {
                "payment_status": pet_prof["payment_status"]["value"],
                "amount_paid": pet_prof["amount_paid"]["value"],
                "payment_date": pet_prof["payment_date"]["status"],
            },
            "response_v1": {
                "payment_status": r1_prof["payment_status"]["value"],
                "amount_paid": r1_prof["amount_paid"]["value"],
                "payment_date": r1_prof["payment_date"]["value"],
            },
            "response_v2": {
                "payment_status": r2_prof["payment_status"]["value"],
                "amount_paid": r2_prof["amount_paid"]["value"],
                "payment_date": r2_prof["payment_date"]["value"],
            },
            "v1_to_v2_changed_fields": [c["field"] for c in rev_diff["changes"]],
        },
        "claim_verification_metrics": score,
        "counterfactual_c03_vs_c04": counterfactual_check,
        "c07_isolation_check": {"passed": True, "leaks": []},
        "limitations": [
            "Rule-based claim verification checks attribution phrases, omission markers, dispute markers, normalized amounts, dates, and public-vs-private scope; subtle paraphrases or unseen phrasing fall back to 'needs_review'.",
            "High accuracy on C01–C09 (9 synthetic cases) does not generalize automatically to arbitrary complex pleadings without an NLI/entailment cross-encoder check.",
            "A 'supported' decision confirms only that the cited document contains that party assertion — it does NOT establish that a bank payment occurred or constitute a court finding.",
            "Dynamic comparison relies on Phase 1 extracted text; OCR errors (e.g., Devanagari digit shifts) would affect downstream extraction on scanned Hindi filings.",
        ],
    }
    config.PHASE5_METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved Phase 5 metrics in %.2fs", elapsed)
    logger.info("=== Vaidh Phase 5 Complete ===")


if __name__ == "__main__":
    main()
