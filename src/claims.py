"""Content-aware Claim Verification Engine (Task 4 Part 1).

Decisions:
- `supported`    : Cited permitted passage backs the claim (with correct attribution!).
- `unsupported`  : Cited passage contradicts, omits, over-attributes (e.g., party assertion
                   phrased as a court finding), is a public authority unrelated to private
                   payment facts, or belongs to another client matter.
- `needs_review` : Content cannot be reliably resolved automatically.

STRICT RULES:
- NEVER receives or reads `reference_status` or `counterfactual_of`.
- Enforces `matter_id` isolation BEFORE reading or returning any private passage content!
- C07 (Client B evidence requested for Matter A) MUST be rejected without exposing ANY
  Client B text.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .comparison import parse_all_amounts_inr, parse_all_dates_iso
from .registry import DocumentRegistry

_CLEAN_WS_RE = re.compile(r"\s+")

_PARTY_ATTR_RE = re.compile(
    r"\b(?:petitioner|respondent|reply|petition|party)\s+(?:asserts?|says?|states?|alleges?|claims?|contends?)\b",
    re.IGNORECASE,
)
_COURT_FINDING_RE = re.compile(
    r"\b(?:the\s+court\s+found|court\s+established|court\s+held|held\s+by\s+the\s+court|tribunal\s+found)\b",
    re.IGNORECASE,
)
_PASSAGE_PARTY_ONLY_RE = re.compile(
    r"\b(?:the\s+petitioner\s+says|the\s+respondent\s+says|it\s+states\s+that|it\s+says|asserts|alleges)\b",
    re.IGNORECASE,
)
_PASSAGE_COURT_FINDING_RE = re.compile(
    r"\b(?:we\s+find|this\s+court\s+finds|it\s+is\s+held|we\s+hold|court\s+decreed)\b",
    re.IGNORECASE,
)
_ESTABLISHES_RE = re.compile(r"\b(?:establishes?\s+that|proves?\s+that|confirms?\s+that)\b", re.IGNORECASE)
_OMISSION_RE = re.compile(r"\b(?:does\s+not\s+state|not\s+recorded|not\s+stated|omits?|missing)\b", re.IGNORECASE)
_AGREEMENT_CLAIM_RE = re.compile(r"\b(?:parties\s+agree|both\s+parties\s+agree|undisputed\s+that)\b", re.IGNORECASE)
_DISPUTE_PASSAGE_RE = re.compile(r"\b(?:disputes?|denies?|denied|contested|under\s+pressure)\b", re.IGNORECASE)
_PRIVATE_PAYMENT_FACT_RE = re.compile(
    r"\b(?:paid|received|payment|invoice|aster\s+components|horizon\s+assemblies|malabar\s+trading|coastal\s+devices|inv-\d{4}-\d+)\b",
    re.IGNORECASE,
)


def _resolve_evidence_text(
    cited_evidence: Dict[str, Any],
    requesting_matter_id: str,
    registry: DocumentRegistry,
    extracted_by_key: Dict[tuple, Dict[str, Any]],
    corpus_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Resolve cited evidence text from our own persisted artifacts while enforcing client scope.

    Returns dict: {"allowed": bool, "error": str|None, "doc_scope": str, "text": str|None, "newer_version": str|None}.
    NEVER returns private text if access is denied!
    """
    doc_id = cited_evidence["document_id"]
    version_id = cited_evidence.get("version_id")

    # 1. Check private document registry first (strict PermissionError isolation!)
    if any(e["document_id"] == doc_id for e in registry.entries):
        try:
            entry = registry.get_document(
                document_id=doc_id,
                version_id=version_id,
                requesting_matter_id=requesting_matter_id,
            )
        except PermissionError:
            return {
                "allowed": False,
                "error": "wrong_matter_access_denied",
                "doc_scope": "private_client",
                "text": None,
                "newer_version": None,
            }

        page = int(cited_evidence.get("page", 1))
        rec = extracted_by_key.get((doc_id, entry["version_id"], page))
        if rec is None:
            return {
                "allowed": False,
                "error": "extracted_page_not_found",
                "doc_scope": entry["scope"],
                "text": None,
                "newer_version": entry.get("newer_version_id"),
            }
        full_text = rec["selected_text"]
        s = int(cited_evidence["offset_start"])
        e = int(cited_evidence["offset_end"])
        snippet = full_text[s:e] if (0 <= s < e <= len(full_text)) else cited_evidence.get("exact_text", "")
        return {
            "allowed": True,
            "error": None,
            "doc_scope": entry["scope"],
            "document_type": entry.get("document_type", "client_document"),
            "version_id": entry["version_id"],
            "has_newer_version": bool(entry.get("has_newer_version", False)),
            "newer_version": entry.get("newer_version_id"),
            "text": snippet,
        }

    # 2. Check shared public corpus (accessible to all matters)
    corpus_doc = corpus_by_id.get(doc_id)
    if corpus_doc is not None:
        full_text = corpus_doc["text"]
        s = int(cited_evidence["offset_start"])
        e = int(cited_evidence["offset_end"])
        snippet = full_text[s:e] if (0 <= s < e <= len(full_text)) else ""
        return {
            "allowed": True,
            "error": None,
            "doc_scope": "shared_public",
            "document_type": corpus_doc.get("document_type", "public_corpus"),
            "version_id": corpus_doc.get("text_sha256", "")[:12],
            "has_newer_version": False,
            "newer_version": None,
            "text": snippet,
        }

    return {
        "allowed": False,
        "error": "cited_document_not_found",
        "doc_scope": "unknown",
        "text": None,
        "newer_version": None,
    }


def verify_claim(
    claim_id: str,
    matter_id: str,
    claim_text: str,
    cited_evidence: Dict[str, Any],
    registry: DocumentRegistry,
    extracted_by_key: Dict[tuple, Dict[str, Any]],
    corpus_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Check one claim strictly against its permitted cited passage (NO reference_status input!)."""
    doc_id = cited_evidence["document_id"]
    ver_id = cited_evidence.get("version_id")

    resolved = _resolve_evidence_text(
        cited_evidence=cited_evidence,
        requesting_matter_id=matter_id,
        registry=registry,
        extracted_by_key=extracted_by_key,
        corpus_by_id=corpus_by_id,
    )

    # Gate 1: Client isolation / access control (zero private text leaked!)
    if not resolved["allowed"]:
        if resolved["error"] == "wrong_matter_access_denied":
            return {
                "claim_id": claim_id,
                "matter_id": matter_id,
                "claim": claim_text,
                "cited_document_id": doc_id,
                "cited_version_id": ver_id,
                "decision": "unsupported",
                "reason_code": "wrong_matter_evidence_blocked",
                "reason": (
                    f"Access denied: cited source '{doc_id}' belongs to a different client matter. "
                    "Evidence was rejected without exposing any private text."
                ),
                "cited_passage_exposed": False,
                "has_newer_version": False,
                "newer_version_id": None,
            }
        return {
            "claim_id": claim_id,
            "matter_id": matter_id,
            "claim": claim_text,
            "cited_document_id": doc_id,
            "cited_version_id": ver_id,
            "decision": "needs_review",
            "reason_code": resolved["error"],
            "reason": f"Could not resolve cited evidence '{doc_id}': {resolved['error']}.",
            "cited_passage_exposed": False,
            "has_newer_version": False,
            "newer_version_id": None,
        }

    passage_raw = resolved["text"] or ""
    passage_norm = _CLEAN_WS_RE.sub(" ", passage_raw).strip()
    claim_norm = _CLEAN_WS_RE.sub(" ", claim_text).strip()
    has_newer = bool(resolved.get("has_newer_version", False))
    newer_ver = resolved.get("newer_version")

    def _result(decision: str, code: str, reason: str) -> Dict[str, Any]:
        return {
            "claim_id": claim_id,
            "matter_id": matter_id,
            "claim": claim_text,
            "cited_document_id": doc_id,
            "cited_version_id": resolved.get("version_id", ver_id),
            "cited_doc_scope": resolved["doc_scope"],
            "decision": decision,
            "reason_code": code,
            "reason": reason,
            "cited_passage_exposed": True,
            "cited_passage_preview": passage_norm,
            "has_newer_version": has_newer,
            "newer_version_id": newer_ver,
            "caveat": (
                "A 'supported' party assertion confirms the cited document contains that statement; "
                "it does NOT prove the payment occurred or constitute a court finding."
                if decision == "supported"
                else None
            ),
        }

    # Gate 2: Public legal authority cited for specific private-party payment facts
    if resolved["doc_scope"] == "shared_public" and _PRIVATE_PAYMENT_FACT_RE.search(claim_norm):
        claim_amts = parse_all_amounts_inr(claim_norm)
        claim_dates = parse_all_dates_iso(claim_norm)
        p_amts = set(parse_all_amounts_inr(passage_norm))
        p_dates = set(parse_all_dates_iso(passage_norm))
        p_low = passage_norm.lower()
        # Check if the private party names / amounts / dates actually occur in the public authority
        party_hits = sum(
            1 for name in ("aster components", "horizon assemblies", "malabar trading", "coastal devices")
            if name in claim_norm.lower() and name in p_low
        )
        amt_missing = any(a not in p_amts for a in claim_amts)
        date_missing = any(d not in p_dates for d in claim_dates)
        if party_hits == 0 and (amt_missing or date_missing or claim_amts or claim_dates):
            return _result(
                "unsupported",
                "public_authority_does_not_establish_private_fact",
                (
                    f"Cited passage is from public authority '{doc_id}' and does not mention the "
                    "claimed private parties, amount, or payment date. General legal authority cannot "
                    "establish that a private payment occurred."
                ),
            )

    # Gate 3: Attribution error — claim asserts a COURT FINDING from a party-assertion passage
    if _COURT_FINDING_RE.search(claim_norm):
        if _PASSAGE_PARTY_ONLY_RE.search(passage_norm) and not _PASSAGE_COURT_FINDING_RE.search(passage_norm):
            return _result(
                "unsupported",
                "unsupported_attribution_party_vs_court",
                (
                    "Claim states a court finding, but the cited passage records only a party's "
                    "assertion ('says'/'states'), not a judicial determination."
                ),
            )

    # Gate 4: Agreement claim vs explicit dispute/denial in passage
    if _AGREEMENT_CLAIM_RE.search(claim_norm) and _DISPUTE_PASSAGE_RE.search(passage_norm):
        return _result(
            "unsupported",
            "unsupported_conflicting_accounts_disputed",
            (
                "Claim asserts mutual party agreement, but the cited passage expressly disputes "
                "or denies that point."
            ),
        )

    # Gate 5: Missing information — passage explicitly states info is omitted/not stated
    if _OMISSION_RE.search(passage_norm):
        claim_dates = parse_all_dates_iso(claim_norm)
        if _ESTABLISHES_RE.search(claim_norm) or claim_dates:
            return _result(
                "unsupported",
                "unsupported_missing_information",
                (
                    "Cited passage explicitly states the requested fact/date is omitted or not stated; "
                    "it cannot establish the asserted value."
                ),
            )

    # Gate 6: Amount & Date content check (catches counterfactual v1 -> v2 date change!)
    claim_amts = parse_all_amounts_inr(claim_norm)
    passage_amts = parse_all_amounts_inr(passage_norm)
    claim_dates = parse_all_dates_iso(claim_norm)
    passage_dates = parse_all_dates_iso(passage_norm)

    for ca in claim_amts:
        if ca not in passage_amts:
            return _result(
                "unsupported",
                "amount_mismatch",
                f"Claim asserts INR {ca:,}, which does not match amounts in cited passage ({passage_amts}).",
            )

    for cd in claim_dates:
        if cd not in passage_dates:
            return _result(
                "unsupported",
                "date_mismatch_or_changed_text",
                (
                    f"Claim asserts date {cd}, which is contradicted by / absent from cited passage "
                    f"'{doc_id}@{resolved.get('version_id', ver_id)}' (dates found: {passage_dates})."
                ),
            )

    # Gate 7: Supported as party assertion when properly attributed and key values match
    if _PARTY_ATTR_RE.search(claim_norm) and _PASSAGE_PARTY_ONLY_RE.search(passage_norm):
        # Verify direction of payment/receipt verb consistency ("only INR X" / "received" / "paid")
        c_low, p_low = claim_norm.lower(), passage_norm.lower()
        verb_ok = (
            ("received" in c_low and "received" in p_low)
            or ("paid" in c_low and "paid" in p_low)
        )
        if verb_ok and (not claim_amts or all(a in passage_amts for a in claim_amts)) and (
            not claim_dates or all(d in passage_dates for d in claim_dates)
        ):
            newer_note = (
                f" Note: this citation points to version '{resolved['version_id']}', "
                f"and a newer copy ('{newer_ver}') exists."
                if has_newer
                else ""
            )
            return _result(
                "supported",
                "supported_as_party_assertion",
                (
                    "Cited passage explicitly attributes the matching statement/amount/date to that party."
                    + newer_note
                ),
            )

    # Fallback: ambiguous case that automated checks cannot safely accept or reject
    return _result(
        "needs_review",
        "ambiguous_requires_human_review",
        "Automated content checks could not definitively confirm or refute the claim against the cited passage.",
    )


def score_claim_predictions(
    predictions: List[Dict[str, Any]],
    reference_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Score predictions against reference_status AFTER prediction (never fed into checker!).

    Per Assignment PDF p.11:
    - 'supported_as_party_assertion' -> expected 'supported'
    - All other reference statuses   -> expected 'unsupported'
    - 'needs_review' counts in the accuracy denominator as NOT correct, reported separately.
    """
    ref_map = {r["claim_id"]: r["reference_status"] for r in reference_rows}
    total = len(predictions)
    decision_counts = {"supported": 0, "unsupported": 0, "needs_review": 0}
    sup_total = 0
    sup_accepted = 0
    unsup_total = 0
    unsup_rejected = 0
    unsup_wrongly_accepted = 0
    correct = 0
    per_claim: List[Dict[str, Any]] = []

    for pred in predictions:
        cid = pred["claim_id"]
        ref_status = ref_map[cid]
        expected = "supported" if ref_status == "supported_as_party_assertion" else "unsupported"
        got = pred["decision"]
        decision_counts[got] = decision_counts.get(got, 0) + 1

        is_correct = got == expected
        if is_correct:
            correct += 1

        if expected == "supported":
            sup_total += 1
            if got == "supported":
                sup_accepted += 1
        else:
            unsup_total += 1
            if got == "unsupported":
                unsup_rejected += 1
            elif got == "supported":
                unsup_wrongly_accepted += 1

        per_claim.append(
            {
                "claim_id": cid,
                "predicted": got,
                "expected_binary": expected,
                "reference_status": ref_status,
                "correct": is_correct,
                "reason_code": pred["reason_code"],
            }
        )

    accuracy = (correct / total) if total > 0 else 0.0
    far = (unsup_wrongly_accepted / unsup_total) if unsup_total > 0 else 0.0
    return {
        "total_claims": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "accuracy_percent": round(accuracy * 100.0, 2),
        "false_acceptance_rate": round(far, 4),
        "false_acceptance_rate_percent": round(far * 100.0, 2),
        "supported_total": sup_total,
        "supported_accepted": sup_accepted,
        "unsupported_total": unsup_total,
        "unsupported_rejected": unsup_rejected,
        "unsupported_wrongly_accepted": unsup_wrongly_accepted,
        "decision_counts": decision_counts,
        "per_claim": per_claim,
    }
