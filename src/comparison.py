"""Dynamic client document extraction and side-by-side comparison (Task 4 Part 1).

STRICT RULES:
- Extracts ALL values dynamically from actual PDF-extracted page text (`extracted_docs.jsonl`).
- NEVER hardcodes supplied amounts, dates, or party statements.
- NEVER reads `review_example.json` anywhere in this module.
- NEVER infers a missing payment date from an invoice date, due date, or certificate date,
  and NEVER borrows a date from another document.
- Enforces `matter_id` ownership so Client B cannot compare or inspect Client A's files.
- Labels every value as a party assertion, NOT a court finding.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

_CLEAN_WS_RE = re.compile(r"\s+")
_PARA_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+(?=[PRB]\d+\.)")

_AMOUNT_RE = re.compile(r"\b(?:INR|Rs\.?|₹)\s*([\d,]+(?:\.\d+)?)\b", re.IGNORECASE)
_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\b",
    re.IGNORECASE,
)
_MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_INVOICE_ID_RE = re.compile(r"\b(INV-\d{4}-\d+)\b")
_PO_ID_RE = re.compile(r"\b(PO-\d{4}-\d+)\b")
_TXN_REF_RE = re.compile(r"\b(TXN-[A-Z0-9-]+)\b")


def normalize_date_iso(text: str) -> Optional[str]:
    """Parse first 'DD Month YYYY' date string into ISO 'YYYY-MM-DD'."""
    m = _DATE_RE.search(_CLEAN_WS_RE.sub(" ", text))
    if not m:
        return None
    day, month_name, year = int(m.group(1)), m.group(2).lower(), int(m.group(3))
    month = _MONTH_MAP.get(month_name)
    if not month:
        return None
    try:
        return datetime(year, month, day).strftime("%Y-%m-%d")
    except ValueError:
        return None


def parse_all_dates_iso(text: str) -> List[str]:
    """Parse all 'DD Month YYYY' dates in normalized text into ISO strings."""
    norm = _CLEAN_WS_RE.sub(" ", text)
    out: List[str] = []
    for m in _DATE_RE.finditer(norm):
        day, month_name, year = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        month = _MONTH_MAP.get(month_name)
        if month:
            try:
                out.append(datetime(year, month, day).strftime("%Y-%m-%d"))
            except ValueError:
                pass
    return out


def parse_all_amounts_inr(text: str) -> List[int]:
    """Parse all INR/Rs. monetary values from text into integer amounts."""
    norm = _CLEAN_WS_RE.sub(" ", text)
    vals: List[int] = []
    for m in _AMOUNT_RE.finditer(norm):
        digits = m.group(1).replace(",", "")
        try:
            vals.append(int(round(float(digits))))
        except ValueError:
            pass
    return vals


def _split_sentences_exact(text: str) -> List[Tuple[str, int, int]]:
    """Split text into sentences preserving exact zero-based Unicode offsets."""
    spans: List[Tuple[str, int, int]] = []
    pos = 0
    for m in _PARA_SENT_RE.finditer(text):
        s, e = pos, m.start()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((text[s:e], s, e))
        pos = m.end()
    s, e = pos, len(text)
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    if e > s:
        spans.append((text[s:e], s, e))
    return spans


def _evidence_obj(doc_rec: Dict[str, Any], sentence_text: str, start: int, end: int) -> Dict[str, Any]:
    return {
        "document_id": doc_rec["document_id"],
        "version_id": doc_rec["version_id"],
        "matter_id": doc_rec.get("matter_id"),
        "page": doc_rec["page"],
        "offset_start": start,
        "offset_end": end,
        "exact_text": sentence_text,
        "offset_representation": doc_rec.get("offset_representation", "native_pdf_page_text"),
        "source_file": doc_rec["source_file"],
    }


def _infer_party_role(doc_rec: Dict[str, Any]) -> str:
    did = doc_rec["document_id"].lower()
    if "petition" in did:
        return "petitioner_assertion"
    if "response" in did:
        return "respondent_assertion"
    return "party_assertion"


def extract_payment_profile(
    doc_rec: Dict[str, Any],
    requesting_matter_id: str,
) -> Dict[str, Any]:
    """Dynamically extract payment status, amount paid/received, payment date & related claims."""
    if doc_rec.get("scope") == "private_client" and doc_rec.get("matter_id") != requesting_matter_id:
        raise PermissionError(
            f"Client isolation violation: matter '{requesting_matter_id}' cannot read "
            f"document '{doc_rec['document_id']}'."
        )

    text: str = doc_rec["selected_text"]
    sentences = _split_sentences_exact(text)
    party_role = _infer_party_role(doc_rec)

    payment_status: Dict[str, Any] = {"value": "not_stated", "status": "missing", "attributed_as": party_role, "evidence": None}
    amount_paid: Dict[str, Any] = {"value": None, "currency": "INR", "status": "missing", "attributed_as": party_role, "evidence": None}
    payment_date: Dict[str, Any] = {"value": None, "status": "missing", "attributed_as": party_role, "evidence": None}
    extra_claims: Dict[str, Any] = {
        "invoice_id": None,
        "purchase_order_id": None,
        "invoice_total_inr": None,
        "invoice_issue_date": None,
        "invoice_due_date": None,
        "balance_unpaid_inr": None,
        "payment_reference": None,
        "no_dues_certificate_date": None,
        "no_dues_certificate_stance": None,
        "court_finding_recorded": False,
    }

    for raw_sent, s_start, s_end in sentences:
        norm = _CLEAN_WS_RE.sub(" ", raw_sent)
        low = norm.lower()
        ev = _evidence_obj(doc_rec, raw_sent, s_start, s_end)

        # Strip optional leading paragraph marker like "P1. " / "R2. " when checking clean claims
        # while keeping original exact_text & offsets unchanged!
        if extra_claims["invoice_id"] is None:
            m_inv = _INVOICE_ID_RE.search(norm)
            if m_inv:
                extra_claims["invoice_id"] = {"value": m_inv.group(1), "evidence": ev}
        if extra_claims["purchase_order_id"] is None:
            m_po = _PO_ID_RE.search(norm)
            if m_po:
                extra_claims["purchase_order_id"] = {"value": m_po.group(1), "evidence": ev}
        if extra_claims["payment_reference"] is None:
            m_txn = _TXN_REF_RE.search(norm)
            if m_txn:
                extra_claims["payment_reference"] = {"value": m_txn.group(1), "evidence": ev}

        # Invoice total / issue date / due date (kept strictly SEPARATE from payment_date!)
        if "invoice" in low and ("is for" in low or "for inr" in low):
            amts = parse_all_amounts_inr(norm)
            if amts and extra_claims["invoice_total_inr"] is None:
                extra_claims["invoice_total_inr"] = {"value": amts[-1], "currency": "INR", "evidence": ev}
        if "issued on" in low and "invoice" in low:
            dt = normalize_date_iso(norm)
            if dt:
                extra_claims["invoice_issue_date"] = {"value": dt, "evidence": ev}
        if "due on" in low:
            m_due = re.search(r"due\s+on\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})", norm, re.I)
            if m_due:
                dt = normalize_date_iso(m_due.group(1))
                if dt:
                    extra_claims["invoice_due_date"] = {"value": dt, "evidence": ev}

        # Balance unpaid
        if "remains unpaid" in low:
            amts = parse_all_amounts_inr(norm)
            if amts:
                extra_claims["balance_unpaid_inr"] = {"value": amts[0], "currency": "INR", "evidence": ev}

        # No-dues certificate date & stance
        if "no-dues certificate" in low:
            dt = normalize_date_iso(norm)
            if dt and extra_claims["no_dues_certificate_date"] is None:
                extra_claims["no_dues_certificate_date"] = {"value": dt, "evidence": ev}
            if "demanded before" in low or "under pressure" in low:
                extra_claims["no_dues_certificate_stance"] = {"value": "alleged_demanded_under_pressure", "evidence": ev}
            elif "voluntarily" in low:
                extra_claims["no_dues_certificate_stance"] = {"value": "asserted_signed_voluntarily", "evidence": ev}
        if "disputes that the cert" in low:
            extra_claims["no_dues_certificate_stance"] = {"value": "disputed_voluntariness", "evidence": ev}

        # 1. PAYMENT STATUS (ignore explicit denials like "denies that the invoice was fully settled")
        if ("received only" in low or "partially paid" in low) and payment_status["status"] == "missing":
            payment_status = {
                "value": "partial_payment_asserted",
                "status": "stated",
                "attributed_as": party_role,
                "evidence": ev,
            }
        elif (
            ("payment was completed in full" in low or "paid in full" in low)
            and "denies" not in low
            and "not " not in low
            and payment_status["status"] == "missing"
        ):
            payment_status = {
                "value": "full_payment_asserted",
                "status": "stated",
                "attributed_as": party_role,
                "evidence": ev,
            }

        # 2. AMOUNT PAID / RECEIVED (skip invoice totals & "remains unpaid")
        is_paid_stmt = (
            ("received only" in low or "has received" in low or "was paid" in low or "paid on" in low)
            and "remains unpaid" not in low
            and "does not state the date" not in low
            and "invoice" not in low
        )
        if is_paid_stmt and amount_paid["status"] == "missing":
            amts = parse_all_amounts_inr(norm)
            if amts:
                amount_paid = {
                    "value": amts[0],
                    "currency": "INR",
                    "status": "stated",
                    "attributed_as": party_role,
                    "evidence": ev,
                }

        # 3. PAYMENT DATE (NEVER infer from invoice issue date, due date, or certificate date!)
        if re.search(r"\bdoes\s+not\s+state\s+the\s+date\b", low):
            payment_date = {
                "value": None,
                "status": "missing",
                "attributed_as": party_role,
                "reason": "Document explicitly states that the payment/receipt date is omitted.",
                "evidence": ev,
            }
        elif (
            re.search(r"\b(?:was\s+paid|paid|received)\s+on\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}\b", norm, re.I)
            and "invoice" not in low
            and "no-dues" not in low
            and "due on" not in low
            and "corrects the payment date" not in low
        ):
            dt = normalize_date_iso(norm)
            if dt and payment_date["status"] == "missing":
                payment_date = {
                    "value": dt,
                    "status": "stated",
                    "attributed_as": party_role,
                    "evidence": ev,
                }

        # Check explicit court finding statement
        if "no court finding" in low:
            extra_claims["court_finding_recorded"] = False

    return {
        "document_id": doc_rec["document_id"],
        "version_id": doc_rec["version_id"],
        "matter_id": doc_rec.get("matter_id"),
        "source_file": doc_rec["source_file"],
        "party_role": party_role,
        "payment_status": payment_status,
        "amount_paid": amount_paid,
        "payment_date": payment_date,
        "extra_claims": extra_claims,
        "disclaimer": "All values represent party assertions extracted from supplied text, NOT verified payments or court findings.",
    }


def compare_profiles(
    petition_profile: Dict[str, Any],
    response_profile: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare three payment fields side-by-side between petition and a selected response version."""
    fields_out: List[Dict[str, Any]] = []
    for field_name in ("payment_status", "amount_paid", "payment_date"):
        p_f = petition_profile[field_name]
        r_f = response_profile[field_name]
        pv, rv = p_f["value"], r_f["value"]

        if pv is None or p_f["status"] == "missing":
            if rv is None or r_f["status"] == "missing":
                status = "both_missing"
            else:
                status = "one_missing_one_asserted"
        elif rv is None or r_f["status"] == "missing":
            status = "one_missing_one_asserted"
        elif pv == rv:
            status = "aligned_party_assertions_no_court_finding"
        else:
            status = "conflicting_assertions_no_court_finding"

        fields_out.append(
            {
                "field": field_name,
                "petition": p_f,
                "response": r_f,
                "response_version_id": response_profile["version_id"],
                "comparison": status,
                "disagreement_flagged": status in ("conflicting_assertions_no_court_finding", "one_missing_one_asserted"),
            }
        )

    return {
        "matter_id": petition_profile["matter_id"],
        "petition_document": f"{petition_profile['document_id']}@{petition_profile['version_id']}",
        "response_document": f"{response_profile['document_id']}@{response_profile['version_id']}",
        "fields": fields_out,
        "no_dues_comparison": {
            "petition": petition_profile["extra_claims"].get("no_dues_certificate_stance"),
            "response": response_profile["extra_claims"].get("no_dues_certificate_stance"),
        },
        "disclaimer": (
            "Conflicting values are attributed to their respective parties. "
            "Missing receipt dates remain 'missing' and are never inferred from invoice/due dates."
        ),
    }


def diff_response_versions(v1_profile: Dict[str, Any], v2_profile: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize exact field changes between response_v1 and response_v2."""
    changes: List[Dict[str, Any]] = []
    for field_name in ("payment_status", "amount_paid", "payment_date"):
        a = v1_profile[field_name]
        b = v2_profile[field_name]
        if a["value"] != b["value"] or a["status"] != b["status"]:
            changes.append(
                {
                    "field": field_name,
                    "v1_value": a["value"],
                    "v2_value": b["value"],
                    "v1_evidence": a["evidence"],
                    "v2_evidence": b["evidence"],
                }
            )
    return {
        "document_id": v1_profile["document_id"],
        "from_version": v1_profile["version_id"],
        "to_version": v2_profile["version_id"],
        "changed_field_count": len(changes),
        "changes": changes,
        "old_citation_policy": (
            "Original v1 references remain tied to response_v1.pdf and display a notice "
            "that a newer revision (v2) exists."
        ),
    }
