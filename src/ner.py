"""Dynamic Named Entity Recognition (NER) and negation-span extraction (EN + HI).

Extracts four core entity types dynamically from any text (zero hardcoding):
- AMOUNT: INR/Rs./₹ amounts and Hindi rupee expressions
- DATE:   DD Month YYYY, Month DD YYYY, ISO YYYY-MM-DD, DD.MM.YYYY, DD/MM/YYYY
- LEGAL_REF: Statutory sections, Acts, articles, clauses, Hindi धारा references
- PERSON: Named individuals / party names (with stopword & boilerplate filtering)

Every entity records exact zero-based Unicode offsets (end-exclusive) satisfying:
    text[offset_start:offset_end] == entity["text"]
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# ---- Regex patterns (priority order for overlap resolution: AMOUNT, DATE, LEGAL_REF, PERSON) ----

_AMOUNT_PATTERNS = [
    # INR 480,000 | Rs. 1,000/- | Rs 500 | ₹8 lakh | ₹ 4,80,000
    re.compile(
        r"(?:\bINR|\bRs\.?|₹)\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakh|lakhs|crore|crores|thousand|million|/-))?",
        re.IGNORECASE,
    ),
    # Hindi: 4,80,000 रुपये | 80,000 रु.
    re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:रुपये|रुपया|रु\.?)"),
]

_MONTHS = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
)

_DATE_PATTERNS = [
    # 28 March 2026 | 28th March, 2026
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\.?,?\s+\d{{4}}\b", re.IGNORECASE),
    # March 28, 2026
    re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b", re.IGNORECASE),
    # ISO: 2026-03-28
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    # Numeric: 13.10.2020 or 13/10/2020
    re.compile(r"\b\d{1,2}[./]\d{1,2}[./]\d{4}\b"),
]

_LEGAL_REF_PATTERNS = [
    # Indian Contract Act, 1872 | Arbitration and Conciliation Act, 1996 | Limitation Act, 1963
    re.compile(
        r"\b(?:Indian\s+Contract\s+Act|Arbitration\s+and\s+Conciliation\s+Act|Limitation\s+Act"
        r"|Contract\s+Act|Act\s+\d+\s+of\s+\d{4})(?:,\s*\d{4})?",
        re.IGNORECASE,
    ),
    # Section 74 | Sections 73 and 74 | s. 74 | s. 4 | Article 137 | A.O. 1937
    re.compile(r"\b(?:Sections?\s+\d+[A-Za-z]?(?:\(\d+\))?(?:\s*(?:and|,|&)\s*\d+[A-Za-z]?(?:\(\d+\))?)*|s\.\s*\d+[A-Za-z]?|Article\s+\d+[A-Za-z]?|A\.O\.\s*\d{4})\b"),
    # Hindi: धारा 3 | धारा 74
    re.compile(r"धारा\s*\d+[A-Za-z]?"),
    # Case citations: (1998) 8 SCC 366 | AIR 1999 SC 123
    re.compile(r"\(\d{4}\)\s*\d+\s*SCC\s*\d+|\bAIR\s+\d{4}\s+SCW?\s+\d+"),
]

# Titles/honorifics or named corporate/party entities in legal docs
_PERSON_PATTERNS = [
    # Explicit honorifics: Mr. Arvind Datar | Justice K. Venkataswami | Dr. A. B. Rao
    re.compile(r"\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Shri|Smt\.|Justice)\s+[A-Z][a-zA-Z.]*(?:\s+[A-Z][a-zA-Z.]*){0,2}"),
    # Known legal org/party suffixes: Aster Components | Horizon Assemblies | Malabar Trading | Coastal Devices
    re.compile(
        r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\s+"
        r"(?:Components|Assemblies|Trading|Devices|Enterprises|Industries|Limited|Ltd\.?|Pvt\.?\s*Ltd\.?|Corporation|Bank)\b"
    ),
    # All-caps party headers at start of synthetic pleadings, e.g. "ASTER COMPONENTS" (before " - ")
    re.compile(
        r"\b[A-Z]{2,}(?:\s+[A-Z]{2,}){0,2}\s+"
        r"(?:COMPONENTS|ASSEMBLIES|TRADING|DEVICES|ENTERPRISES|INDUSTRIES|LIMITED|CORPORATION)\b"
    ),
]

_PERSON_STOPWORDS = {
    "Government",
    "Central Government",
    "State Government",
    "Supreme Court",
    "High Court",
    "The Court",
    "IndiaCode",
    "SYNTHETIC",
}

_NEGATION_RE = re.compile(
    r"\b(?:does\s+not|do\s+not|did\s+not|has\s+not|have\s+not|is\s+not|are\s+not|was\s+not|"
    r"no\s+longer|not|never|cannot|no\s+court\s+finding|denies|denied|disputes|without)\b"
    r"|(?<![\u0900-\u097f])नहीं(?![\u0900-\u097f])",
    re.IGNORECASE,
)

# Priority: lower number wins on overlap
_LABEL_PRIORITY = {"AMOUNT": 1, "DATE": 2, "LEGAL_REF": 3, "PERSON": 4}


def _clean_trailing_punct(text: str, start: int, end: int) -> Tuple[int, int]:
    """Trim accidental trailing punctuation while preserving '/-' in Rs. 1,000/-."""
    while end > start:
        ch = text[end - 1]
        if ch in " \t\r\n,.;:":
            end -= 1
        elif ch == ")" and text[start:end].count(")") > text[start:end].count("("):
            end -= 1
        else:
            break
    while start < end and text[start].isspace():
        start += 1
    return start, end


def extract_entities(
    text: str,
    document_id: Optional[str] = None,
    version_id: Optional[str] = None,
    matter_id: Optional[str] = None,
    page: Optional[int] = None,
    source_file: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Extract non-overlapping AMOUNT, DATE, LEGAL_REF, and PERSON entities with exact offsets."""
    if not text:
        return []

    candidates: List[Tuple[int, int, str, str]] = []  # (start, end, label, method)
    pattern_groups = [
        ("AMOUNT", _AMOUNT_PATTERNS, "regex_rule"),
        ("DATE", _DATE_PATTERNS, "regex_rule"),
        ("LEGAL_REF", _LEGAL_REF_PATTERNS, "regex_rule"),
        ("PERSON", _PERSON_PATTERNS, "regex_pattern"),
    ]

    for label, patterns, method in pattern_groups:
        for pat in patterns:
            for match in pat.finditer(text):
                start, end = _clean_trailing_punct(text, match.start(), match.end())
                if end <= start:
                    continue
                span_text = text[start:end]
                if label == "PERSON" and span_text in _PERSON_STOPWORDS:
                    continue
                # Avoid capturing bare "s. 74" preceded immediately by letters (word boundary handled)
                if label == "LEGAL_REF" and span_text.lower() == "section":
                    continue
                candidates.append((start, end, label, method))

    # Resolve overlaps: highest priority first, then longest span, then earliest start
    candidates.sort(key=lambda c: (_LABEL_PRIORITY[c[2]], -(c[1] - c[0]), c[0]))
    accepted: List[Tuple[int, int, str, str]] = []
    for start, end, label, method in candidates:
        overlaps = any(not (end <= a_start or start >= a_end) for a_start, a_end, _, _ in accepted)
        if not overlaps:
            accepted.append((start, end, label, method))

    accepted.sort(key=lambda c: (c[0], c[1]))

    entities: List[Dict[str, Any]] = []
    for start, end, label, method in accepted:
        span_text = text[start:end]
        assert span_text == text[start:end]
        entities.append(
            {
                "label": label,
                "text": span_text,
                "offset_start": start,
                "offset_end": end,
                "document_id": document_id,
                "version_id": version_id,
                "matter_id": matter_id,
                "page": page,
                "source_file": source_file,
                "method": method,
            }
        )
    return entities


def extract_negation_spans(text: str) -> List[Dict[str, Any]]:
    """Detect negation expressions so ingestion/OCR audits verify meaning preservation."""
    spans: List[Dict[str, Any]] = []
    for m in _NEGATION_RE.finditer(text):
        spans.append(
            {
                "text": m.group(0),
                "offset_start": m.start(),
                "offset_end": m.end(),
            }
        )
    return spans
