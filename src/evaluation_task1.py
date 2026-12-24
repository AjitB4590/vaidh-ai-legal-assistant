"""Phase 1 evaluation metrics: OCR Character Error Rate (CER) and NER Precision/Recall/F1."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz.distance import Levenshtein


def normalize_text(text: str, collapse_whitespace: bool = False) -> str:
    """Normalize reference and prediction identically while leaving originals untouched.

    - Always applies Unicode NFC and CRLF->LF + strip leading/trailing whitespace.
    - When `collapse_whitespace=True`, collapses all whitespace runs to a single space.
    """
    out = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if collapse_whitespace:
        out = re.sub(r"\s+", " ", out)
    return out


def compute_cer(
    reference: str,
    prediction: str,
    collapse_whitespace: bool = False,
) -> Dict[str, Any]:
    """Compute exact Character Error Rate (CER) with replace/delete/insert counts."""
    ref = normalize_text(reference, collapse_whitespace=collapse_whitespace)
    pred = normalize_text(prediction, collapse_whitespace=collapse_whitespace)

    ops = Levenshtein.editops(ref, pred)
    replacements = sum(1 for op in ops if op.tag == "replace")
    deletions = sum(1 for op in ops if op.tag == "delete")
    insertions = sum(1 for op in ops if op.tag == "insert")
    edit_distance = replacements + deletions + insertions
    ref_len = len(ref)
    cer = (edit_distance / ref_len) if ref_len > 0 else (0.0 if len(pred) == 0 else 1.0)

    return {
        "normalization": "NFC + CRLF->LF + strip + collapse_ws" if collapse_whitespace else "NFC + CRLF->LF + strip",
        "reference_length": ref_len,
        "prediction_length": len(pred),
        "edit_distance": edit_distance,
        "replacements": replacements,
        "deletions": deletions,
        "insertions": insertions,
        "cer": round(cer, 6),
        "cer_percent": round(cer * 100.0, 2),
    }


def check_critical_tokens(reference: str, prediction: str) -> Dict[str, Any]:
    """Dynamically extract critical numbers, reference IDs, and negations from reference and check OCR."""
    ref_norm = normalize_text(reference, collapse_whitespace=True)
    pred_norm = normalize_text(prediction, collapse_whitespace=True)

    # Extract tokens dynamically from the reference text (no hardcoded values)
    amounts = sorted(set(re.findall(r"\d[\d,]*(?:\.\d+)?", ref_norm)))
    ref_ids = sorted(set(re.findall(r"\b[A-Z]{2,}-\d{4}-\d+\b", ref_norm)))
    negations = sorted(
        set(
            re.findall(
                r"\b(?:NOT|not|never|cannot|no)\b|(?<![\u0900-\u097f])नहीं(?![\u0900-\u097f])",
                ref_norm,
            )
        )
    )

    def _present(token: str, hay: str, case_insensitive: bool = False) -> bool:
        if case_insensitive:
            return token.lower() in hay.lower()
        return token in hay

    checks = {
        "numeric_tokens": {t: _present(t, pred_norm) for t in amounts},
        "reference_ids": {t: _present(t, pred_norm) for t in ref_ids},
        "negation_tokens": {t: _present(t, pred_norm, case_insensitive=True) for t in negations},
    }
    total = sum(len(v) for v in checks.values())
    preserved = sum(sum(1 for ok in v.values() if ok) for v in checks.values())
    missing = [
        {"category": cat, "token": tok}
        for cat, mapping in checks.items()
        for tok, ok in mapping.items()
        if not ok
    ]
    return {
        "total_critical_tokens": total,
        "preserved_count": preserved,
        "all_preserved": len(missing) == 0,
        "checks": checks,
        "missing": missing,
    }


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "predicted": tp + fp,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_ner(
    gold_samples: List[Dict[str, Any]],
    predicted_by_key: Dict[Tuple[str, str, int], List[Dict[str, Any]]],
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Evaluate NER predictions against checked gold entities using exact (text, label) matching.

    Also records detailed false positives and false negatives for transparent error analysis.
    """
    label_list = labels or ["AMOUNT", "DATE", "LEGAL_REF", "PERSON"]
    per_class_counts: Dict[str, Dict[str, int]] = {
        lbl: {"tp": 0, "fp": 0, "fn": 0} for lbl in label_list
    }
    false_positives: List[Dict[str, Any]] = []
    false_negatives: List[Dict[str, Any]] = []

    for sample in gold_samples:
        key = (sample["document_id"], sample["version_id"], int(sample["page"]))
        preds = [p for p in predicted_by_key.get(key, []) if p["label"] in label_list]
        golds = [g for g in sample["entities"] if g["label"] in label_list]

        pred_counter = Counter((p["text"], p["label"]) for p in preds)
        gold_counter = Counter((g["text"], g["label"]) for g in golds)

        all_keys = set(pred_counter.keys()) | set(gold_counter.keys())
        for text_val, lbl in sorted(all_keys, key=lambda x: (x[1], x[0])):
            p_n = pred_counter[(text_val, lbl)]
            g_n = gold_counter[(text_val, lbl)]
            tp = min(p_n, g_n)
            fp = max(0, p_n - g_n)
            fn = max(0, g_n - p_n)
            per_class_counts[lbl]["tp"] += tp
            per_class_counts[lbl]["fp"] += fp
            per_class_counts[lbl]["fn"] += fn
            if fp > 0:
                false_positives.append(
                    {"doc": f"{key[0]}@{key[1]}#p{key[2]}", "label": lbl, "text": text_val, "count": fp}
                )
            if fn > 0:
                false_negatives.append(
                    {"doc": f"{key[0]}@{key[1]}#p{key[2]}", "label": lbl, "text": text_val, "count": fn}
                )

    total_tp = sum(v["tp"] for v in per_class_counts.values())
    total_fp = sum(v["fp"] for v in per_class_counts.values())
    total_fn = sum(v["fn"] for v in per_class_counts.values())

    per_class = {lbl: _prf(v["tp"], v["fp"], v["fn"]) for lbl, v in per_class_counts.items()}
    return {
        "matching_rule": "exact_span_text_and_label_multiset",
        "sample_documents": len(gold_samples),
        "gold_entity_count": total_tp + total_fn,
        "predicted_entity_count": total_tp + total_fp,
        "overall": _prf(total_tp, total_fp, total_fn),
        "per_class": per_class,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }
