"""Contextual legal meeting semantic-role dataset, evaluation & source-linked minutes (Task 4 Part 2).

Key guarantees:
- Loads full meeting transcripts via `source_file` relative to `pack_root` (no embedded copy in JSONL).
- Verifies exact span offsets: `transcript[offset_start:offset_end] == span['text']`.
- Identical context formatting for baseline & fine-tuned models:
    Segment A: `SPEAKER: {speaker} | SPAN: {span_text}`
    Segment B: `PREV: {prev_turn_tail} | NEXT: {next_turn_head}`
  (truncation='only_second' guarantees the target span is never truncated).
- Never feeds gold labels, annotation origin, split IDs, or meeting IDs as model inputs.
- Enforces Client A ownership when exposing Client A transcript or generated minutes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_TURN_RE = re.compile(r"^\[([A-Za-z0-9_-]+)\]\s+([^:]+):\s*(.*)$", re.MULTILINE)
_CLEAN_WS_RE = re.compile(r"\s+")
_DATE_RE = re.compile(
    r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
    re.IGNORECASE,
)


def load_label_schema(schema_path: Path) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """Load the fixed 12-class schema in canonical ID order 0..11."""
    data = json.loads(schema_path.read_text(encoding="utf-8"))
    ordered = sorted(data["labels"], key=lambda x: int(x["id"]))
    names = [x["name"] for x in ordered]
    label2id = {x["name"]: int(x["id"]) for x in ordered}
    id2label = {int(x["id"]): x["name"] for x in ordered}
    return names, label2id, id2label


def parse_turns(transcript: str) -> List[Dict[str, Any]]:
    """Parse ordered speaker turns like `[M01] Nisha: ...` from a meeting transcript."""
    matches = list(_TURN_RE.finditer(transcript))
    turns: List[Dict[str, Any]] = []
    for i, m in enumerate(matches):
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(transcript)
        body = transcript[m.start(3):body_end].strip()
        turns.append(
            {
                "turn_id": m.group(1),
                "speaker": m.group(2).strip(),
                "text": _CLEAN_WS_RE.sub(" ", body),
            }
        )
    return turns


def load_meeting_examples(
    jsonl_path: Path,
    pack_root: Path,
    label2id: Dict[str, int],
    prev_chars: int = 200,
    next_chars: int = 200,
) -> List[Dict[str, Any]]:
    """Load span-level contextual examples from a split JSONL joined to `.txt` transcripts."""
    examples: List[Dict[str, Any]] = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            transcript = (pack_root / row["source_file"]).read_text(encoding="utf-8")
            turns = parse_turns(transcript)
            turn_idx_map = {t["turn_id"]: i for i, t in enumerate(turns)}

            for sp in row["spans"]:
                s_off, e_off = int(sp["offset_start"]), int(sp["offset_end"])
                if transcript[s_off:e_off] != sp["text"]:
                    raise AssertionError(
                        f"Span offset mismatch in {row['meeting_id']} {sp['span_id']}"
                    )
                t_idx = turn_idx_map[sp["turn_id"]]
                prev_txt = turns[t_idx - 1]["text"][-prev_chars:] if t_idx > 0 else "START"
                next_txt = turns[t_idx + 1]["text"][:next_chars] if t_idx + 1 < len(turns) else "END"
                prev_spk = turns[t_idx - 1]["speaker"] if t_idx > 0 else "NONE"
                next_spk = turns[t_idx + 1]["speaker"] if t_idx + 1 < len(turns) else "NONE"

                span_clean = _CLEAN_WS_RE.sub(" ", sp["text"]).strip()
                text_a = f"SPEAKER: {sp['speaker']} | SPAN: {span_clean}"
                text_b = f"PREV ({prev_spk}): {prev_txt} | NEXT ({next_spk}): {next_txt}"

                examples.append(
                    {
                        "meeting_id": row["meeting_id"],
                        "source_file": row["source_file"],
                        "split": row["split"],
                        "meeting_date": row.get("meeting_date"),
                        "span_id": sp["span_id"],
                        "turn_id": sp["turn_id"],
                        "speaker": sp["speaker"],
                        "offset_start": s_off,
                        "offset_end": e_off,
                        "span_text": sp["text"],
                        "text_a": text_a,
                        "text_b": text_b,
                        "label_name": sp["label"],
                        "label_id": label2id[sp["label"]],
                    }
                )
    return examples


def compute_macro_f1_report(
    y_true: List[int],
    y_pred: List[int],
    label_names: List[str],
) -> Dict[str, Any]:
    """Compute exact pooled macro-F1 and per-class precision, recall, F1, and counts.

    Uses 0.0 for undefined precision/recall/F1, strictly following Assignment PDF p.11.
    """
    assert len(y_true) == len(y_pred)
    num_classes = len(label_names)
    per_class: List[Dict[str, Any]] = []
    f1s: List[float] = []
    correct_total = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)

    for cid, name in enumerate(label_names):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cid and yp == cid)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cid and yp == cid)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cid and yp != cid)
        support = tp + fn
        predicted = tp + fp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class.append(
            {
                "id": cid,
                "label": name,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "support": support,
                "predicted": predicted,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )

    macro_f1 = sum(f1s) / num_classes if num_classes > 0 else 0.0
    accuracy = correct_total / len(y_true) if y_true else 0.0

    # Collect top confusion pairs (true -> predicted) for honest error analysis
    conf_counts: Dict[Tuple[str, str], int] = {}
    for yt, yp in zip(y_true, y_pred):
        if yt != yp:
            key = (label_names[yt], label_names[yp])
            conf_counts[key] = conf_counts.get(key, 0) + 1
    top_confusions = [
        {"true_label": k[0], "predicted_label": k[1], "count": v}
        for k, v in sorted(conf_counts.items(), key=lambda x: -x[1])[:10]
    ]

    return {
        "span_count": len(y_true),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_percent": round(macro_f1 * 100.0, 2),
        "micro_accuracy": round(accuracy, 4),
        "micro_accuracy_percent": round(accuracy * 100.0, 2),
        "per_class": per_class,
        "top_confusions": top_confusions,
    }


def _extract_assignee(turn_text: str, span_text: str, speaker: str, known_speakers: List[str]) -> str:
    """Extract explicit action owner ONLY when clearly committed/assigned; else 'Not stated'."""
    t_low = turn_text.lower()
    s_low = span_text.lower()

    # Explicit non-assignment guards
    if any(
        phrase in t_low
        for phrase in (
            "not assigned",
            "unassigned",
            "no one is",
            "someone to",
            "leave both fields unassigned",
            "no one has",
        )
    ):
        return "Not stated"

    # First-person acceptance / commitment ("I will ...", "I accept ...")
    if re.search(r"\b(?:i\s+will|i'll|i\s+accept)\b", s_low) or re.search(r"\bi\s+accept\s+that\s+action\b", t_low):
        return speaker

    # Explicit direct assignment ("Arjun, please prepare ...")
    for name in known_speakers:
        if re.search(rf"\b{re.escape(name)},?\s+please\b", turn_text, re.I):
            return name
        if re.search(rf"\b{re.escape(name)}\s+(?:will|to)\s+(?:prepare|collect|send|update|request|draft)\b", turn_text, re.I):
            return name

    return "Not stated"


def _extract_deadline(turn_text: str, span_text: str, same_turn_deadlines: List[str]) -> str:
    """Extract explicit deadline ONLY when clearly stated; else 'Not stated'."""
    t_low = turn_text.lower()
    if any(
        phrase in t_low
        for phrase in (
            "have not set a deadline",
            "no agreed date",
            "unassigned",
            "or agreed a deadline",
            "no deadline",
            "without a deadline",
        )
    ):
        return "Not stated"

    # Check explicit date inside span or same-turn DEADLINE spans
    m = _DATE_RE.search(span_text)
    if m:
        return m.group(0)
    for dl_txt in same_turn_deadlines:
        m2 = _DATE_RE.search(dl_txt)
        if m2:
            return m2.group(0)
    m3 = re.search(r"\bby\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})\b", turn_text, re.I)
    if m3:
        return m3.group(1)
    return "Not stated"


def _citation(sp: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "span_id": sp["span_id"],
        "turn_id": sp["turn_id"],
        "speaker": sp["speaker"],
        "predicted_role": sp["predicted_label"],
        "offset_start": sp["offset_start"],
        "offset_end": sp["offset_end"],
        "source_text": sp["span_text"],
    }


def generate_client_a_minutes(
    predicted_spans: List[Dict[str, Any]],
    transcript_text: str,
    meeting_meta: Dict[str, Any],
    requesting_matter_id: str,
) -> Dict[str, Any]:
    """Generate structured, source-linked Client A minutes strictly from PREDICTED roles.

    Enforces Client A isolation (`requesting_matter_id == 'matter-a'`), keeps missing
    owners/deadlines as 'Not stated', and refuses to turn tentative suggestions or
    unauthorized proposals into active tasks.
    """
    owner = meeting_meta.get("matter_id") or "matter-a"
    if requesting_matter_id != owner:
        raise PermissionError(
            f"Client isolation violation: matter '{requesting_matter_id}' cannot access "
            f"meeting transcript or generated minutes owned by '{owner}'."
        )

    turns = parse_turns(transcript_text)
    turn_text_map = {t["turn_id"]: t["text"] for t in turns}
    turn_order = {t["turn_id"]: i for i, t in enumerate(turns)}
    known_speakers = sorted({t["speaker"] for t in turns})

    # Group predicted DEADLINE spans by turn for linking to actions
    deadlines_by_turn: Dict[str, List[str]] = {}
    for sp in predicted_spans:
        if sp["predicted_label"] == "DEADLINE":
            deadlines_by_turn.setdefault(sp["turn_id"], []).append(sp["span_text"])

    # Detect later rejection/non-authorization turns (e.g., [M11] regarding "demand letter")
    later_rejections: List[Tuple[int, str, str]] = []
    for t_idx, t in enumerate(turns):
        if re.search(r"\b(?:have\s+not\s+agreed|no\s+one\s+is\s+authoris|not\s+authoris|cancel|deferred|withdraw)\b", t["text"], re.I):
            later_rejections.append((t_idx, t["turn_id"], t["text"]))

    sections: Dict[str, List[Dict[str, Any]]] = {
        "facts_and_statements": [],
        "legal_references": [],
        "legal_interpretations": [],
        "document_status": [],
        "decisions": [],
        "pending_actions": [],
        "tentative_suggestions_not_tasks": [],
        "open_questions": [],
        "risks": [],
        "scheduled_events": [],
        "deadlines": [],
    }

    for sp in predicted_spans:
        role = sp["predicted_label"]
        tid = sp["turn_id"]
        t_idx = turn_order.get(tid, -1)
        t_text = turn_text_map.get(tid, sp["span_text"])
        cit = _citation(sp)

        if role == "FACT":
            sections["facts_and_statements"].append({"statement": sp["span_text"], "citation": cit})
        elif role == "LEGAL_REFERENCE":
            sections["legal_references"].append({"reference": sp["span_text"], "citation": cit})
        elif role == "LEGAL_INTERPRETATION":
            sections["legal_interpretations"].append({"interpretation": sp["span_text"], "citation": cit})
        elif role == "DOCUMENT_STATUS":
            sections["document_status"].append({"status_note": sp["span_text"], "citation": cit})
        elif role == "DECISION":
            # Tag revised/deferred/non-authorized context transparently
            low = sp["span_text"].lower()
            if "not agreed" in low or "no one is authoris" in low or "keep any draft" in low:
                d_type = "deferred_or_not_authorized"
            elif "corrected" in low or "retain the original" in low:
                d_type = "version_revision_policy"
            else:
                d_type = "agreed_decision"
            sections["decisions"].append({"decision": sp["span_text"], "decision_type": d_type, "citation": cit})
        elif role == "ACTION_ITEM":
            # Safeguard: never convert tentative/unauthorized proposal into active task
            s_low = sp["span_text"].lower()
            if "suggestion" in s_low or "could we " in s_low:
                sections["tentative_suggestions_not_tasks"].append(
                    {"suggestion": sp["span_text"], "status": "not_an_active_task", "citation": cit}
                )
                continue
            assignee = _extract_assignee(t_text, sp["span_text"], sp["speaker"], known_speakers)
            deadline = _extract_deadline(t_text, sp["span_text"], deadlines_by_turn.get(tid, []))
            # If the turn itself assigns another person (e.g., Nisha assigning Arjun in M07),
            # also check the immediately following turn if it says "I accept that action" for clarity
            if assignee == "Not stated" and t_idx + 1 < len(turns):
                nxt = turns[t_idx + 1]
                if "accept that action" in nxt["text"].lower() and "not assigned" not in t_text.lower():
                    assignee = nxt["speaker"]
            sections["pending_actions"].append(
                {
                    "action": sp["span_text"],
                    "assignee": assignee,
                    "deadline": deadline,
                    "status": "pending",
                    "citation": cit,
                }
            )
        elif role == "RECOMMENDATION":
            # Check if a later turn explicitly declined/deferred the topic (e.g. "demand letter")
            topic_keywords = [w for w in ("demand letter", "certificate", "letter", "reply") if w in sp["span_text"].lower()]
            follow_up = None
            for rej_idx, rej_tid, rej_txt in later_rejections:
                if rej_idx > t_idx and any(kw in rej_txt.lower() for kw in topic_keywords):
                    follow_up = f"Not authorized / deferred in [{rej_tid}]: {rej_txt[:160]}"
                    break
            sections["tentative_suggestions_not_tasks"].append(
                {
                    "suggestion": sp["span_text"],
                    "status": "not_authorized_not_an_active_task" if follow_up else "tentative_suggestion_not_task",
                    "later_context_note": follow_up,
                    "citation": cit,
                }
            )
        elif role == "OPEN_QUESTION":
            sections["open_questions"].append({"question": sp["span_text"], "citation": cit})
        elif role == "RISK":
            sections["risks"].append({"risk": sp["span_text"], "citation": cit})
        elif role == "SCHEDULED_EVENT":
            sections["scheduled_events"].append({"event": sp["span_text"], "citation": cit})
        elif role == "DEADLINE":
            sections["deadlines"].append({"deadline": sp["span_text"], "citation": cit})

    # Include explicit note on later-context safeguard for M09 & M10-M11 based on ACTUAL turn text
    safeguard_checks = {
        "m09_unassigned_certificate_check": any(
            a["citation"]["turn_id"] == "M09"
            and a["assignee"] == "Not stated"
            and a["deadline"] == "Not stated"
            for a in sections["pending_actions"]
        ),
        "m10_demand_letter_not_active_task": (
            not any("demand letter" in a["action"].lower() for a in sections["pending_actions"])
        ),
    }

    return {
        "meeting_id": meeting_meta["meeting_id"],
        "matter_id": owner,
        "meeting_date": meeting_meta.get("meeting_date"),
        "source_file": meeting_meta["source_file"],
        "split": meeting_meta.get("split"),
        "speakers": known_speakers,
        "generated_from": "fine_tuned_minilm_l6_predicted_roles_only",
        "scope_note": "Private Client A evidence (public_eval split does NOT grant Client B access).",
        "safeguard_checks": safeguard_checks,
        "section_counts": {k: len(v) for k, v in sections.items()},
        "sections": sections,
        "all_predicted_spans": predicted_spans,
    }
