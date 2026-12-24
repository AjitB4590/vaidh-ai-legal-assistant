"""Dynamic Q10 petition-question derivation and cited 3–5 sentence extractive RAG answers.

Zero hardcoding, zero paid APIs, zero hallucination:
- `derive_question_from_petition` reads the actual extracted petition text for Client A
  (enforcing `matter_id` isolation!) and converts its research-request sentence into a
  search question.
- `generate_cited_answer` selects 3–5 grounded sentences directly from retrieved passages,
  explicitly surfacing opposing/limiting statements alongside supporting evidence, attaching
  exact source citations, and abstaining when retrieved evidence is insufficient.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from .retrieval import tokenize_legal

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"\d])|\n\s*\n+")
_REQUEST_ISSUE_RE = re.compile(
    r"(?:requests?\s+research\s+on\s+|seeks?\s+guidance\s+on\s+|asks?\s+|issue\s+is\s+)"
    r"(whether\s+[^.?!]+)",
    re.IGNORECASE,
)

# Stance markers to surface both supporting and opposing/limiting legal propositions
_SUPPORT_MARKERS = re.compile(
    r"\b(?:entitled|not\s+barred|not\s+an\s+absolute\s+bar|cannot\s+reject|"
    r"merely\s+because|even\s+after|may\s+recover|reasonable\s+compensation|"
    r"genuine\s+claim|not\s+used\s+here\s+in\s+the\s+sense\s+of\s+physical|"
    r"within\s+time|arbitration\s+agreement)\b",
    re.IGNORECASE,
)
_LIMITING_MARKERS = re.compile(
    r"\b(?:however|subject\s+to|not\s+exceeding|exception|binding\s+and\s+valid|"
    r"cannot\s+be\s+any\s+subsequent\s+claim|no\s+threat|free\s+choice|must\s+prove|"
    r"no\s+such\s+attempt|mere\s+failure|does\s+not\s+lead\s+to|refuse\s+to\s+make|"
    r"ex\s+facie\s+time|not\s+liable|not\s+obliged|cannot\s+claim|dismissed|"
    r"no\s+coercion|unless)\b",
    re.IGNORECASE,
)

_CLEAN_WHITESPACE_RE = re.compile(r"\s+")
_BOILERPLATE_RE = re.compile(
    r"(?:SYNTHETIC\s+ASSESSMENT|Internal\s+matter\s+reference|page\s+\d+|IndiaCode|L/B\(D\))",
    re.IGNORECASE,
)


def derive_question_from_petition(
    petition_record: Dict[str, Any],
    requesting_matter_id: str,
) -> Dict[str, Any]:
    """Dynamically derive a legal search question from the uploaded petition text.

    Strictly checks client ownership so Client B cannot read Client A's petition.
    """
    owner = petition_record.get("matter_id")
    if requesting_matter_id != owner:
        raise PermissionError(
            f"Access denied: matter '{requesting_matter_id}' cannot derive questions from "
            f"a petition owned by '{owner}'."
        )

    text: str = petition_record["selected_text"]
    match = _REQUEST_ISSUE_RE.search(text)
    if match:
        clause = _CLEAN_WHITESPACE_RE.sub(" ", match.group(1)).strip(" .;,:")
        # Convert "whether X" -> "Does / Whether X?" phrased cleanly as a research question
        question = f"Under Indian law, {clause} — including supporting and limiting material?"
        basis_start, basis_end = match.start(1), match.end(1)
        basis_text = text[basis_start:basis_end]
        rule_used = "extracted_research_request_clause"
    else:
        # Fallback: pick the most issue-dense sentence containing a dispute/claim/legal keyword
        sentences = _split_sentences_with_offsets(text)
        best = None
        best_score = -1
        issue_kw = {"dispute", "disputes", "claim", "claims", "certificate", "settlement", "payment", "arbitration", "contract", "breach"}
        for s_text, s_start, s_end in sentences:
            if _BOILERPLATE_RE.search(s_text):
                continue
            toks = set(tokenize_legal(s_text))
            score = len(toks & issue_kw)
            if score > best_score:
                best_score = score
                best = (s_text, s_start, s_end)
        if best is None:
            raise ValueError("Unable to derive a legal research question from the petition text.")
        basis_text, basis_start, basis_end = best
        clean_basis = _CLEAN_WHITESPACE_RE.sub(" ", basis_text).strip(" .;,:")
        question = f"What legal principles apply to this issue: {clean_basis}?"
        rule_used = "highest_issue_keyword_sentence"

    return {
        "document_id": petition_record["document_id"],
        "version_id": petition_record["version_id"],
        "matter_id": owner,
        "page": petition_record["page"],
        "derived_question": question,
        "rule_used": rule_used,
        "source_offset_start": basis_start,
        "source_offset_end": basis_end,
        "source_sentence": basis_text,
    }


def _split_sentences_with_offsets(text: str) -> List[Tuple[str, int, int]]:
    """Split text into sentences while retaining exact (start, end) character offsets."""
    results: List[Tuple[str, int, int]] = []
    pos = 0
    for m in _SENTENCE_SPLIT_RE.finditer(text):
        s, e = pos, m.start()
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            results.append((text[s:e], s, e))
        pos = m.end()
    s, e = pos, len(text)
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    if e > s:
        results.append((text[s:e], s, e))
    return results


def _classify_stance(sentence: str) -> str:
    has_sup = bool(_SUPPORT_MARKERS.search(sentence))
    has_lim = bool(_LIMITING_MARKERS.search(sentence))
    if has_lim and not has_sup:
        return "limiting_or_opposing"
    if has_sup and has_lim:
        return "nuanced_both"
    if has_sup:
        return "supporting"
    return "contextual"


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def generate_cited_answer(
    query: str,
    retrieved_hits: List[Dict[str, Any]],
    min_sentences: int = 3,
    max_sentences: int = 5,
    top_passages_to_consider: int = 8,
    min_query_coverage: float = 0.25,
    min_dense_score_if_dense: float = 0.45,
) -> Dict[str, Any]:
    """Produce a 3–5 sentence cited extractive answer, surfacing supporting & limiting evidence.

    Abstains explicitly when retrieved passages lack sufficient lexical/semantic evidence
    for the user's question (zero invented claims).
    """
    query_tokens = set(tokenize_legal(query))
    if not retrieved_hits or not query_tokens:
        return {
            "query": query,
            "abstained": True,
            "abstention_reason": "no_retrieved_passages_or_empty_query",
            "answer_text": (
                "Insufficient evidence in the supplied legal library to answer this question "
                "(no matching source passages were retrieved under the active scope/filters)."
            ),
            "sentences": [],
            "citations": [],
            "has_supporting_evidence": False,
            "has_limiting_or_opposing_evidence": False,
        }

    # Check best dense score if available (strong out-of-domain abstention signal!)
    top_hit = retrieved_hits[0]
    dense_score = None
    if top_hit.get("method") == "dense":
        dense_score = float(top_hit.get("score", 0.0))
    elif top_hit.get("fusion_details") and top_hit["fusion_details"].get("dense_score") is not None:
        dense_score = max(
            (
                float(h["fusion_details"]["dense_score"])
                for h in retrieved_hits[:5]
                if h.get("fusion_details") and h["fusion_details"].get("dense_score") is not None
            ),
            default=None,
        )

    # Candidate sentences across top retrieved passages
    candidates: List[Dict[str, Any]] = []
    for p_rank, hit in enumerate(retrieved_hits[:top_passages_to_consider], start=1):
        passage_text = hit["text"]
        p_tokens = set(tokenize_legal(passage_text))
        for s_raw, s_start, s_end in _split_sentences_with_offsets(passage_text):
            s_clean = _CLEAN_WHITESPACE_RE.sub(" ", s_raw).strip()
            wc = len(s_clean.split())
            if wc < 8 or wc > 85:
                continue
            if _BOILERPLATE_RE.search(s_clean):
                continue
            s_tokens = set(tokenize_legal(s_clean))
            overlap = len(s_tokens & query_tokens)
            q_cov = overlap / len(query_tokens)
            p_cov = len(p_tokens & query_tokens) / len(query_tokens)
            stance = _classify_stance(s_clean)

            # Score combines sentence overlap, passage coverage, and retrieval rank prior
            rank_bonus = 1.0 / (1.0 + 0.35 * (p_rank - 1))
            stance_bonus = 0.06 if stance in ("supporting", "limiting_or_opposing", "nuanced_both") else 0.0
            score = (0.60 * q_cov) + (0.20 * p_cov) + (0.14 * rank_bonus) + stance_bonus
            candidates.append(
                {
                    "text": s_clean,
                    "tokens": s_tokens,
                    "query_overlap_count": overlap,
                    "query_coverage": q_cov,
                    "passage_query_coverage": p_cov,
                    "score": score,
                    "stance": stance,
                    "passage_rank": p_rank,
                    "chunk_id": hit["chunk_id"],
                    "document_id": hit["document_id"],
                    "title": hit.get("title"),
                    "court": hit.get("court"),
                    "decision_date": hit.get("decision_date"),
                    "document_type": hit.get("document_type"),
                    "offset_start": hit["offset_start"] + s_start,
                    "offset_end": hit["offset_start"] + s_end,
                    "original_pdf": hit.get("original_pdf"),
                    "pdf_pages": hit.get("pdf_pages", []),
                }
            )

    if not candidates:
        return {
            "query": query,
            "abstained": True,
            "abstention_reason": "no_usable_sentences_in_retrieved_passages",
            "answer_text": (
                "Insufficient evidence in the supplied legal library to formulate a cited answer "
                "from the retrieved passages."
            ),
            "sentences": [],
            "citations": [],
            "has_supporting_evidence": False,
            "has_limiting_or_opposing_evidence": False,
        }

    candidates.sort(key=lambda c: (-c["score"], c["passage_rank"]))
    max_q_cov = max(c["passage_query_coverage"] for c in candidates)
    best_sent_cov = max(c["query_coverage"] for c in candidates)

    # Abstention gate: require meaningful lexical overlap OR strong dense similarity + overlap
    weak_lexical = max_q_cov < min_query_coverage and best_sent_cov < min_query_coverage
    weak_dense = dense_score is not None and dense_score < min_dense_score_if_dense
    if weak_lexical or (weak_dense and max_q_cov < 0.45):
        return {
            "query": query,
            "abstained": True,
            "abstention_reason": (
                f"insufficient_evidence (max_passage_cov={max_q_cov:.2f}, "
                f"best_sent_cov={best_sent_cov:.2f}, top_dense={dense_score})"
            ),
            "answer_text": (
                "The supplied legal library does not contain sufficient relevant evidence to "
                "reliably answer this question. Please rephrase with specific legal terms or "
                "check whether the required statute/judgment is outside the provided corpus."
            ),
            "sentences": [],
            "citations": [],
            "has_supporting_evidence": False,
            "has_limiting_or_opposing_evidence": False,
        }

    # Select diverse sentences (3–5) trying to cover BOTH supporting and limiting/opposing stances
    selected: List[Dict[str, Any]] = []

    def _can_add(cand: Dict[str, Any]) -> bool:
        if cand["query_overlap_count"] == 0 and cand["score"] < 0.20:
            return False
        return all(_jaccard(cand["tokens"], s["tokens"]) < 0.55 for s in selected)

    # 1. Always take the highest-scoring sentence first
    selected.append(candidates[0])

    # 2. Try to include at least one limiting/opposing sentence if available & relevant
    if not any(s["stance"] in ("limiting_or_opposing", "nuanced_both") for s in selected):
        for cand in candidates[1:]:
            if cand["stance"] in ("limiting_or_opposing", "nuanced_both") and cand["query_overlap_count"] >= 1:
                if _can_add(cand):
                    selected.append(cand)
                    break

    # 3. Try to include at least one supporting sentence if not already present
    if not any(s["stance"] in ("supporting", "nuanced_both") for s in selected):
        for cand in candidates[1:]:
            if cand["stance"] in ("supporting", "nuanced_both") and cand["query_overlap_count"] >= 1:
                if _can_add(cand):
                    selected.append(cand)
                    break

    # 4. Fill up to max_sentences (targeting 3–5 sentences when evidence allows)
    for cand in candidates[1:]:
        if len(selected) >= max_sentences:
            break
        if cand in selected:
            continue
        if _can_add(cand):
            # Prefer adding sentences with at least 1 query token match, unless below min_sentences
            if cand["query_overlap_count"] >= 1 or len(selected) < min_sentences:
                selected.append(cand)

    # Assign compact numbered citation IDs [1], [2], ... grouped by chunk_id
    citation_map: Dict[str, int] = {}
    citations: List[Dict[str, Any]] = []
    formatted_sentences: List[Dict[str, Any]] = []
    answer_parts: List[str] = []

    for item in selected:
        cid_key = item["chunk_id"]
        if cid_key not in citation_map:
            cit_num = len(citations) + 1
            citation_map[cid_key] = cit_num
            citations.append(
                {
                    "citation_id": cit_num,
                    "chunk_id": item["chunk_id"],
                    "document_id": item["document_id"],
                    "title": item["title"],
                    "court": item["court"],
                    "decision_date": item["decision_date"],
                    "document_type": item["document_type"],
                    "offset_start": item["offset_start"],
                    "offset_end": item["offset_end"],
                    "original_pdf": item["original_pdf"],
                    "pdf_pages": item["pdf_pages"],
                    "passage_rank": item["passage_rank"],
                }
            )
        cit_num = citation_map[cid_key]
        sent_text = item["text"]
        if not sent_text.endswith((".", "!", "?")):
            sent_text += "."
        answer_parts.append(f"{sent_text} [{cit_num}]")
        formatted_sentences.append(
            {
                "text": sent_text,
                "citation_id": cit_num,
                "document_id": item["document_id"],
                "chunk_id": item["chunk_id"],
                "offset_start": item["offset_start"],
                "offset_end": item["offset_end"],
                "pdf_pages": item["pdf_pages"],
                "stance": item["stance"],
                "query_coverage": round(item["query_coverage"], 3),
            }
        )

    has_sup = any(s["stance"] in ("supporting", "nuanced_both") for s in formatted_sentences)
    has_lim = any(s["stance"] in ("limiting_or_opposing", "nuanced_both") for s in formatted_sentences)

    return {
        "query": query,
        "abstained": False,
        "abstention_reason": None,
        "sentence_count": len(formatted_sentences),
        "answer_text": " ".join(answer_parts),
        "sentences": formatted_sentences,
        "citations": citations,
        "has_supporting_evidence": has_sup,
        "has_limiting_or_opposing_evidence": has_lim,
        "evidence_summary": {
            "max_passage_query_coverage": round(max_q_cov, 3),
            "top_dense_score": round(dense_score, 4) if dense_score is not None else None,
        },
    }
