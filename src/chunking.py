"""Paragraph-aware corpus chunking with exact source character offsets.

Reads `documents.jsonl` and `splits.jsonl` strictly read-only WITHOUT recleaning text.
Every produced chunk guarantees:
    original_document['text'][chunk['offset_start']:chunk['offset_end']] == chunk['text']
Statutory extracts preserve their physical PDF page mappings (`original_pdf`, `pdf_pages`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PARA_SPLIT_RE = re.compile(r"\n\s*\n+")
_WORD_RE = re.compile(r"\S+")


def _iter_word_spans(text: str, base_offset: int) -> List[Tuple[int, int]]:
    """Return absolute (start, end) character offsets for each whitespace-delimited token."""
    return [(base_offset + m.start(), base_offset + m.end()) for m in _WORD_RE.finditer(text)]


def _split_oversized_segment(
    text: str,
    seg_start: int,
    seg_end: int,
    max_words: int,
    overlap_words: int,
) -> List[Tuple[int, int]]:
    """Split a single long paragraph into overlapping chunks aligned to word/sentence boundaries."""
    segment = text[seg_start:seg_end]
    words = _iter_word_spans(segment, seg_start)
    if len(words) <= max_words:
        return [(seg_start, seg_end)]

    step = max(1, max_words - overlap_words)
    ranges: List[Tuple[int, int]] = []
    idx = 0
    while idx < len(words):
        end_idx = min(len(words), idx + max_words)
        chunk_start = words[idx][0]
        chunk_end = words[end_idx - 1][1]

        # Prefer snapping end backward to a sentence boundary inside the last 30% of the window
        if end_idx < len(words):
            window = text[chunk_start:chunk_end]
            search_from = int(len(window) * 0.70)
            best_rel = -1
            for m in re.finditer(r"[.!?।]\s+", window[search_from:]):
                best_rel = search_from + m.end() - 1
            if best_rel > 0:
                candidate_end = chunk_start + best_rel
                # Advance next idx cleanly past the snapped sentence end (minus overlap)
                snapped_end_idx = end_idx
                while snapped_end_idx > idx + 1 and words[snapped_end_idx - 1][1] > candidate_end:
                    snapped_end_idx -= 1
                if snapped_end_idx > idx + max(1, overlap_words):
                    chunk_end = candidate_end
                    end_idx = snapped_end_idx

        # Trim trailing whitespace
        while chunk_end > chunk_start and text[chunk_end - 1].isspace():
            chunk_end -= 1
        ranges.append((chunk_start, chunk_end))

        if end_idx >= len(words):
            break
        idx = max(idx + 1, end_idx - overlap_words) if end_idx < len(words) else end_idx
    return ranges


def _overlapping_pdf_pages(
    page_map: List[Dict[str, Any]], start: int, end: int
) -> List[int]:
    """Return physical PDF page numbers whose character spans overlap [start, end)."""
    pages: List[int] = []
    for entry in page_map:
        p_start = int(entry.get("offset_start", 0))
        p_end = int(entry.get("offset_end", 0))
        if not (end <= p_start or start >= p_end):
            pages.append(int(entry["page"]))
    return sorted(set(pages))


def chunk_document(
    doc: Dict[str, Any],
    split_label: str,
    target_words: int = 200,
    max_words: int = 260,
    overlap_words: int = 35,
) -> List[Dict[str, Any]]:
    """Chunk one corpus record while keeping original text and offsets 100% intact."""
    text: str = doc["text"]
    doc_id: str = doc["document_id"]
    page_map: List[Dict[str, Any]] = doc.get("page_map") or []
    original_pdf: Optional[str] = doc.get("original_pdf")
    page_map_available: bool = bool(doc.get("original_page_map_available", False))

    # Build paragraph spans (start, end, word_count) inside original `text`
    paragraphs: List[Tuple[int, int, int]] = []
    cursor = 0
    for sep in _PARA_SPLIT_RE.finditer(text):
        p_start, p_end = cursor, sep.start()
        while p_start < p_end and text[p_start].isspace():
            p_start += 1
        while p_end > p_start and text[p_end - 1].isspace():
            p_end -= 1
        if p_end > p_start:
            wc = len(text[p_start:p_end].split())
            paragraphs.append((p_start, p_end, wc))
        cursor = sep.end()
    # Final trailing paragraph
    p_start, p_end = cursor, len(text)
    while p_start < p_end and text[p_start].isspace():
        p_start += 1
    while p_end > p_start and text[p_end - 1].isspace():
        p_end -= 1
    if p_end > p_start:
        wc = len(text[p_start:p_end].split())
        paragraphs.append((p_start, p_end, wc))

    # Pack paragraphs into chunks respecting max_words; split oversized paragraphs cleanly
    raw_ranges: List[Tuple[int, int]] = []
    cur_start: Optional[int] = None
    cur_end: Optional[int] = None
    cur_words = 0

    for p_start, p_end, wc in paragraphs:
        if wc > max_words:
            if cur_start is not None and cur_end is not None:
                raw_ranges.append((cur_start, cur_end))
                cur_start, cur_end, cur_words = None, None, 0
            raw_ranges.extend(
                _split_oversized_segment(text, p_start, p_end, max_words=max_words, overlap_words=overlap_words)
            )
            continue

        if cur_start is None:
            cur_start, cur_end, cur_words = p_start, p_end, wc
        elif cur_words + wc <= target_words or (cur_words < target_words // 2 and cur_words + wc <= max_words):
            cur_end = p_end
            cur_words += wc
        else:
            raw_ranges.append((cur_start, cur_end))
            cur_start, cur_end, cur_words = p_start, p_end, wc

    if cur_start is not None and cur_end is not None:
        raw_ranges.append((cur_start, cur_end))

    chunks: List[Dict[str, Any]] = []
    for idx, (c_start, c_end) in enumerate(raw_ranges):
        c_text = text[c_start:c_end]
        if not c_text:
            continue
        pdf_pages = _overlapping_pdf_pages(page_map, c_start, c_end) if page_map_available else []
        chunks.append(
            {
                "chunk_id": f"{doc_id}::c{idx:04d}",
                "document_id": doc_id,
                "case_family_id": doc.get("case_family_id"),
                "split": split_label,
                "document_type": doc.get("document_type"),
                "title": doc.get("title"),
                "court": doc.get("court"),
                "decision_date": doc.get("decision_date"),
                "language": doc.get("language", "en"),
                "text_sha256": doc.get("text_sha256"),
                "offset_start": c_start,
                "offset_end": c_end,
                "word_count": len(c_text.split()),
                "original_page_map_available": page_map_available,
                "original_pdf": original_pdf,
                "pdf_pages": pdf_pages,
                "text": c_text,
            }
        )
    return chunks


def build_corpus_chunks(
    documents_path: Path,
    splits_path: Path,
    output_chunks_path: Path,
    output_summary_path: Path,
    target_words: int = 200,
    max_words: int = 260,
    overlap_words: int = 35,
) -> Dict[str, Any]:
    """Chunk all records in documents.jsonl and write chunks.jsonl + chunks_summary.json."""
    splits_map: Dict[str, str] = {}
    with splits_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                splits_map[row["document_id"]] = row["split"]

    output_chunks_path.parent.mkdir(parents=True, exist_ok=True)
    output_summary_path.parent.mkdir(parents=True, exist_ok=True)

    total_docs = 0
    total_source_words = 0
    total_chunks = 0
    total_chunk_words = 0
    verified_offsets = 0
    docs_by_type: Dict[str, int] = {}
    chunks_by_type: Dict[str, int] = {}
    doc_ids_seen = set()

    with documents_path.open(encoding="utf-8") as fin, output_chunks_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            doc = json.loads(line)
            doc_id = doc["document_id"]
            doc_type = doc.get("document_type", "unknown")
            split_label = splits_map.get(doc_id, "unknown")
            source_text = doc["text"]

            total_docs += 1
            total_source_words += len(source_text.split())
            doc_ids_seen.add(doc_id)
            docs_by_type[doc_type] = docs_by_type.get(doc_type, 0) + 1

            doc_chunks = chunk_document(
                doc,
                split_label=split_label,
                target_words=target_words,
                max_words=max_words,
                overlap_words=overlap_words,
            )
            for ch in doc_chunks:
                # Strict invariant: exact slice matches original uncleaned source text
                if source_text[ch["offset_start"]:ch["offset_end"]] != ch["text"]:
                    raise AssertionError(
                        f"Offset mismatch in {ch['chunk_id']} ({ch['offset_start']}:{ch['offset_end']})"
                    )
                verified_offsets += 1
                total_chunks += 1
                total_chunk_words += ch["word_count"]
                chunks_by_type[doc_type] = chunks_by_type.get(doc_type, 0) + 1
                fout.write(json.dumps(ch, ensure_ascii=False) + "\n")

    summary = {
        "source_documents": total_docs,
        "unique_document_ids": len(doc_ids_seen),
        "source_words": total_source_words,
        "total_chunks": total_chunks,
        "total_chunk_words_including_overlap": total_chunk_words,
        "verified_exact_offsets": verified_offsets,
        "offset_mismatches": 0,
        "documents_by_type": docs_by_type,
        "chunks_by_type": chunks_by_type,
        "chunking_params": {
            "target_words": target_words,
            "max_words": max_words,
            "overlap_words": overlap_words,
            "recleaned": False,
        },
        "chunks_file": str(output_chunks_path.name),
    }
    output_summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
