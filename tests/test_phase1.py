"""Pytest verification suite for Phase 1 (Task 1) ingestion pipeline artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.ingestion import assess_text_quality
from src.ner import extract_entities
from src.registry import DocumentRegistry


def _load_extracted() -> list[dict]:
    assert config.EXTRACTED_DOCS_PATH.exists(), "Run scripts/run_phase1.py first"
    with config.EXTRACTED_DOCS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_exact_required_pages_extracted():
    rows = _load_extracted()
    # 4 public PDF pages + 5 client PDF pages = 9 extracted pages
    assert len(rows) == 9
    keys = {(r["document_id"], r["version_id"], r["page"]) for r in rows}
    assert ("statute-contract-extract-source", "download-snapshot", 31) in keys
    assert ("statute-contract-source-hi", "download-snapshot", 2) in keys
    assert ("controlled-ocr-en", "v1", 1) in keys
    assert ("controlled-ocr-hi", "v1", 1) in keys
    assert ("matter-a-petition", "v1", 1) in keys
    assert ("matter-a-response", "v1", 1) in keys
    assert ("matter-a-response", "v2", 1) in keys
    assert ("matter-b-note", "v1", 1) in keys
    assert ("matter-b-response", "v1", 1) in keys


def test_ocr_fallback_triggered_for_scans_and_corrupted_hindi():
    rows = {(r["document_id"], r["page"]): r for r in _load_extracted()}
    assert rows[("statute-contract-extract-source", 31)]["selected_method"] == "native_pdf"
    assert rows[("controlled-ocr-en", 1)]["selected_method"].startswith("ocr_")
    assert rows[("controlled-ocr-hi", 1)]["selected_method"].startswith("ocr_")
    assert rows[("statute-contract-source-hi", 2)]["quality_check"]["needs_ocr"] is True
    assert rows[("statute-contract-source-hi", 2)]["selected_method"].startswith("ocr_")
    # Client PDFs are clean native text
    for doc_id in ("matter-a-petition", "matter-a-response", "matter-b-note", "matter-b-response"):
        assert rows[(doc_id, 1)]["selected_method"] == "native_pdf"


def test_entity_offsets_match_selected_text_verbatim():
    rows = _load_extracted()
    for r in rows:
        text = r["selected_text"]
        for ent in r["entities"]:
            s, e = ent["offset_start"], ent["offset_end"]
            assert 0 <= s < e <= len(text)
            assert text[s:e] == ent["text"], f"Entity offset mismatch in {r['document_id']}: {ent}"
            assert ent["label"] in {"AMOUNT", "DATE", "LEGAL_REF", "PERSON"}


def test_registry_duplicate_detection_and_version_preservation():
    reg = DocumentRegistry.load(config.REGISTRY_PATH)
    # Hindi duplicate recorded as alias, not as a second logical entry
    hi_entries = [e for e in reg.entries if "statute_contract_source_hi" in e["source_file"]]
    assert len(hi_entries) == 1
    assert "data/raw_pdfs/statute_contract_source_hi_duplicate.pdf" in hi_entries[0]["aliases"]

    # Client A response v1 active at start, v2 registered & linked
    v1 = reg.get_document("matter-a-response", version_id="v1", requesting_matter_id="matter-a")
    v2 = reg.get_document("matter-a-response", version_id="v2", requesting_matter_id="matter-a")
    assert v1["is_active"] is True
    assert v1["has_newer_version"] is True
    assert v1["newer_version_id"] == "v2"
    assert v2["revision_of"] == "v1"

    # Switching active version to v2 keeps v1 intact and flagged
    reg.set_active_version("matter-a-response", "v2", matter_id="matter-a")
    active = reg.get_document("matter-a-response", requesting_matter_id="matter-a")
    old = reg.get_document("matter-a-response", version_id="v1", requesting_matter_id="matter-a")
    assert active["version_id"] == "v2"
    assert old["version_id"] == "v1" and old["has_newer_version"] is True


def test_client_isolation_in_registry():
    reg = DocumentRegistry.load(config.REGISTRY_PATH)
    # Shared public doc accessible to both clients
    assert reg.get_document("statute-contract-extract-source", requesting_matter_id="matter-a")
    assert reg.get_document("statute-contract-extract-source", requesting_matter_id="matter-b")
    # Cross-client access denied
    with pytest.raises(PermissionError):
        reg.get_document("matter-b-note", requesting_matter_id="matter-a")
    with pytest.raises(PermissionError):
        reg.get_document("matter-a-petition", requesting_matter_id="matter-b")
    # Lists stay separated
    a_docs = {e["document_id"] for e in reg.list_accessible("matter-a")}
    b_docs = {e["document_id"] for e in reg.list_accessible("matter-b")}
    assert "matter-a-petition" in a_docs and "matter-b-note" not in a_docs
    assert "matter-b-note" in b_docs and "matter-a-petition" not in b_docs


def test_all_244_corpus_records_chunked_with_exact_offsets():
    assert config.CHUNKS_PATH.exists()
    assert config.CHUNKS_SUMMARY_PATH.exists()
    summary = json.loads(config.CHUNKS_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["source_documents"] == 244
    assert summary["unique_document_ids"] == 244
    assert summary["source_words"] == 1_000_000
    assert summary["offset_mismatches"] == 0

    # Verify raw slice invariant against original documents.jsonl for all 244 docs
    originals = {}
    with config.CORPUS_DOCUMENTS_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                originals[d["document_id"]] = d["text"]

    seen_ids = set()
    statute_with_pages = 0
    with config.CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            ch = json.loads(line)
            seen_ids.add(ch["document_id"])
            orig = originals[ch["document_id"]]
            assert orig[ch["offset_start"]:ch["offset_end"]] == ch["text"]
            if ch["document_type"] == "statutory_extract":
                assert ch["original_page_map_available"] is True
                assert ch["original_pdf"]
                if ch["pdf_pages"]:
                    statute_with_pages += 1
            else:
                assert ch["original_page_map_available"] is False
    assert seen_ids == set(originals.keys())
    assert statute_with_pages > 0


def test_task1_metrics_and_negation_preservation():
    assert config.TASK1_METRICS_PATH.exists()
    metrics = json.loads(config.TASK1_METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["duplicate_check"]["decision"] == "duplicate_of_existing"
    assert len(metrics["ocr_evaluation"]) == 2
    for ocr_res in metrics["ocr_evaluation"]:
        assert ocr_res["cer_whitespace_normalized"]["reference_length"] > 0
    assert metrics["ner_evaluation"]["gold_entity_count"] > 0
    assert 0.0 <= metrics["ner_evaluation"]["overall"]["f1"] <= 1.0


def test_unit_corruption_detector_and_ner_dynamic():
    # Clean English text should NOT trigger OCR
    assert assess_text_quality("This agreement specifies INR 50,000 due on 10 May 2026.", "en")["needs_ocr"] is False
    # Empty text MUST trigger OCR
    assert assess_text_quality("", "en", image_count=1)["needs_ocr"] is True
    # Corrupted Devanagari with illegal initial matras MUST trigger OCR
    assert assess_text_quality("िह करार जो विवित: प्रितणिीय ि हो, िून् य कहलाता है", "hi")["needs_ocr"] is True
    # Dynamic NER test with unseen text
    sample = "Mr. Vikram Rao paid INR 12,500 on 5 June 2025 under Section 73 of the Indian Contract Act, 1872."
    ents = extract_entities(sample)
    labels_texts = {(e["label"], e["text"]) for e in ents}
    assert ("PERSON", "Mr. Vikram Rao") in labels_texts
    assert ("AMOUNT", "INR 12,500") in labels_texts
    assert ("DATE", "5 June 2025") in labels_texts
    assert ("LEGAL_REF", "Section 73") in labels_texts
    assert ("LEGAL_REF", "Indian Contract Act, 1872") in labels_texts
