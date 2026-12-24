"""End-to-end Phase 1 runner for the Vaidh AI Legal Assistant.

Runs Task 1 strictly inside `vaidh/` without modifying any files in `Applied_AI_Student_Pack/`:
1. Reads `required_inputs.json` and `document_manifest.json` (zero hardcoding).
2. Extracts the 4 required public PDF pages + all 5 one-page client PDFs
   (native text first, corruption-aware EasyOCR EN/HI fallback).
3. Performs SHA-256 duplicate detection on `statute_contract_source_hi_duplicate.pdf`
   (records alias without re-extracting or duplicating logical documents).
4. Runs dynamic NER + negation-span extraction on every extracted page.
5. Saves document registry (preserving Client A/B scopes and v1/v2 versions).
6. Chunks all 244 corpus records (1,000,000 words) without recleaning, preserving exact offsets.
7. Evaluates OCR (CER + critical-token checks) and NER (Precision/Recall/F1).
8. Writes artifacts, metrics, and detailed logs under `vaidh/`.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import psutil

# Ensure `src` is importable when running as `python scripts/run_phase1.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.chunking import build_corpus_chunks
from src.evaluation_task1 import check_critical_tokens, compute_cer, evaluate_ner
from src.ingestion import compute_file_sha256, extract_pdf_page
from src.ner import extract_entities, extract_negation_spans
from src.registry import DocumentRegistry


def _setup_logging() -> logging.Logger:
    config.ensure_dirs()
    logger = logging.getLogger("vaidh.phase1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    fh = logging.FileHandler(config.PHASE1_LOG_PATH, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _ram_mib() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _index_manifest(manifest: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    pub = {d["path"].replace("\\", "/"): d for d in manifest.get("public_raw_documents", [])}
    priv = {d["path"].replace("\\", "/"): d for d in manifest.get("private_matter_documents", [])}
    return pub, priv


def main() -> None:
    t0 = time.perf_counter()
    logger = _setup_logging()
    logger.info("=== Vaidh Phase 1 (Task 1) Ingestion Pipeline Start ===")
    logger.info("Pack root (read-only): %s", config.PACK_ROOT)
    logger.info("Project root (writable): %s", config.PROJECT_ROOT)
    logger.info("Initial RSS RAM: %.1f MiB", _ram_mib())

    req = json.loads(config.REQUIRED_INPUTS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(config.DOCUMENT_MANIFEST_PATH.read_text(encoding="utf-8"))
    pub_manifest, priv_manifest = _index_manifest(manifest)

    registry = DocumentRegistry([])
    extracted_pages: List[Dict[str, Any]] = []
    ocr_by_doc: Dict[str, Dict[str, Any]] = {}
    pred_entities_by_key: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}

    # 1. Process ONLY the four required public PDF pages
    for item in req["pdf_processing_samples"]:
        rel_path = item["path"].replace("\\", "/")
        meta = pub_manifest[rel_path]
        doc_id = meta["document_id"]
        version_id = meta["version_id"]
        language = item.get("language", meta.get("language", "en"))
        synthetic = bool(item.get("synthetic", meta.get("synthetic", False)))
        pages = item["pages"]

        for page_num in pages:
            logger.info("Processing public PDF: %s (page %d, lang=%s)", rel_path, page_num, language)
            ep = extract_pdf_page(
                pdf_path=config.PACK_ROOT / rel_path,
                source_file_rel=rel_path,
                page_number=int(page_num),
                document_id=doc_id,
                version_id=version_id,
                matter_id=None,
                scope="shared_public",
                language=language,
                synthetic=synthetic,
                page_image_dir=config.PAGE_IMAGES_DIR,
            )
            ep.entities = extract_entities(
                ep.selected_text,
                document_id=doc_id,
                version_id=version_id,
                matter_id=None,
                page=int(page_num),
                source_file=rel_path,
            )
            ep.negation_spans = extract_negation_spans(ep.selected_text)
            pred_entities_by_key[(doc_id, version_id, int(page_num))] = ep.entities
            extracted_pages.append(ep.to_dict())

            if synthetic:
                ocr_by_doc[doc_id] = ep.to_dict()

            reg_res = registry.register(
                document_id=doc_id,
                version_id=version_id,
                source_file=rel_path,
                sha256_hex=ep.file_sha256,
                scope="shared_public",
                matter_id=None,
                language=language,
                synthetic=synthetic,
                title=meta.get("purpose"),
                is_active=True,
                pages_processed=[int(page_num)],
                text_sha256=ep.text_sha256,
                extraction_method=ep.selected_method,
                page_image_paths=[ep.page_image_path] if ep.page_image_path else [],
            )
            logger.info(
                "  -> method=%s | entities=%d | negations=%d | registry=%s | RAM=%.1f MiB",
                ep.selected_method,
                len(ep.entities),
                len(ep.negation_spans),
                reg_res["decision"],
                _ram_mib(),
            )

    # 2. Duplicate upload check (Hindi duplicate PDF — MUST NOT re-extract or duplicate record)
    dup_info = req["duplicate_check"]
    dup_rel = dup_info["alias"].replace("\\", "/")
    dup_sha = compute_file_sha256(config.PACK_ROOT / dup_rel)
    dup_res = registry.register(
        document_id="statute-contract-source-hi-duplicate",
        version_id="duplicate-check",
        source_file=dup_rel,
        sha256_hex=dup_sha,
        scope="shared_public",
        matter_id=None,
        language="hi",
        synthetic=False,
    )
    logger.info(
        "Duplicate check: %s -> decision=%s (matched=%s, sha256=%s)",
        dup_rel,
        dup_res["decision"],
        dup_res["entry"]["source_file"],
        dup_sha,
    )

    # 3. Process all 5 one-page client PDFs (Client A & Client B strictly scoped)
    client_groups = req["client_files"]
    for group_key in ("client_a", "client_b"):
        for rel_path_raw in client_groups[group_key]:
            rel_path = rel_path_raw.replace("\\", "/")
            meta = priv_manifest[rel_path]
            doc_id = meta["document_id"]
            version_id = meta["version_id"]
            matter_id = meta["matter_id"]
            language = meta.get("language", "en")
            is_active = bool(meta.get("active_at_start", True))

            logger.info(
                "Processing client PDF: %s (matter=%s, doc=%s@%s, active=%s)",
                rel_path,
                matter_id,
                doc_id,
                version_id,
                is_active,
            )
            ep = extract_pdf_page(
                pdf_path=config.PACK_ROOT / rel_path,
                source_file_rel=rel_path,
                page_number=1,
                document_id=doc_id,
                version_id=version_id,
                matter_id=matter_id,
                scope="private_client",
                language=language,
                synthetic=bool(meta.get("synthetic", True)),
                page_image_dir=config.PAGE_IMAGES_DIR,
            )
            ep.entities = extract_entities(
                ep.selected_text,
                document_id=doc_id,
                version_id=version_id,
                matter_id=matter_id,
                page=1,
                source_file=rel_path,
            )
            ep.negation_spans = extract_negation_spans(ep.selected_text)
            pred_entities_by_key[(doc_id, version_id, 1)] = ep.entities
            extracted_pages.append(ep.to_dict())

            reg_res = registry.register(
                document_id=doc_id,
                version_id=version_id,
                source_file=rel_path,
                sha256_hex=ep.file_sha256,
                scope="private_client",
                matter_id=matter_id,
                language=language,
                synthetic=bool(meta.get("synthetic", True)),
                title=meta.get("title"),
                revision_of=meta.get("revision_of"),
                is_active=is_active,
                pages_processed=[1],
                text_sha256=ep.text_sha256,
                extraction_method=ep.selected_method,
                page_image_paths=[ep.page_image_path] if ep.page_image_path else [],
            )
            logger.info(
                "  -> method=%s | entities=%d | negations=%d | registry=%s | RAM=%.1f MiB",
                ep.selected_method,
                len(ep.entities),
                len(ep.negation_spans),
                reg_res["decision"],
                _ram_mib(),
            )

    # 4. Save extracted docs & registry
    with config.EXTRACTED_DOCS_PATH.open("w", encoding="utf-8") as f:
        for row in extracted_pages:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    registry.save(config.REGISTRY_PATH)
    logger.info("Saved %d extracted pages to %s", len(extracted_pages), config.EXTRACTED_DOCS_PATH)
    logger.info("Saved registry (%s) to %s", registry.summary(), config.REGISTRY_PATH)

    # 5. Chunk all 244 corpus records (1,000,000 words) without recleaning
    logger.info("Chunking full legal corpus (244 records / 1,000,000 words)...")
    t_chunk = time.perf_counter()
    chunk_summary = build_corpus_chunks(
        documents_path=config.CORPUS_DOCUMENTS_PATH,
        splits_path=config.CORPUS_SPLITS_PATH,
        output_chunks_path=config.CHUNKS_PATH,
        output_summary_path=config.CHUNKS_SUMMARY_PATH,
        target_words=200,
        max_words=260,
        overlap_words=35,
    )
    logger.info(
        "Chunked %d docs (%d words) into %d chunks in %.2fs (offset mismatches: %d, RAM=%.1f MiB)",
        chunk_summary["source_documents"],
        chunk_summary["source_words"],
        chunk_summary["total_chunks"],
        time.perf_counter() - t_chunk,
        chunk_summary["offset_mismatches"],
        _ram_mib(),
    )

    # 6. Evaluate OCR against controlled synthetic ground truth (CER + critical tokens)
    ocr_eval_results: List[Dict[str, Any]] = []
    with config.OCR_GROUND_TRUTH_PATH.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            gt = json.loads(line)
            doc_id = gt["document_id"]
            pred_row = ocr_by_doc.get(doc_id)
            if pred_row is None:
                continue
            cer_exact = compute_cer(gt["reference_text"], pred_row["selected_text"], collapse_whitespace=False)
            cer_ws = compute_cer(gt["reference_text"], pred_row["selected_text"], collapse_whitespace=True)
            crit = check_critical_tokens(gt["reference_text"], pred_row["selected_text"])
            ocr_eval_results.append(
                {
                    "document_id": doc_id,
                    "source_file": gt["path"],
                    "language": gt["language"],
                    "extraction_method": pred_row["selected_method"],
                    "ocr_meta": pred_row.get("ocr_meta"),
                    "cer_exact_linebreaks": cer_exact,
                    "cer_whitespace_normalized": cer_ws,
                    "critical_token_preservation": crit,
                    "reference_text": gt["reference_text"],
                    "extracted_text": pred_row["selected_text"],
                }
            )
            logger.info(
                "OCR eval [%s/%s]: CER(ws_norm)=%.2f%% | CER(exact)=%.2f%% | critical=%d/%d",
                doc_id,
                gt["language"],
                cer_ws["cer_percent"],
                cer_exact["cer_percent"],
                crit["preserved_count"],
                crit["total_critical_tokens"],
            )

    # 7. Evaluate NER against curated sample (P / R / F1)
    ner_eval_sample = json.loads(config.NER_EVAL_SAMPLE_PATH.read_text(encoding="utf-8"))
    ner_metrics = evaluate_ner(
        gold_samples=ner_eval_sample["samples"],
        predicted_by_key=pred_entities_by_key,
        labels=ner_eval_sample["labels"],
    )
    logger.info(
        "NER eval (%d docs, %d gold entities): P=%.4f R=%.4f F1=%.4f (TP=%d FP=%d FN=%d)",
        ner_metrics["sample_documents"],
        ner_metrics["gold_entity_count"],
        ner_metrics["overall"]["precision"],
        ner_metrics["overall"]["recall"],
        ner_metrics["overall"]["f1"],
        ner_metrics["overall"]["tp"],
        ner_metrics["overall"]["fp"],
        ner_metrics["overall"]["fn"],
    )

    # 8. Save Phase 1 metrics report
    total_elapsed = round(time.perf_counter() - t0, 2)
    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": total_elapsed,
        "peak_or_final_rss_mib": round(_ram_mib(), 1),
        "registry_summary": registry.summary(),
        "duplicate_check": {
            "alias_file": dup_rel,
            "sha256": dup_sha,
            "decision": dup_res["decision"],
            "matched_primary": dup_res["entry"]["source_file"],
            "matched_document_id": dup_res["entry"]["document_id"],
        },
        "ocr_evaluation": ocr_eval_results,
        "ner_evaluation": ner_metrics,
        "corpus_chunking_summary": chunk_summary,
        "extracted_pages_summary": [
            {
                "document_id": r["document_id"],
                "version_id": r["version_id"],
                "matter_id": r["matter_id"],
                "scope": r["scope"],
                "source_file": r["source_file"],
                "page": r["page"],
                "language": r["language"],
                "selected_method": r["selected_method"],
                "corruption_reasons": r["quality_check"]["reasons"],
                "chars": len(r["selected_text"]),
                "entity_count": len(r["entities"]),
                "negation_count": len(r["negation_spans"]),
            }
            for r in extracted_pages
        ],
    }
    config.TASK1_METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved Task 1 metrics to %s", config.TASK1_METRICS_PATH)
    logger.info("=== Vaidh Phase 1 Complete in %.2fs ===", total_elapsed)


if __name__ == "__main__":
    main()
