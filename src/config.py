"""Central path configuration for the Vaidh AI Legal Assistant project.

All paths resolve relative to the workspace root so the project stays portable
across machines and never modifies the original student-pack files.
"""

from pathlib import Path

# Project root: .../vaidh
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Read-only student pack location: .../Applied_AI_Student_Pack
PACK_ROOT: Path = PROJECT_ROOT.parent / "Applied_AI_Student_Pack"
PACK_DATA_DIR: Path = PACK_ROOT / "data"

# Key read-only assignment inputs
REQUIRED_INPUTS_PATH: Path = PACK_DATA_DIR / "required_inputs.json"
DOCUMENT_MANIFEST_PATH: Path = PACK_DATA_DIR / "document_manifest.json"
CORPUS_DOCUMENTS_PATH: Path = PACK_DATA_DIR / "clean_corpus" / "documents.jsonl"
CORPUS_SPLITS_PATH: Path = PACK_DATA_DIR / "clean_corpus" / "splits.jsonl"
OCR_GROUND_TRUTH_PATH: Path = PACK_DATA_DIR / "references" / "ocr_ground_truth.jsonl"
RETRIEVAL_QUERIES_PATH: Path = PACK_DATA_DIR / "evaluation" / "retrieval_queries.jsonl"
RETRIEVAL_REFERENCES_PATH: Path = PACK_DATA_DIR / "evaluation" / "retrieval_reference_passages.jsonl"

# Writable project directories (inside vaidh/)
DATA_CURATED_DIR: Path = PROJECT_ROOT / "data" / "curated"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
PAGE_IMAGES_DIR: Path = ARTIFACTS_DIR / "page_images"
INDEXES_DIR: Path = ARTIFACTS_DIR / "indexes"
GRAPH_DIR: Path = ARTIFACTS_DIR / "graph"
PREDICTIONS_DIR: Path = ARTIFACTS_DIR / "predictions"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
EVALUATION_DIR: Path = PROJECT_ROOT / "evaluation"

# Phase 1 artifact files
REGISTRY_PATH: Path = ARTIFACTS_DIR / "registry.json"
EXTRACTED_DOCS_PATH: Path = ARTIFACTS_DIR / "extracted_docs.jsonl"
CHUNKS_PATH: Path = ARTIFACTS_DIR / "chunks.jsonl"
CHUNKS_SUMMARY_PATH: Path = ARTIFACTS_DIR / "chunks_summary.json"
NER_EVAL_SAMPLE_PATH: Path = DATA_CURATED_DIR / "ner_eval_sample.json"
TASK1_METRICS_PATH: Path = EVALUATION_DIR / "task1_metrics.json"
PHASE1_LOG_PATH: Path = LOGS_DIR / "phase1_ingestion.log"

# Phase 2 artifact files
DENSE_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
BM25_INDEX_PATH: Path = INDEXES_DIR / "bm25_index.pkl"
DENSE_INDEX_PATH: Path = INDEXES_DIR / "dense_faiss.index"
DENSE_EMBEDDINGS_PATH: Path = INDEXES_DIR / "dense_embeddings.npy"
INDEX_META_PATH: Path = INDEXES_DIR / "index_metadata.json"
Q10_DERIVED_PATH: Path = PREDICTIONS_DIR / "q10_derived_question.json"
TASK2_RANKINGS_PATH: Path = PREDICTIONS_DIR / "task2_rankings.json"
TASK2_ANSWERS_PATH: Path = PREDICTIONS_DIR / "task2_answers.json"
TASK2_METRICS_PATH: Path = EVALUATION_DIR / "task2_metrics.json"
PHASE2_LOG_PATH: Path = LOGS_DIR / "phase2_retrieval.log"

# Phase 3 (GraphRAG) artifact files
LEGAL_GRAPH_PATH: Path = GRAPH_DIR / "legal_graph.json"
GRAPHRAG_COMPARISON_PATH: Path = PREDICTIONS_DIR / "task3_graphrag_comparison.json"
GRAPHRAG_METRICS_PATH: Path = EVALUATION_DIR / "task3_graphrag_metrics.json"
PHASE3_LOG_PATH: Path = LOGS_DIR / "phase3_graphrag.log"

# Phase 4 (Task 3: Passage Reranker) artifact files
MODELS_DIR: Path = PROJECT_ROOT / "models"
RERANKER_PAIRS_PATH: Path = DATA_CURATED_DIR / "reranker_pairs.jsonl"
RERANKER_A_DIR: Path = MODELS_DIR / "reranker_config_a"
RERANKER_B_DIR: Path = MODELS_DIR / "reranker_config_b"
RERANKER_LEAKAGE_AUDIT_PATH: Path = EVALUATION_DIR / "task4_leakage_audit.json"
RERANKER_METRICS_PATH: Path = EVALUATION_DIR / "task4_reranker_metrics.json"
RERANKER_RANKINGS_PATH: Path = PREDICTIONS_DIR / "task4_reranker_rankings.json"
PHASE4_LOG_PATH: Path = LOGS_DIR / "phase4_reranker.log"

# Phase 5 (Task 4 Part 1: Dynamic Comparison & Claim Checking) artifact files
CLAIM_CHECKS_PATH: Path = PACK_DATA_DIR / "references" / "claim_checks.jsonl"
REVIEW_EXAMPLE_PATH: Path = PACK_DATA_DIR / "references" / "review_example.json"  # TEST/EVAL CHECKING ONLY
CLIENT_A_COMPARISON_PATH: Path = PREDICTIONS_DIR / "task5_client_a_comparison.json"
CLAIM_RESULTS_PATH: Path = PREDICTIONS_DIR / "task5_claim_checks.json"
PHASE5_METRICS_PATH: Path = EVALUATION_DIR / "task5_phase5_metrics.json"
PHASE5_LOG_PATH: Path = LOGS_DIR / "phase5_comparison_claims.log"

# Phase 6 (Task 4 Part 2: Meeting Semantic Role Classifier & Client A Minutes)
MEETINGS_DIR: Path = PACK_DATA_DIR / "meetings"
MEETING_TRAIN_PATH: Path = MEETINGS_DIR / "train.jsonl"
MEETING_DEV_PATH: Path = MEETINGS_DIR / "dev.jsonl"
MEETING_PUBLIC_EVAL_PATH: Path = MEETINGS_DIR / "public_eval.jsonl"
MEETING_SCHEMA_PATH: Path = MEETINGS_DIR / "label_schema.json"
MEETING_MANIFEST_PATH: Path = MEETINGS_DIR / "meeting_manifest.jsonl"
MEETING_MODEL_BASE_DIR: Path = MODELS_DIR / "meeting_classifier"
MEETING_BASELINE_CKPT_DIR: Path = MEETING_MODEL_BASE_DIR / "baseline"
MEETING_TRAINED_CKPT_DIR: Path = MEETING_MODEL_BASE_DIR / "trained"
MEETING_BASELINE_PREDS_PATH: Path = PREDICTIONS_DIR / "task6_meeting_baseline_preds.json"
MEETING_TRAINED_PREDS_PATH: Path = PREDICTIONS_DIR / "task6_meeting_trained_preds.json"
CLIENT_A_MINUTES_PATH: Path = PREDICTIONS_DIR / "task6_client_a_minutes.json"
PHASE6_METRICS_PATH: Path = EVALUATION_DIR / "task6_meeting_metrics.json"
PHASE6_LOG_PATH: Path = LOGS_DIR / "phase6_meetings.log"

# Phase 7 (Task 5: Dependability, Client Isolation, Versioning & Performance)
PHASE7_METRICS_PATH: Path = EVALUATION_DIR / "task7_dependability_metrics.json"
PHASE7_LOG_PATH: Path = LOGS_DIR / "phase7_dependability.log"


def ensure_dirs() -> None:
    """Create writable output directories if they do not exist."""
    for directory in (
        DATA_CURATED_DIR,
        ARTIFACTS_DIR,
        PAGE_IMAGES_DIR,
        INDEXES_DIR,
        GRAPH_DIR,
        PREDICTIONS_DIR,
        LOGS_DIR,
        EVALUATION_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
