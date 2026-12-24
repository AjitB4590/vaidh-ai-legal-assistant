"""End-to-end Phase 4 runner (Task 3: Train, Ablate, Freeze & Evaluate Legal Passage Reranker).

Strict experimental protocol:
1. Loads curated `vaidh/data/curated/reranker_pairs.jsonl` (80 checked rows across 16 train families).
2. Re-runs comprehensive leakage audit (train vs val families/docs, public_eval, dev, Q01-Q10 refs,
   60-char quoted-text shingles, Client A/B private docs). Aborts if any violation exists.
3. Precomputes fixed `all-MiniLM-L6-v2` embeddings + 5 lexical features offline on CPU.
4. One-change ablation:
   - Config A (`hard_negatives`): RankNet pairwise loss on (positive, hard_negative) pairs.
   - Config B (`random_negatives_only`): RankNet pairwise loss on (positive, random_negative) pairs.
   Everything else (positives, model architecture, features, seed, val set, hyperparameter grid) is IDENTICAL.
5. Hyperparameter selection & preferred configuration choice use **held-out validation MRR@5 ONLY**.
6. Retrains BOTH Config A and Config B on ALL 16 curated families with the selected hyperparameters,
   saves `.pt` checkpoints, and **FREEZES both** before public evaluation.
7. Evaluates `Hybrid`, `Hybrid + Config A`, and `Hybrid + Config B` on the EXACT frozen Phase 2
   top-20 Hybrid candidate pools for Q01–Q10 (never injects gold passages).
8. Reports both **Recall@5 and MRR@5** (per-query + 10-query average, document-level & passage-level).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.evaluation_task2 import evaluate_rankings
from src.reranker import (
    build_pair_features,
    compute_validation_mrr5,
    load_reranker_checkpoint,
    run_leakage_audit,
    save_reranker_checkpoint,
    train_ranknet_reranker,
)


def _setup_logging() -> logging.Logger:
    config.ensure_dirs()
    logger = logging.getLogger("vaidh.phase4")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    fh = logging.FileHandler(config.PHASE4_LOG_PATH, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _ram_mib() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _build_pairwise_tuples(
    rows: List[Dict[str, Any]],
    feat_by_rowid: Dict[str, np.ndarray],
    neg_type: str,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build (pos_feat, neg_feat) pairs per question using the specified negative type ONLY."""
    by_q: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for r in rows:
        q = by_q.setdefault(r["question_id"], {"pos": [], "neg": []})
        if r["label"] == 1:
            q["pos"].append(feat_by_rowid[r["row_id"]])
        elif r["sample_type"] == neg_type:
            q["neg"].append(feat_by_rowid[r["row_id"]])

    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for qid in sorted(by_q.keys()):
        for p in by_q[qid]["pos"]:
            for n in by_q[qid]["neg"]:
                pairs.append((p, n))
    return pairs


def _build_val_groups(
    rows: List[Dict[str, Any]],
    feat_by_rowid: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    """Build full validation pool per held-out question (positives + hard negs + random negs)."""
    groups: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if r["dataset_split"] != "val":
            continue
        g = groups.setdefault(r["question_id"], {"features": [], "labels": [], "types": []})
        g["features"].append(feat_by_rowid[r["row_id"]])
        g["labels"].append(int(r["label"]))
        g["types"].append(r["sample_type"])
    for qid, g in groups.items():
        g["features"] = np.stack(g["features"]).astype(np.float32)
    return groups


def main() -> None:
    t0 = time.perf_counter()
    logger = _setup_logging()
    logger.info("=== Vaidh Phase 4 (Task 3: Reranker Training & Ablation) Start ===")
    logger.info("Initial RSS RAM: %.1f MiB", _ram_mib())

    # 1. Load curated pairs & re-run leakage audit
    pairs_rows = _load_jsonl(config.RERANKER_PAIRS_PATH)
    audit = run_leakage_audit(
        pairs=pairs_rows,
        splits_path=config.CORPUS_SPLITS_PATH,
        references_path=config.RETRIEVAL_REFERENCES_PATH,
        corpus_docs_path=config.CORPUS_DOCUMENTS_PATH,
    )
    config.RERANKER_LEAKAGE_AUDIT_PATH.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not audit["passed"]:
        raise RuntimeError(f"Leakage audit FAILED: {audit['violations']}")
    logger.info(
        "Leakage audit PASS: %d rows | %d questions (%d train / %d val) | %d train fams / %d val fams | 0 violations",
        audit["total_rows"],
        audit["distinct_questions"],
        audit["train_questions"],
        audit["val_questions"],
        len(audit["train_case_families"]),
        len(audit["val_case_families"]),
    )

    # 2. Load cached offline encoder to compute fixed 384-dim embeddings (never fine-tuned; reranker MLP trains)
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(config.DENSE_MODEL_NAME, device="cpu", local_files_only=True)
    encoder.max_seq_length = 256
    logger.info("Loaded frozen encoder %s offline (RAM=%.1f MiB)", config.DENSE_MODEL_NAME, _ram_mib())

    unique_questions = sorted({r["question"] for r in pairs_rows})
    q_embs = encoder.encode(unique_questions, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    q_emb_map = {q: e for q, e in zip(unique_questions, q_embs)}

    passages = [r["exact_passage"] for r in pairs_rows]
    p_embs = encoder.encode(passages, batch_size=32, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    feat_by_rowid: Dict[str, np.ndarray] = {}
    for r, pe in zip(pairs_rows, p_embs):
        feat_by_rowid[r["row_id"]] = build_pair_features(q_emb_map[r["question"]], pe, r["question"], r["exact_passage"])

    train_rows = [r for r in pairs_rows if r["dataset_split"] == "train"]
    val_groups = _build_val_groups(pairs_rows, feat_by_rowid)

    tr_pairs_a = _build_pairwise_tuples(train_rows, feat_by_rowid, neg_type="hard_negative")
    tr_pairs_b = _build_pairwise_tuples(train_rows, feat_by_rowid, neg_type="random_negative")
    all_pairs_a = _build_pairwise_tuples(pairs_rows, feat_by_rowid, neg_type="hard_negative")
    all_pairs_b = _build_pairwise_tuples(pairs_rows, feat_by_rowid, neg_type="random_negative")
    logger.info(
        "Pairwise sets: train A=%d, train B=%d | full retrain A=%d, full retrain B=%d | val_questions=%d",
        len(tr_pairs_a),
        len(tr_pairs_b),
        len(all_pairs_a),
        len(all_pairs_b),
        len(val_groups),
    )

    # 3. Hyperparameter tuning on held-out VALIDATION MRR@5 ONLY (never public Q01-Q10!)
    grid = [
        {"hidden_dim": 128, "dropout": 0.15, "lr": 1e-3, "weight_decay": 1e-2, "epochs": 35},
        {"hidden_dim": 128, "dropout": 0.25, "lr": 5e-4, "weight_decay": 2e-2, "epochs": 45},
        {"hidden_dim": 64, "dropout": 0.20, "lr": 1e-3, "weight_decay": 5e-2, "epochs": 40},
    ]

    tuning_results: List[Dict[str, Any]] = []
    best_a = (-1.0, None, None, None)  # (val_mrr, -final_loss, cfg, logs)
    best_b = (-1.0, None, None, None)

    for cfg_idx, hp in enumerate(grid, start=1):
        model_a, logs_a = train_ranknet_reranker(tr_pairs_a, val_groups=val_groups, seed=42, **hp)
        mrr_a, pq_a = compute_validation_mrr5(model_a, val_groups)
        loss_a = logs_a[-1]["train_ranknet_loss"]

        model_b, logs_b = train_ranknet_reranker(tr_pairs_b, val_groups=val_groups, seed=42, **hp)
        mrr_b, pq_b = compute_validation_mrr5(model_b, val_groups)
        loss_b = logs_b[-1]["train_ranknet_loss"]

        # Measure validation hard-negative margin (tie-breaker if val MRR@5 ties at 1.0!)
        val_hn_margin_a = _mean_val_hard_neg_margin(model_a, pairs_rows, feat_by_rowid)
        val_hn_margin_b = _mean_val_hard_neg_margin(model_b, pairs_rows, feat_by_rowid)

        tuning_results.append(
            {
                "grid_id": cfg_idx,
                "hyperparams": hp,
                "config_a_hard_neg": {
                    "val_mrr_at_5": mrr_a,
                    "val_per_question_mrr": pq_a,
                    "val_hard_neg_margin": round(val_hn_margin_a, 4),
                    "final_train_loss": loss_a,
                },
                "config_b_random_neg": {
                    "val_mrr_at_5": mrr_b,
                    "val_per_question_mrr": pq_b,
                    "val_hard_neg_margin": round(val_hn_margin_b, 4),
                    "final_train_loss": loss_b,
                },
            }
        )
        logger.info(
            "Grid %d %s | Config A val MRR@5=%.4f (hn_margin=%.3f, loss=%.4f) | Config B val MRR@5=%.4f (hn_margin=%.3f, loss=%.4f)",
            cfg_idx,
            hp,
            mrr_a,
            val_hn_margin_a,
            loss_a,
            mrr_b,
            val_hn_margin_b,
            loss_b,
        )

        # Select by val MRR@5 first, tie-break by val hard-negative score margin
        if (mrr_a, val_hn_margin_a) > (best_a[0], best_a[1] if best_a[1] is not None else -1e9):
            best_a = (mrr_a, val_hn_margin_a, hp, logs_a)
        if (mrr_b, val_hn_margin_b) > (best_b[0], best_b[1] if best_b[1] is not None else -1e9):
            best_b = (mrr_b, val_hn_margin_b, hp, logs_b)

    # Choose preferred configuration strictly on validation (MRR@5, tie-broken by val hard-neg margin)
    if (best_a[0], best_a[1]) >= (best_b[0], best_b[1]):
        preferred_config = "config_a_hard_neg"
        chosen_hp = best_a[2]
        selection_reason = (
            f"Selected Config A (hard negatives) on held-out validation: "
            f"val MRR@5={best_a[0]:.4f} (hn_margin={best_a[1]:.4f}) vs Config B "
            f"val MRR@5={best_b[0]:.4f} (hn_margin={best_b[1]:.4f})."
        )
    else:
        preferred_config = "config_b_random_neg"
        chosen_hp = best_b[2]
        selection_reason = (
            f"Selected Config B (random negatives) on held-out validation: "
            f"val MRR@5={best_b[0]:.4f} (hn_margin={best_b[1]:.4f}) vs Config A "
            f"val MRR@5={best_a[0]:.4f} (hn_margin={best_a[1]:.4f})."
        )
    logger.info("VALIDATION SELECTION: %s | chosen_hp=%s", selection_reason, chosen_hp)

    # 4. Retrain BOTH configurations on ALL 16 curated families with the chosen hyperparameters, then FREEZE!
    final_a, final_logs_a = train_ranknet_reranker(all_pairs_a, val_groups=None, seed=42, **chosen_hp)
    final_b, final_logs_b = train_ranknet_reranker(all_pairs_b, val_groups=None, seed=42, **chosen_hp)

    meta_common = {
        "architecture": "PairwiseMLPReranker",
        "objective": "RankNet logistic pairwise loss (Burges et al., 2005)",
        "encoder": config.DENSE_MODEL_NAME,
        "hyperparams": chosen_hp,
        "frozen_before_public_eval": True,
        "dataset_rows_total": len(pairs_rows),
        "distinct_questions": audit["distinct_questions"],
        "case_families": len(audit["train_case_families"]) + len(audit["val_case_families"]),
    }
    ckpt_a = save_reranker_checkpoint(
        final_a,
        {**meta_common, "config_name": "config_a_hard_neg", "negative_type": "hard_negative", "train_pair_count": len(all_pairs_a)},
        config.RERANKER_A_DIR,
    )
    ckpt_b = save_reranker_checkpoint(
        final_b,
        {**meta_common, "config_name": "config_b_random_neg", "negative_type": "random_negative", "train_pair_count": len(all_pairs_b)},
        config.RERANKER_B_DIR,
    )
    logger.info("Saved & froze checkpoints: %s | %s", ckpt_a, ckpt_b)

    # Reload frozen checkpoints cleanly (verifies persistence!)
    frozen_a, _ = load_reranker_checkpoint(config.RERANKER_A_DIR)
    frozen_b, _ = load_reranker_checkpoint(config.RERANKER_B_DIR)

    # 5. Evaluate Hybrid baseline, Config A, and Config B on the EXACT frozen Phase 2 top-20 Hybrid pools
    hybrid_runs = json.loads(config.TASK2_RANKINGS_PATH.read_text(encoding="utf-8"))["rankings"]["hybrid"]
    rankings_out: Dict[str, List[Dict[str, Any]]] = {
        "hybrid_baseline": [],
        "hybrid_plus_config_a_hard_neg": [],
        "hybrid_plus_config_b_random_neg": [],
    }

    with torch.no_grad():
        for run in hybrid_runs:
            qid = run["query_id"]
            question = run["question_used"]
            pool = run["results"]  # Exact frozen pool (up to 20 passages; NEVER inject gold passages!)

            # Baseline unchanged
            rankings_out["hybrid_baseline"].append(
                {
                    "query_id": qid,
                    "question_used": question,
                    "filters": run["filters"],
                    "filter_stats": run["filter_stats"],
                    "results": pool,
                }
            )

            q_emb = encoder.encode([question], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)[0]
            p_texts = [h["text"] for h in pool]
            p_emb_mat = encoder.encode(p_texts, batch_size=20, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            feats = np.stack(
                [build_pair_features(q_emb, p_emb_mat[i], question, p_texts[i]) for i in range(len(pool))]
            ).astype(np.float32)
            feats_t = torch.tensor(feats, dtype=torch.float32)

            for key, model in (
                ("hybrid_plus_config_a_hard_neg", frozen_a),
                ("hybrid_plus_config_b_random_neg", frozen_b),
            ):
                scores = model(feats_t).cpu().numpy()
                reranked = []
                for idx, hit in enumerate(pool):
                    item = dict(hit)
                    item["base_hybrid_score"] = hit["score"]
                    item["base_hybrid_rank"] = hit["rank"]
                    item["reranker_score"] = round(float(scores[idx]), 6)
                    item["score"] = round(float(scores[idx]), 6)
                    item["method"] = key
                    reranked.append(item)
                reranked.sort(key=lambda x: (-x["reranker_score"], x["base_hybrid_rank"]))
                for new_rk, item in enumerate(reranked, start=1):
                    item["rank"] = new_rk
                rankings_out[key].append(
                    {
                        "query_id": qid,
                        "question_used": question,
                        "filters": run["filters"],
                        "filter_stats": run["filter_stats"],
                        "results": reranked,
                    }
                )

    # Save frozen rankings BEFORE scoring
    config.RERANKER_RANKINGS_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "preferred_config_from_validation": preferred_config,
                "pool_policy": "exact_frozen_phase2_hybrid_top20_no_gold_injection",
                "rankings": rankings_out,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 6. Score all three orders on Q01–Q10 with exact Phase 2 matching rules (both Recall@5 & MRR@5!)
    refs_by_query = {
        r["query_id"]: r["relevant_passages"]
        for r in _load_jsonl(config.RETRIEVAL_REFERENCES_PATH)
    }
    eval_res = evaluate_rankings(
        rankings_by_method=rankings_out,
        references_by_query=refs_by_query,
        k=5,
        overlap_threshold=0.25,
    )

    for m_key in (
        "hybrid_baseline",
        "hybrid_plus_config_a_hard_neg",
        "hybrid_plus_config_b_random_neg",
    ):
        m = eval_res["methods"][m_key]
        logger.info(
            "PUBLIC EVAL %-32s | Doc R@5=%.4f MRR@5=%.4f | Pas R@5=%.4f MRR@5=%.4f",
            m_key,
            m["mean_document_recall_at_5"],
            m["mean_document_mrr_at_5"],
            m["mean_passage_recall_at_5"],
            m["mean_passage_mrr_at_5"],
        )

    elapsed = round(time.perf_counter() - t0, 2)
    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "rss_ram_mib": round(_ram_mib(), 1),
        "method_and_paper": {
            "architecture": "PairwiseMLPReranker (774 -> 128 -> 32 -> 1)",
            "objective": "RankNet logistic pairwise loss: softplus(-(s(q,p+) - s(q,p-)))",
            "papers": [
                "Burges et al. (2005), Learning to Rank using Gradient Descent (RankNet, ICML 2005)",
                "Reimers & Gurevych (2019), Sentence-BERT (all-MiniLM-L6-v2 fixed encoder)",
            ],
            "ablation_single_change": "negative sampling type: hard_negative (Config A) vs random_negative (Config B)",
        },
        "dataset_summary": {
            "total_rows": audit["total_rows"],
            "distinct_questions": audit["distinct_questions"],
            "train_questions": audit["train_questions"],
            "val_questions": audit["val_questions"],
            "train_case_families": audit["train_case_families"],
            "val_case_families": audit["val_case_families"],
            "leakage_audit_passed": audit["passed"],
        },
        "validation_tuning": {
            "selection_metric": "held_out_validation_mrr_at_5 (tie-break: val_hard_neg_margin)",
            "grid_results": tuning_results,
            "preferred_config": preferred_config,
            "chosen_hyperparams": chosen_hp,
            "selection_reason": selection_reason,
        },
        "final_training_logs": {
            "config_a_hard_neg_last5": final_logs_a[-5:],
            "config_a_hard_neg_epoch1": final_logs_a[0],
            "config_b_random_neg_last5": final_logs_b[-5:],
            "config_b_random_neg_epoch1": final_logs_b[0],
        },
        "public_evaluation": eval_res,
        "checkpoints": {
            "config_a": "models/reranker_config_a/model.pt",
            "config_b": "models/reranker_config_b/model.pt",
        },
    }
    config.RERANKER_METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved Phase 4 metrics to %s (elapsed=%.2fs)", config.RERANKER_METRICS_PATH, elapsed)
    logger.info("=== Vaidh Phase 4 Complete ===")


def _mean_val_hard_neg_margin(
    model,
    pairs_rows: List[Dict[str, Any]],
    feat_by_rowid: Dict[str, np.ndarray],
) -> float:
    """Mean(score(pos) - score(hard_neg)) on held-out validation families (for tie-breaking)."""
    model.eval()
    by_q: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for r in pairs_rows:
        if r["dataset_split"] != "val":
            continue
        q = by_q.setdefault(r["question_id"], {"pos": [], "hn": []})
        if r["label"] == 1:
            q["pos"].append(feat_by_rowid[r["row_id"]])
        elif r["sample_type"] == "hard_negative":
            q["hn"].append(feat_by_rowid[r["row_id"]])
    margins: List[float] = []
    with torch.no_grad():
        for g in by_q.values():
            p_sc = model(torch.tensor(np.stack(g["pos"]), dtype=torch.float32)).cpu().numpy()
            n_sc = model(torch.tensor(np.stack(g["hn"]), dtype=torch.float32)).cpu().numpy()
            for ps in p_sc:
                for ns in n_sc:
                    margins.append(float(ps - ns))
    return float(np.mean(margins)) if margins else 0.0


if __name__ == "__main__":
    main()
