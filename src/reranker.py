"""Lightweight CPU-trainable Legal Passage Reranker (RankNet pairwise MLP).

Method & Paper Citation:
- Pairwise learning-to-rank objective: RankNet / Bradley-Terry logistic pairwise loss
  (Burges et al., 2005, "Learning to Rank using Gradient Descent", ICML 2005):
      L(q, p+, p-) = softplus(-(s(q, p+) - s(q, p-)))
- Fixed semantic encoder representations: Sentence-BERT / all-MiniLM-L6-v2
  (Reimers & Gurevych, 2019, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks").
- Cross-interaction features (774-dim):
    [q_emb * p_emb (384), |q_emb - p_emb| (384), cos_sim (1),
     token_coverage (1), bigram_coverage (1), legal_num_match (1),
     jaccard_overlap (1), log_len_norm (1)]
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .retrieval import tokenize_legal

INPUT_DIM = 384 + 384 + 1 + 5  # 774

_LEGAL_NUM_RE = re.compile(r"\b(?:section|s\.|article|rule|clause)?\s*\d+[a-z]?(?:\(\d+\))?\b", re.I)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _bigrams(tokens: List[str]) -> Set[Tuple[str, str]]:
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def compute_lexical_features(query: str, passage: str) -> np.ndarray:
    """5 compact query-passage lexical interaction features (zero label leakage)."""
    q_toks = tokenize_legal(query)
    p_toks = tokenize_legal(passage)
    q_set = set(q_toks)
    p_set = set(p_toks)

    cov = (len(q_set & p_set) / len(q_set)) if q_set else 0.0
    jacc = (len(q_set & p_set) / len(q_set | p_set)) if (q_set or p_set) else 0.0

    q_bg = _bigrams(q_toks)
    p_bg = _bigrams(p_toks)
    bg_cov = (len(q_bg & p_bg) / len(q_bg)) if q_bg else 0.0

    q_nums = {re.sub(r"\s+", "", m.group(0).lower()) for m in _LEGAL_NUM_RE.finditer(query)}
    p_nums = {re.sub(r"\s+", "", m.group(0).lower()) for m in _LEGAL_NUM_RE.finditer(passage)}
    # Match bare digits too for robustness (e.g. "74" inside "s. 74")
    q_digits = set(re.findall(r"\b\d+[a-z]?\b", query.lower()))
    p_digits = set(re.findall(r"\b\d+[a-z]?\b", passage.lower()))
    if q_nums:
        num_match = len((q_nums & p_nums) | (q_digits & p_digits)) / max(len(q_digits or q_nums), 1)
        num_match = min(1.0, num_match)
    else:
        num_match = 0.0

    log_len = math.log1p(len(p_toks)) / 6.0  # ~0..1 for typical chunks
    return np.array([cov, bg_cov, num_match, jacc, log_len], dtype=np.float32)


def build_pair_features(
    q_emb: np.ndarray,
    p_emb: np.ndarray,
    query: str,
    passage: str,
) -> np.ndarray:
    """Build 774-dim interaction vector for one (query, passage) pair."""
    prod = q_emb * p_emb
    diff = np.abs(q_emb - p_emb)
    cos = np.array([float(np.dot(q_emb, p_emb))], dtype=np.float32)
    lex = compute_lexical_features(query, passage)
    return np.concatenate([prod, diff, cos, lex], axis=0).astype(np.float32)


class PairwiseMLPReranker(nn.Module):
    """Compact CPU-friendly PyTorch MLP relevance scorer producing continuous scores."""

    def __init__(self, input_dim: int = INPUT_DIM, hidden_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def compute_validation_mrr5(
    model: PairwiseMLPReranker,
    val_groups: Dict[str, Dict[str, Any]],
) -> Tuple[float, Dict[str, float]]:
    """Evaluate ranking MRR@5 averaged across held-out validation questions."""
    model.eval()
    per_q: Dict[str, float] = {}
    with torch.no_grad():
        for qid, group in sorted(val_groups.items()):
            feats = torch.tensor(group["features"], dtype=torch.float32)
            labels = group["labels"]
            scores = model(feats).cpu().numpy()
            order = np.argsort(-scores)[:5]
            rr = 0.0
            for rank, idx in enumerate(order, start=1):
                if labels[int(idx)] == 1:
                    rr = 1.0 / rank
                    break
            per_q[qid] = round(rr, 4)
    mean_mrr = sum(per_q.values()) / len(per_q) if per_q else 0.0
    return round(mean_mrr, 4), per_q


def train_ranknet_reranker(
    pair_tensors: List[Tuple[np.ndarray, np.ndarray]],
    val_groups: Optional[Dict[str, Dict[str, Any]]] = None,
    hidden_dim: int = 128,
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    epochs: int = 40,
    seed: int = 42,
) -> Tuple[PairwiseMLPReranker, List[Dict[str, Any]]]:
    """Train PairwiseMLPReranker with RankNet logistic pairwise loss on CPU."""
    set_seed(seed)
    model = PairwiseMLPReranker(input_dim=INPUT_DIM, hidden_dim=hidden_dim, dropout=dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    pos_mat = torch.tensor(np.stack([p for p, _ in pair_tensors]), dtype=torch.float32)
    neg_mat = torch.tensor(np.stack([n for _, n in pair_tensors]), dtype=torch.float32)
    n_pairs = pos_mat.shape[0]

    logs: List[Dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_pairs)
        pos_b = pos_mat[perm]
        neg_b = neg_mat[perm]

        optimizer.zero_grad()
        s_pos = model(pos_b)
        s_neg = model(neg_b)
        loss = F.softplus(-(s_pos - s_neg)).mean()
        loss.backward()
        optimizer.step()

        pair_acc = float((s_pos > s_neg).float().mean().item())
        row: Dict[str, Any] = {
            "epoch": epoch,
            "train_ranknet_loss": round(float(loss.item()), 5),
            "train_pair_acc": round(pair_acc, 4),
        }
        if val_groups is not None and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            val_mrr, _ = compute_validation_mrr5(model, val_groups)
            row["val_mrr_at_5"] = val_mrr
        logs.append(row)
    return model, logs


def save_reranker_checkpoint(
    model: PairwiseMLPReranker,
    config_dict: Dict[str, Any],
    output_dir: Path,
) -> Path:
    """Save PyTorch state dict + config metadata cleanly."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": model.input_dim,
            "hidden_dim": model.hidden_dim,
            "dropout": model.dropout,
            "config": config_dict,
        },
        ckpt_path,
    )
    (output_dir / "config.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
    return ckpt_path


def load_reranker_checkpoint(checkpoint_dir: Path) -> Tuple[PairwiseMLPReranker, Dict[str, Any]]:
    """Reload a frozen PairwiseMLPReranker checkpoint."""
    ckpt = torch.load(checkpoint_dir / "model.pt", map_location="cpu", weights_only=False)
    model = PairwiseMLPReranker(
        input_dim=int(ckpt["input_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("config", {})


def run_leakage_audit(
    pairs: List[Dict[str, Any]],
    splits_path: Path,
    references_path: Path,
    corpus_docs_path: Path,
) -> Dict[str, Any]:
    """Verify ZERO data leakage across train/val, public_eval, dev, references, and client files."""
    splits_map: Dict[str, Dict[str, str]] = {}
    with splits_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                splits_map[r["document_id"]] = r

    ref_docs: Set[str] = set()
    ref_shingles: Set[str] = set()
    with references_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                for p in r["relevant_passages"]:
                    ref_docs.add(p["document_id"])
                    norm = re.sub(r"\s+", " ", p["exact_text"].lower()).strip()
                    for i in range(0, max(0, len(norm) - 60) + 1, 30):
                        ref_shingles.add(norm[i:i + 60])

    # Load full reference documents' case families
    non_train_fams = {
        r["case_family_id"] for r in splits_map.values() if r["split"] != "train"
    }

    train_fams: Set[str] = set()
    val_fams: Set[str] = set()
    train_docs: Set[str] = set()
    val_docs: Set[str] = set()
    train_qids: Set[str] = set()
    val_qids: Set[str] = set()
    violations: List[Dict[str, Any]] = []

    for row in pairs:
        did = row["document_id"]
        fam = row["case_family_id"]
        qid = row["question_id"]
        split = row["dataset_split"]

        if did.startswith("matter-"):
            violations.append({"type": "private_client_doc_leak", "row_id": row["row_id"], "document_id": did})
        sp_entry = splits_map.get(did)
        if sp_entry is None or sp_entry["split"] != "train":
            violations.append(
                {
                    "type": "non_train_corpus_doc",
                    "row_id": row["row_id"],
                    "document_id": did,
                    "corpus_split": sp_entry["split"] if sp_entry else "missing",
                }
            )
        if did in ref_docs:
            violations.append({"type": "public_ref_doc_id_leak", "row_id": row["row_id"], "document_id": did})
        if fam in non_train_fams:
            violations.append({"type": "non_train_case_family_leak", "row_id": row["row_id"], "case_family_id": fam})

        # Substring/shingle check against Q01-Q10 reference passages (detects quoted text!)
        p_norm = re.sub(r"\s+", " ", row["exact_passage"].lower()).strip()
        for sh in ref_shingles:
            if sh in p_norm:
                violations.append(
                    {
                        "type": "quoted_public_reference_text_leak",
                        "row_id": row["row_id"],
                        "document_id": did,
                        "matched_shingle": sh,
                    }
                )
                break

        if split == "train":
            train_fams.add(fam)
            train_docs.add(did)
            train_qids.add(qid)
        elif split == "val":
            val_fams.add(fam)
            val_docs.add(did)
            val_qids.add(qid)

    fam_overlap = sorted(train_fams & val_fams)
    doc_overlap = sorted(train_docs & val_docs)
    qid_overlap = sorted(train_qids & val_qids)
    if fam_overlap:
        violations.append({"type": "train_val_case_family_overlap", "families": fam_overlap})
    if doc_overlap:
        violations.append({"type": "train_val_document_overlap", "documents": doc_overlap})
    if qid_overlap:
        violations.append({"type": "train_val_question_overlap", "questions": qid_overlap})

    return {
        "passed": len(violations) == 0,
        "total_rows": len(pairs),
        "distinct_questions": len(train_qids | val_qids),
        "train_questions": len(train_qids),
        "val_questions": len(val_qids),
        "train_case_families": sorted(train_fams),
        "val_case_families": sorted(val_fams),
        "train_val_family_overlap": fam_overlap,
        "train_val_document_overlap": doc_overlap,
        "public_reference_docs_excluded": sorted(ref_docs),
        "reference_shingles_checked": len(ref_shingles),
        "violation_count": len(violations),
        "violations": violations,
    }
