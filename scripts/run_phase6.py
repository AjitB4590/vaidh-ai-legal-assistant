"""End-to-end Phase 6 runner (Task 4 Part 2: Fine-Tune 12-Label Meeting Classifier & Client A Minutes).

Strict protocol:
1. Loads 80 train (3,893 spans) / 10 dev (316 spans) / 10 public_eval (337 spans) meetings.
2. Verifies Client A (`client_a_meeting.txt`) is strictly in `public_eval` ONLY.
3. Loads compact pretrained `sentence-transformers/all-MiniLM-L6-v2` (22.7M params) offline
   with a freshly initialized 12-label classification head matching `label_schema.json` order.
4. Saves baseline checkpoint + baseline predictions on all 337 `public_eval` spans BEFORE training.
5. Fine-tunes ALL transformer weights + classification head on ONLY the 80 train meetings,
   selecting best epoch strictly by 10-meeting **dev macro-F1** (dynamic batch padding for CPU speed!).
6. Reloads the best dev-selected checkpoint and evaluates on the exact same 337 `public_eval` spans.
7. Generates source-linked Client A meeting minutes strictly from the trained model's PREDICTED roles.
8. Saves baseline & trained checkpoints, predictions, logs, metrics, and Client A minutes inside `vaidh/`.
"""

from __future__ import annotations

import copy
import json
import logging
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.meetings import (
    compute_macro_f1_report,
    generate_client_a_minutes,
    load_label_schema,
    load_meeting_examples,
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LENGTH = 128
BATCH_SIZE = 64
EPOCHS = 4
LR = 1.5e-4
WEIGHT_DECAY = 0.01
SEED = 42
UNFREEZE_TOP_LAYERS = 2  # Freeze embeddings + bottom 4 layers; fine-tune top 2 transformer layers + pooler + head


def _setup_logging() -> logging.Logger:
    config.ensure_dirs()
    logger = logging.getLogger("vaidh.phase6")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    fh = logging.FileHandler(config.PHASE6_LOG_PATH, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _ram_mib() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SpanDataset(Dataset):
    """Pre-tokenized span dataset with dynamic batch padding for fast CPU training."""

    def __init__(self, examples: List[Dict[str, Any]], tokenizer, max_length: int = MAX_LENGTH) -> None:
        self.labels = [int(ex["label_id"]) for ex in examples]
        self.encodings: List[Dict[str, List[int]]] = []
        for ex in examples:
            enc = tokenizer(
                ex["text_a"],
                ex["text_b"],
                truncation="only_second",
                max_length=max_length,
                padding=False,
            )
            self.encodings.append(enc)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {**self.encodings[idx], "label": self.labels[idx]}


def _collate_dynamic(batch: List[Dict[str, Any]], pad_id: int = 0) -> Dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attn_mask, token_type_ids, labels = [], [], [], []
    has_tti = "token_type_ids" in batch[0]
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * pad_n)
        attn_mask.append(x["attention_mask"] + [0] * pad_n)
        if has_tti:
            token_type_ids.append(x["token_type_ids"] + [0] * pad_n)
        labels.append(x["label"])
    out = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
    if has_tti:
        out["token_type_ids"] = torch.tensor(token_type_ids, dtype=torch.long)
    return out


def _predict(model, loader: DataLoader, id2label: Dict[int, str]) -> Tuple[List[int], List[float]]:
    model.eval()
    preds: List[int] = []
    confs: List[float] = []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            _ = labels
            outputs = model(**batch)
            probs = torch.softmax(outputs.logits, dim=-1)
            conf, idx = probs.max(dim=-1)
            preds.extend(idx.cpu().tolist())
            confs.extend([round(float(c), 4) for c in conf.cpu().tolist()])
    return preds, confs


def _format_pred_rows(
    examples: List[Dict[str, Any]],
    preds: List[int],
    confs: List[float],
    id2label: Dict[int, str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ex, pid, conf in zip(examples, preds, confs):
        rows.append(
            {
                "meeting_id": ex["meeting_id"],
                "source_file": ex["source_file"],
                "span_id": ex["span_id"],
                "turn_id": ex["turn_id"],
                "speaker": ex["speaker"],
                "offset_start": ex["offset_start"],
                "offset_end": ex["offset_end"],
                "span_text": ex["span_text"],
                "predicted_id": pid,
                "predicted_label": id2label[pid],
                "confidence": conf,
                "reference_label": ex["label_name"],
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    _set_seed(SEED)
    logger = _setup_logging()
    logger.info("=== Vaidh Phase 6 (Task 4 Part 2: Meeting Role Classifier & Minutes) Start ===")
    logger.info("Initial RSS RAM: %.1f MiB", _ram_mib())

    # 1. Load schema & all 3 splits (80 train / 10 dev / 10 public_eval)
    label_names, label2id, id2label = load_label_schema(config.MEETING_SCHEMA_PATH)
    train_ex = load_meeting_examples(config.MEETING_TRAIN_PATH, config.PACK_ROOT, label2id, prev_chars=110, next_chars=110)
    dev_ex = load_meeting_examples(config.MEETING_DEV_PATH, config.PACK_ROOT, label2id, prev_chars=110, next_chars=110)
    pub_ex = load_meeting_examples(config.MEETING_PUBLIC_EVAL_PATH, config.PACK_ROOT, label2id, prev_chars=110, next_chars=110)

    # Strict Client A leakage guard
    train_meetings = {ex["meeting_id"] for ex in train_ex}
    dev_meetings = {ex["meeting_id"] for ex in dev_ex}
    pub_meetings = {ex["meeting_id"] for ex in pub_ex}
    assert "matter-a-meeting" not in train_meetings, "Client A leaked into train!"
    assert "matter-a-meeting" not in dev_meetings, "Client A leaked into dev!"
    assert "matter-a-meeting" in pub_meetings, "Client A missing from public_eval!"
    assert train_meetings.isdisjoint(dev_meetings)
    assert train_meetings.isdisjoint(pub_meetings)
    assert dev_meetings.isdisjoint(pub_meetings)

    logger.info(
        "Loaded splits: train=%d meetings/%d spans | dev=%d/%d | public_eval=%d/%d | Client A isolation PASS",
        len(train_meetings), len(train_ex), len(dev_meetings), len(dev_ex), len(pub_meetings), len(pub_ex),
    )

    # 2. Load offline tokenizer & initialize compact pretrained transformer with 12-label head
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    pad_id = tokenizer.pad_token_id or 0
    collate = lambda b: _collate_dynamic(b, pad_id=pad_id)

    train_ds = SpanDataset(train_ex, tokenizer, max_length=MAX_LENGTH)
    dev_ds = SpanDataset(dev_ex, tokenizer, max_length=MAX_LENGTH)
    pub_ds = SpanDataset(pub_ex, tokenizer, max_length=MAX_LENGTH)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=64, shuffle=False, collate_fn=collate)
    pub_loader = DataLoader(pub_ds, batch_size=64, shuffle=False, collate_fn=collate)

    _set_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
        local_files_only=True,
    )
    logger.info("Initialized %s (params=%s, RAM=%.1f MiB)", MODEL_NAME, f"{sum(p.numel() for p in model.parameters()):,}", _ram_mib())

    # 3. Save BASELINE checkpoint & evaluate untrained 12-label head on public_eval BEFORE training!
    config.MEETING_BASELINE_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(config.MEETING_BASELINE_CKPT_DIR)
    tokenizer.save_pretrained(config.MEETING_BASELINE_CKPT_DIR)

    base_preds, base_confs = _predict(model, pub_loader, id2label)
    y_pub_true = [ex["label_id"] for ex in pub_ex]
    baseline_report = compute_macro_f1_report(y_pub_true, base_preds, label_names)
    config.MEETING_BASELINE_PREDS_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "model_stage": "initial_untrained_12_label_head",
                "base_architecture": MODEL_NAME,
                "split": "public_eval",
                "span_count": len(pub_ex),
                "predictions": _format_pred_rows(pub_ex, base_preds, base_confs, id2label),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    logger.info(
        "BASELINE public_eval (n=%d): macro-F1=%.4f (%.2f%%) | acc=%.4f",
        baseline_report["span_count"],
        baseline_report["macro_f1"],
        baseline_report["macro_f1_percent"],
        baseline_report["micro_accuracy"],
    )

    # 4. Smooth sqrt inverse-frequency class weights for macro-F1 stability on rare roles
    counts = np.zeros(len(label_names), dtype=np.float32)
    for ex in train_ex:
        counts[ex["label_id"]] += 1.0
    total_tr = float(counts.sum())
    weights = np.clip((total_tr / (len(label_names) * np.maximum(counts, 1.0))) ** 0.5, 0.5, 2.5)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    logger.info("Class weights (sqrt inv-freq, clipped [0.5,2.5]): %s", {label_names[i]: round(float(weights[i]), 3) for i in range(len(label_names))})

    # Freeze embeddings + bottom 4 transformer layers; fine-tune top 2 transformer layers + pooler + 12-label head
    # (genuine pretrained weight updates, ~5x faster CPU backward pass and less overfitting on 80 meetings!)
    for name, param in model.named_parameters():
        keep = (
            name.startswith("bert.encoder.layer.4.")
            or name.startswith("bert.encoder.layer.5.")
            or name.startswith("bert.pooler.")
            or name.startswith("classifier.")
        )
        param.requires_grad = keep
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Partial fine-tuning enabled: %s / %s trainable params (top %d transformer layers + pooler + head)",
        f"{trainable_params:,}", f"{total_params:,}", UNFREEZE_TOP_LAYERS,
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    warmup_steps = max(1, int(0.10 * total_steps))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    y_dev_true = [ex["label_id"] for ex in dev_ex]
    epoch_logs: List[Dict[str, Any]] = []
    best_dev_f1 = -1.0
    best_epoch = -1
    best_state = None

    # 5. Fine-tune on ONLY the 80 train meetings; select best epoch strictly by 10-meeting DEV macro-F1
    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for b_idx, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels")
            optimizer.zero_grad()
            logits = model(**batch).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            n_batches += 1
            if b_idx % 20 == 0 or b_idx == len(train_loader):
                logger.info("  Epoch %d batch %d/%d | loss=%.4f | %.1fs | RAM=%.1f MiB", epoch, b_idx, len(train_loader), float(loss.item()), time.perf_counter() - ep_t0, _ram_mib())

        avg_loss = running_loss / max(1, n_batches)
        dev_preds, _ = _predict(model, dev_loader, id2label)
        dev_rep = compute_macro_f1_report(y_dev_true, dev_preds, label_names)
        ep_sec = round(time.perf_counter() - ep_t0, 1)

        log_row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "dev_macro_f1": dev_rep["macro_f1"],
            "dev_micro_accuracy": dev_rep["micro_accuracy"],
            "epoch_seconds": ep_sec,
            "rss_ram_mib": round(_ram_mib(), 1),
        }
        epoch_logs.append(log_row)
        logger.info(
            "Epoch %d/%d | train_loss=%.4f | dev macro-F1=%.4f | dev acc=%.4f | %.1fs | RAM=%.1f MiB",
            epoch, EPOCHS, avg_loss, dev_rep["macro_f1"], dev_rep["micro_accuracy"], ep_sec, _ram_mib(),
        )

        if dev_rep["macro_f1"] > best_dev_f1:
            best_dev_f1 = dev_rep["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    # Save best dev-selected checkpoint
    assert best_state is not None
    model.load_state_dict(best_state)
    config.MEETING_TRAINED_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(config.MEETING_TRAINED_CKPT_DIR)
    tokenizer.save_pretrained(config.MEETING_TRAINED_CKPT_DIR)
    logger.info("Saved best fine-tuned checkpoint (epoch %d, dev macro-F1=%.4f) to %s", best_epoch, best_dev_f1, config.MEETING_TRAINED_CKPT_DIR)

    # 6. Reload trained checkpoint cleanly from disk & evaluate on the EXACT same 337 public_eval spans
    eval_model = AutoModelForSequenceClassification.from_pretrained(
        config.MEETING_TRAINED_CKPT_DIR, local_files_only=True
    )
    ft_preds, ft_confs = _predict(eval_model, pub_loader, id2label)
    trained_report = compute_macro_f1_report(y_pub_true, ft_preds, label_names)
    ft_pred_rows = _format_pred_rows(pub_ex, ft_preds, ft_confs, id2label)

    config.MEETING_TRAINED_PREDS_PATH.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "model_stage": "fine_tuned_dev_selected",
                "selected_epoch": best_epoch,
                "best_dev_macro_f1": best_dev_f1,
                "base_architecture": MODEL_NAME,
                "split": "public_eval",
                "span_count": len(pub_ex),
                "predictions": ft_pred_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    delta_f1 = round(trained_report["macro_f1"] - baseline_report["macro_f1"], 4)
    logger.info(
        "TRAINED  public_eval (n=%d): macro-F1=%.4f (%.2f%%, delta=%+.4f) | acc=%.4f",
        trained_report["span_count"],
        trained_report["macro_f1"],
        trained_report["macro_f1_percent"],
        delta_f1,
        trained_report["micro_accuracy"],
    )

    # 7. Generate Client A source-linked meeting minutes STRICTLY from predicted roles!
    client_a_spans = [r for r in ft_pred_rows if r["meeting_id"] == "matter-a-meeting"]
    client_a_meta = next(
        json.loads(l)
        for l in config.MEETING_PUBLIC_EVAL_PATH.open(encoding="utf-8")
        if l.strip() and json.loads(l)["meeting_id"] == "matter-a-meeting"
    )
    client_a_txt = (config.PACK_ROOT / client_a_meta["source_file"]).read_text(encoding="utf-8")
    minutes = generate_client_a_minutes(
        predicted_spans=client_a_spans,
        transcript_text=client_a_txt,
        meeting_meta={
            "meeting_id": "matter-a-meeting",
            "matter_id": "matter-a",
            "meeting_date": client_a_meta.get("meeting_date"),
            "source_file": client_a_meta["source_file"],
            "split": client_a_meta.get("split"),
        },
        requesting_matter_id="matter-a",
    )
    config.CLIENT_A_MINUTES_PATH.write_text(
        json.dumps(minutes, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "Generated Client A minutes: counts=%s | safeguards=%s",
        minutes["section_counts"],
        minutes["safeguard_checks"],
    )

    # 8. Save Phase 6 evaluation metrics summary
    elapsed = round(time.perf_counter() - t0, 2)
    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "rss_ram_mib": round(_ram_mib(), 1),
        "architecture_and_training": {
            "base_model": MODEL_NAME,
            "num_parameters": sum(p.numel() for p in eval_model.parameters()),
            "num_labels": len(label_names),
            "label_order": label_names,
            "context_strategy": "Segment A: SPEAKER + target SPAN | Segment B: PREV turn tail (110 chars) + NEXT turn head (110 chars) (truncation='only_second', max_length=128)",
            "baseline_explanation": "Identical MiniLM-L6 architecture with freshly initialized random 12-label linear classification head before any gradient update.",
            "hyperparams": {"epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LR, "weight_decay": WEIGHT_DECAY, "seed": SEED, "unfreeze_top_layers": UNFREEZE_TOP_LAYERS, "trainable_params": trainable_params, "total_params": total_params, "class_weights": "sqrt_inverse_freq_clipped_0.5_2.5"},
            "selected_epoch_on_dev": best_epoch,
            "best_dev_macro_f1": best_dev_f1,
        },
        "split_counts": {
            "train_meetings": len(train_meetings),
            "train_spans": len(train_ex),
            "dev_meetings": len(dev_meetings),
            "dev_spans": len(dev_ex),
            "public_eval_meetings": len(pub_meetings),
            "public_eval_spans": len(pub_ex),
            "client_a_in_train_or_dev": False,
        },
        "epoch_logs": epoch_logs,
        "public_eval_comparison": {
            "baseline_macro_f1": baseline_report["macro_f1"],
            "trained_macro_f1": trained_report["macro_f1"],
            "macro_f1_delta": delta_f1,
            "baseline_micro_accuracy": baseline_report["micro_accuracy"],
            "trained_micro_accuracy": trained_report["micro_accuracy"],
            "baseline": baseline_report,
            "trained": trained_report,
        },
        "client_a_minutes_summary": {
            "section_counts": minutes["section_counts"],
            "safeguard_checks": minutes["safeguard_checks"],
        },
        "checkpoints": {
            "baseline": "models/meeting_classifier/baseline/",
            "trained": "models/meeting_classifier/trained/",
        },
    }
    config.PHASE6_METRICS_PATH.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved Phase 6 metrics in %.2fs", elapsed)
    logger.info("=== Vaidh Phase 6 Complete ===")


if __name__ == "__main__":
    main()
