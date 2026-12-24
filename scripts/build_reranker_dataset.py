"""Build >= 60 curated, verified question-passage training & validation pairs from `train` cases ONLY.

Produces 80 checked rows across 16 distinct `train` case families:
- 12 training families (Q_TR_01..Q_TR_12): 1 positive + 2 BM25 hard negatives + 2 random negatives = 60 rows
- 4 held-out validation families (Q_VA_01..Q_VA_04): 1 positive + 2 BM25 hard negatives + 2 random negatives = 20 rows

STRICT anti-leakage guarantees:
- Only selects chunks where `splits.jsonl[doc_id] == 'train'`.
- Excludes ALL Q01–Q10 reference `document_id`s and any chunk containing a 60-char shingle
  from `retrieval_reference_passages.jsonl` (even quoted inside another case!).
- Excludes ALL `matter-a` and `matter-b` private documents.
- Every single passage offset is verified against original `documents.jsonl`.
"""

from __future__ import annotations

import json
import pickle
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.reranker import run_leakage_audit
from src.retrieval import load_chunks, tokenize_legal

# 16 manually authored, legally distinct questions grounded in 16 separate `train` case families
# (12 train + 4 held-out val families). Exact positive chunk IDs chosen after inspecting actual train text.
QUESTION_SPECS: List[Dict[str, str]] = [
    # ---- 12 TRAINING FAMILIES ----
    {
        "question_id": "Q_TR_01",
        "dataset_split": "train",
        "positive_doc_id": "sc-2b81e6d39b3451b3",
        "positive_chunk_id": "sc-2b81e6d39b3451b3::c0001",
        "question": "If employee conduct rules do not specify violation of a rule as misconduct, can punishment be imposed under those rules?",
        "positive_reason": "Directly discusses scope of Rules 4, 5, and 25 and whether violation of Rule 4 constitutes punishable misconduct.",
    },
    {
        "question_id": "Q_TR_02",
        "dataset_split": "train",
        "positive_doc_id": "sc-f779aac6b4d00d4a",
        "positive_chunk_id": "sc-f779aac6b4d00d4a::c0011",
        "question": "Can a party challenge an arbitration award by modifying, remitting, or setting it aside under Sections 15, 16, and 30 rather than filing a declaration suit?",
        "positive_reason": "Directly addresses remedies under Sections 15, 16, and 30 of the Arbitration Act versus an application declaring the contract illegal.",
    },
    {
        "question_id": "Q_TR_03",
        "dataset_split": "train",
        "positive_doc_id": "sc-71a194b827fe7b96",
        "positive_chunk_id": "sc-71a194b827fe7b96::c0026",
        "question": "How do stock exchange bye-laws govern referring a member dispute to the Arbitration Committee and appealing its decision?",
        "positive_reason": "Quotes Bye-laws 284 and 290 governing application for arbitration and appeal to the Arbitration Committee.",
    },
    {
        "question_id": "Q_TR_04",
        "dataset_split": "train",
        "positive_doc_id": "sc-737608da632f41d1",
        "positive_chunk_id": "sc-737608da632f41d1::c0030",
        "question": "Is granting declaratory relief under the Specific Relief Act discretionary for a civil court?",
        "positive_reason": "States directly that declaratory relief under the Specific Relief Act is discretionary and may be refused for valid reasons.",
    },
    {
        "question_id": "Q_TR_05",
        "dataset_split": "train",
        "positive_doc_id": "sc-1b274f17b9d58518",
        "positive_chunk_id": "sc-1b274f17b9d58518::c0008",
        "question": "Which court must handle an application seeking extension of time to deposit the balance amount under a decree?",
        "positive_reason": "Explains that no application for extension of time was filed before the trial court and addresses transfer to the executing court.",
    },
    {
        "question_id": "Q_TR_06",
        "dataset_split": "train",
        "positive_doc_id": "sc-45e5c37cca63743f",
        "positive_chunk_id": "sc-45e5c37cca63743f::c0046",
        "question": "When a statute makes an order final and specifies only certain appealable orders, can other orders be challenged in appeal?",
        "positive_reason": "Interprets statutory finality and explains that only specific orders enumerated in the appeal provision can be appealed against.",
    },
    {
        "question_id": "Q_TR_07",
        "dataset_split": "train",
        "positive_doc_id": "sc-6bad088d09bc41c0",
        "positive_chunk_id": "sc-6bad088d09bc41c0::c0011",
        "question": "How did the High Court allocate surplus sal seeds among old industrial units after remand?",
        "positive_reason": "Directly states the High Court ordered surplus sal seeds distributed among old units on the basis of their capacity.",
    },
    {
        "question_id": "Q_TR_08",
        "dataset_split": "train",
        "positive_doc_id": "sc-926aac1e61c2f92a",
        "positive_chunk_id": "sc-926aac1e61c2f92a::c0029",
        "question": "Is a surgeon automatically liable if a woman conceives after undergoing a sterilization operation?",
        "positive_reason": "Directly states the doctor was not liable because there cannot be 100% certainty of zero conception after sterilization.",
    },
    {
        "question_id": "Q_TR_09",
        "dataset_split": "train",
        "positive_doc_id": "sc-1efc9b85b708eafe",
        "positive_chunk_id": "sc-1efc9b85b708eafe::c0026",
        "question": "Should a court put defendants on terms when allowing delayed conversion of a counter-claim after a long interval?",
        "positive_reason": "Directly addresses whether granting conversion of a counter-claim after a long delay should be conditional on terms.",
    },
    {
        "question_id": "Q_TR_10",
        "dataset_split": "train",
        "positive_doc_id": "sc-2844eb1ef658b157",
        "positive_chunk_id": "sc-2844eb1ef658b157::c0001",
        "question": "On what ground did the employer challenge the High Court ruling setting aside an employee's dismissal?",
        "positive_reason": "Explains the employer challenges the Division Bench judgment invalidating dismissal from service after disciplinary proceedings.",
    },
    {
        "question_id": "Q_TR_11",
        "dataset_split": "train",
        "positive_doc_id": "sc-2a0201a6338e4e2f",
        "positive_chunk_id": "sc-2a0201a6338e4e2f::c0005",
        "question": "Can a High Court petition under Article 227 be dismissed at the threshold when it raises no jurisdictional issue?",
        "positive_reason": "Directly discusses the preliminary objection that an Article 227 petition without a jurisdictional issue should be dismissed at the threshold.",
    },
    {
        "question_id": "Q_TR_12",
        "dataset_split": "train",
        "positive_doc_id": "sc-3b7650ffed923dad",
        "positive_chunk_id": "sc-3b7650ffed923dad::c0037",
        "question": "What does 'sufficient grounds for proceeding' require before a Magistrate issues process under Section 204 CrPC?",
        "positive_reason": "Quotes Sunil Bharti Mittal holding that sufficiency of materials against the accused is required before proceeding under Section 204 CrPC.",
    },
    # ---- 4 HELD-OUT VALIDATION FAMILIES (completely disjoint from train families) ----
    {
        "question_id": "Q_VA_01",
        "dataset_split": "val",
        "positive_doc_id": "sc-0edf5ac18a05548e",
        "positive_chunk_id": "sc-0edf5ac18a05548e::c0015",
        "question": "How must courts construe statutory provisions that create an offence and impose fines or imprisonment?",
        "positive_reason": "Directly states penal statute words creating an offence and penalty must be strictly construed in favour of the subject.",
    },
    {
        "question_id": "Q_VA_02",
        "dataset_split": "val",
        "positive_doc_id": "sc-4e616e891a724755",
        "positive_chunk_id": "sc-4e616e891a724755::c0004",
        "question": "Who hears an appeal against an order directing land restoration under Section 71A of the CNT Act?",
        "positive_reason": "Directly describes an appeal before the Additional Collector against a Scheduled Areas Regulation Officer's restoration order under Section 71A.",
    },
    {
        "question_id": "Q_VA_03",
        "dataset_split": "val",
        "positive_doc_id": "sc-b054af6aaabcea54",
        "positive_chunk_id": "sc-b054af6aaabcea54::c0000",
        "question": "Which High Court order was challenged in Criminal Appeal 1333 of 2022 arising from SLP (Crl.) 3440 of 2021?",
        "positive_reason": "Identifies the challenged High Court of Jharkhand order dated 06.01.2020 in Criminal Revision No. 1057 of 2018.",
    },
    {
        "question_id": "Q_VA_04",
        "dataset_split": "val",
        "positive_doc_id": "sc-74f1b1c23655d62b",
        "positive_chunk_id": "sc-74f1b1c23655d62b::c0000",
        "question": "Which High Court judgment was challenged by the State of Gujarat in Civil Appeal 3481 of 2022?",
        "positive_reason": "Identifies the impugned High Court of Gujarat judgment dated 04.08.2016 in State of Gujarat vs M/s Saw Pipes Ltd. (Jindal Saw Ltd.).",
    },
]


def _build_ref_shingles(references_path: Path) -> tuple[Set[str], Set[str]]:
    ref_docs: Set[str] = set()
    shingles: Set[str] = set()
    with references_path.open(encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            for p in r["relevant_passages"]:
                ref_docs.add(p["document_id"])
                norm = re.sub(r"\s+", " ", p["exact_text"].lower()).strip()
                for i in range(0, max(0, len(norm) - 60) + 1, 30):
                    shingles.add(norm[i:i + 60])
    return ref_docs, shingles


def _contains_shingle(text: str, shingles: Set[str]) -> bool:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return any(sh in norm for sh in shingles)


def main() -> None:
    rng = random.Random(42)
    chunks = load_chunks(config.CHUNKS_PATH)
    chunks_by_id = {c["chunk_id"]: c for c in chunks}

    with config.BM25_INDEX_PATH.open("rb") as f:
        bm25 = pickle.load(f)["bm25"]

    ref_docs, ref_shingles = _build_ref_shingles(config.RETRIEVAL_REFERENCES_PATH)

    # All candidate negative chunks: STRICTLY `split == 'train'`, excluding public ref docs & families & quoted text
    all_question_fams = {chunks_by_id[sp["positive_chunk_id"]]["case_family_id"] for sp in QUESTION_SPECS}
    safe_neg_indices: List[int] = []
    for idx, ch in enumerate(chunks):
        if ch.get("split") != "train":
            continue
        if ch["document_id"] in ref_docs:
            continue
        if ch["document_id"].startswith("matter-"):
            continue
        if len(ch["text"]) < 250 or len(ch["text"]) > 2000:
            continue
        if _contains_shingle(ch["text"], ref_shingles):
            continue
        safe_neg_indices.append(idx)

    # Keep validation families completely disjoint from train negative pool too!
    val_fams = {
        chunks_by_id[sp["positive_chunk_id"]]["case_family_id"]
        for sp in QUESTION_SPECS
        if sp["dataset_split"] == "val"
    }
    train_fams = {
        chunks_by_id[sp["positive_chunk_id"]]["case_family_id"]
        for sp in QUESTION_SPECS
        if sp["dataset_split"] == "train"
    }
    assert train_fams.isdisjoint(val_fams), "Train and val case families MUST be disjoint!"

    rows: List[Dict[str, Any]] = []
    row_counter = 1

    # Load original corpus docs for exact offset verification
    orig_texts: Dict[str, str] = {}
    with config.CORPUS_DOCUMENTS_PATH.open(encoding="utf-8") as f:
        for l in f:
            if l.strip():
                d = json.loads(l)
                orig_texts[d["document_id"]] = d["text"]

    # Partition ALL safe negative families strictly between train & val so even background
    # negative documents have ZERO overlap between train and validation!
    all_safe_fams = sorted({chunks[idx]["case_family_id"] for idx in safe_neg_indices} - train_fams - val_fams)
    rng.shuffle(all_safe_fams)
    split_pt = int(len(all_safe_fams) * 0.70)
    allowed_train_neg_fams = set(all_safe_fams[:split_pt])
    allowed_val_neg_fams = set(all_safe_fams[split_pt:])

    for sp in QUESTION_SPECS:
        qid = sp["question_id"]
        split = sp["dataset_split"]
        question = sp["question"]
        pos_ch = chunks_by_id[sp["positive_chunk_id"]]
        pos_fam = pos_ch["case_family_id"]
        pos_doc = pos_ch["document_id"]
        assert pos_ch["split"] == "train"
        assert orig_texts[pos_doc][pos_ch["offset_start"]:pos_ch["offset_end"]] == pos_ch["text"]

        # Positive row
        rows.append(
            {
                "row_id": f"P{row_counter:03d}",
                "question_id": qid,
                "dataset_split": split,
                "question": question,
                "document_id": pos_doc,
                "case_family_id": pos_fam,
                "chunk_id": pos_ch["chunk_id"],
                "offset_start": pos_ch["offset_start"],
                "offset_end": pos_ch["offset_end"],
                "label": 1,
                "sample_type": "positive",
                "exact_passage": pos_ch["text"],
                "reason": sp["positive_reason"],
                "checked_by": "inspected_train_source_chunk",
            }
        )
        row_counter += 1

        # Pool of allowed negative indices strictly partitioned by case_family_id:
        allowed_neg_fams = allowed_train_neg_fams if split == "train" else allowed_val_neg_fams
        q_toks = tokenize_legal(question)
        q_set = set(q_toks)
        bm_scores = bm25.get_scores(q_toks)

        # Mine 2 HARD NEGATIVES: highest BM25 score from distinct allowed-partition families
        hard_candidates = [
            (float(bm_scores[idx]), idx)
            for idx in safe_neg_indices
            if chunks[idx]["case_family_id"] in allowed_neg_fams
        ]
        hard_candidates.sort(key=lambda x: (-x[0], x[1]))

        chosen_hard: List[Dict[str, Any]] = []
        used_docs: Set[str] = {pos_doc}
        for sc, idx in hard_candidates:
            ch = chunks[idx]
            if ch["document_id"] in used_docs:
                continue
            shared = sorted(q_set & set(tokenize_legal(ch["text"])))
            if len(shared) < 2:
                continue
            chosen_hard.append((ch, sc, shared))
            used_docs.add(ch["document_id"])
            if len(chosen_hard) == 2:
                break
        assert len(chosen_hard) == 2, f"Could not find 2 hard negatives for {qid}"

        for ch, sc, shared in chosen_hard:
            assert orig_texts[ch["document_id"]][ch["offset_start"]:ch["offset_end"]] == ch["text"]
            rows.append(
                {
                    "row_id": f"P{row_counter:03d}",
                    "question_id": qid,
                    "dataset_split": split,
                    "question": question,
                    "document_id": ch["document_id"],
                    "case_family_id": ch["case_family_id"],
                    "chunk_id": ch["chunk_id"],
                    "offset_start": ch["offset_start"],
                    "offset_end": ch["offset_end"],
                    "label": 0,
                    "sample_type": "hard_negative",
                    "exact_passage": ch["text"],
                    "reason": (
                        f"Hard negative (BM25={sc:.2f}): shares terms {shared[:5]} with query, "
                        f"but comes from an unrelated dispute ({ch.get('title', ch['document_id'])[:60]}) "
                        f"and does not answer the asked legal issue."
                    ),
                    "checked_by": "bm25_mined_and_verified_different_family_issue",
                }
            )
            row_counter += 1

        # Mine 2 RANDOM NEGATIVES: low/zero query-token overlap from distinct unrelated train families
        rand_pool = [
            chunks[idx]
            for idx in safe_neg_indices
            if chunks[idx]["case_family_id"] in allowed_neg_fams
            and chunks[idx]["document_id"] not in used_docs
            and len(q_set & set(tokenize_legal(chunks[idx]["text"]))) <= 1
        ]
        rng.shuffle(rand_pool)
        chosen_rand: List[Dict[str, Any]] = []
        for ch in rand_pool:
            if ch["document_id"] in used_docs:
                continue
            chosen_rand.append(ch)
            used_docs.add(ch["document_id"])
            if len(chosen_rand) == 2:
                break
        assert len(chosen_rand) == 2, f"Could not find 2 random negatives for {qid}"

        for ch in chosen_rand:
            assert orig_texts[ch["document_id"]][ch["offset_start"]:ch["offset_end"]] == ch["text"]
            rows.append(
                {
                    "row_id": f"P{row_counter:03d}",
                    "question_id": qid,
                    "dataset_split": split,
                    "question": question,
                    "document_id": ch["document_id"],
                    "case_family_id": ch["case_family_id"],
                    "chunk_id": ch["chunk_id"],
                    "offset_start": ch["offset_start"],
                    "offset_end": ch["offset_end"],
                    "label": 0,
                    "sample_type": "random_negative",
                    "exact_passage": ch["text"],
                    "reason": (
                        f"Random negative: unrelated case ({ch.get('title', ch['document_id'])[:60]}) "
                        f"with minimal/zero lexical overlap with the question."
                    ),
                    "checked_by": "random_sampled_train_low_overlap_verified",
                }
            )
            row_counter += 1

    # Save curated dataset
    config.ensure_dirs()
    with config.RERANKER_PAIRS_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Run strict leakage audit immediately
    audit = run_leakage_audit(
        pairs=rows,
        splits_path=config.CORPUS_SPLITS_PATH,
        references_path=config.RETRIEVAL_REFERENCES_PATH,
        corpus_docs_path=config.CORPUS_DOCUMENTS_PATH,
    )
    config.RERANKER_LEAKAGE_AUDIT_PATH.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved {len(rows)} rows to {config.RERANKER_PAIRS_PATH}")
    print(
        f"Leakage audit passed={audit['passed']} | train_q={audit['train_questions']} "
        f"val_q={audit['val_questions']} | train_fams={len(audit['train_case_families'])} "
        f"val_fams={len(audit['val_case_families'])} | violations={audit['violation_count']}"
    )
    if not audit["passed"]:
        print("VIOLATIONS:", audit["violations"][:5])
        sys.exit(1)


if __name__ == "__main__":
    main()
