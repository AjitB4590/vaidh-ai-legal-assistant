"""Full-corpus legal search: BM25 (Sparse), FAISS+BGE (Dense), and RRF (Hybrid).

Key guarantees:
- Indexes ALL 5,845 chunks covering 244 records / 1,000,000 source words.
- Enforces metadata filters (`court`, `decision_date_to`, `document_type`; null = no filter)
  without dropping missing-metadata statutes when filters are null.
- Enforces strict client/public isolation: public-corpus search never returns private client docs,
  and private document lookup rejects cross-matter requests.
- Never uses evaluation reference passages to build or tune indexes.
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Standard legal/English stopwords kept compact so negation ("not", "no") and numbers stay intact!
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "for", "on", "at", "by", "with", "from", "as",
    "is", "was", "are", "were", "be", "been", "being", "that", "this", "these", "those",
    "it", "its", "or", "and", "if", "then", "so", "than", "such", "there", "their", "they",
    "he", "she", "his", "her", "which", "who", "whom", "what", "when", "where", "how",
    "does", "do", "did", "can", "could", "would", "should", "may", "might", "shall", "will",
    "has", "have", "had",
}


def tokenize_legal(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer preserving numbers ('74', '56', '2005') and negations."""
    raw = _TOKEN_RE.findall(text.lower())
    return [tok for tok in raw if tok not in _STOPWORDS and (len(tok) > 1 or tok.isdigit())]


def load_chunks(chunks_path: Path) -> List[Dict[str, Any]]:
    """Load all chunks produced by Phase 1 from chunks.jsonl."""
    chunks: List[Dict[str, Any]] = []
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def _chunk_index_text(chunk: Dict[str, Any]) -> str:
    """Text representation used for indexing: original chunk text (+ title for context recall)."""
    title = (chunk.get("title") or "").strip()
    body = chunk["text"]
    if title:
        return f"{title}\n{body}"
    return body


def build_bm25_index(chunks: List[Dict[str, Any]], output_path: Path) -> Dict[str, Any]:
    """Build and pickle a BM25Okapi sparse index over all chunks."""
    tokenized = [tokenize_legal(_chunk_index_text(ch)) for ch in chunks]
    bm25 = BM25Okapi(tokenized)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(
            {"bm25": bm25, "num_chunks": len(chunks), "tokenizer": "alnum_lower_keep_neg_nums"},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    avg_len = float(np.mean([len(t) for t in tokenized])) if tokenized else 0.0
    return {
        "num_chunks": len(chunks),
        "unique_document_ids": len({ch["document_id"] for ch in chunks}),
        "avg_tokens_per_chunk": round(avg_len, 2),
        "index_path": str(output_path.name),
    }


def build_dense_index(
    chunks: List[Dict[str, Any]],
    model_name: str,
    faiss_output_path: Path,
    embeddings_output_path: Path,
    batch_size: int = 64,
    max_seq_length: int = 512,
) -> Dict[str, Any]:
    """Encode all chunks with a lightweight CPU sentence-transformer and save FAISS IndexFlatIP."""
    from sentence_transformers import SentenceTransformer

    texts = [_chunk_index_text(ch) for ch in chunks]
    logger.info("Loading dense embedding model on CPU: %s", model_name)
    try:
        model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except OSError:
        model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = max_seq_length

    logger.info("Encoding %d chunks (batch_size=%d)...", len(texts), batch_size)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss_output_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(faiss_output_path))
    np.save(str(embeddings_output_path), embeddings)

    return {
        "model_name": model_name,
        "embedding_dim": dim,
        "num_chunks": int(embeddings.shape[0]),
        "unique_document_ids": len({ch["document_id"] for ch in chunks}),
        "dtype": "float32",
        "matrix_size_mib": round(embeddings.nbytes / (1024 * 1024), 2),
        "normalized": True,
        "metric": "inner_product_cosine",
        "faiss_index_file": str(faiss_output_path.name),
        "embeddings_file": str(embeddings_output_path.name),
    }


def filter_chunks_with_stats(
    chunks: List[Dict[str, Any]],
    court: Optional[str] = None,
    decision_date_to: Optional[str] = None,
    document_type: Optional[str] = None,
) -> Tuple[List[int], Dict[str, int]]:
    """Apply strict metadata filters; null means no filter.

    Tracks transparent exclusion counts (including missing court/date metadata)
    so missing metadata never silently drops records.
    """
    allowed: List[int] = []
    stats = {
        "total_chunks": len(chunks),
        "passed": 0,
        "excluded_court_mismatch": 0,
        "excluded_missing_court": 0,
        "excluded_after_date": 0,
        "excluded_missing_date": 0,
        "excluded_document_type": 0,
        "missing_court_kept": 0,
        "missing_date_kept": 0,
    }
    target_court = court.strip().lower() if court else None
    target_type = document_type.strip().lower() if document_type else None
    target_date_to = decision_date_to.strip() if decision_date_to else None

    for idx, ch in enumerate(chunks):
        c_court = ch.get("court")
        c_date = ch.get("decision_date")
        c_type = (ch.get("document_type") or "").strip().lower()

        if target_type is not None and c_type != target_type:
            stats["excluded_document_type"] += 1
            continue

        if target_court is not None:
            if not c_court:
                stats["excluded_missing_court"] += 1
                continue
            if c_court.strip().lower() != target_court:
                stats["excluded_court_mismatch"] += 1
                continue
        elif not c_court:
            stats["missing_court_kept"] += 1

        if target_date_to is not None:
            if not c_date:
                stats["excluded_missing_date"] += 1
                continue
            if c_date.strip() > target_date_to:
                stats["excluded_after_date"] += 1
                continue
        elif not c_date:
            stats["missing_date_kept"] += 1

        allowed.append(idx)

    stats["passed"] = len(allowed)
    return allowed, stats


def validate_scope_access(
    corpus_scope: str,
    requesting_matter_id: Optional[str] = None,
    target_matter_id: Optional[str] = None,
) -> None:
    """Enforce strict public / Client A / Client B isolation boundaries."""
    if corpus_scope == "public_corpus":
        # Shared public legal library is accessible to any client or unauthenticated public query
        return
    if corpus_scope == "private_matter":
        if not requesting_matter_id or requesting_matter_id != target_matter_id:
            raise PermissionError(
                f"Client isolation violation: matter '{requesting_matter_id}' cannot access "
                f"private evidence for matter '{target_matter_id}'."
            )
        return
    raise ValueError(f"Unsupported corpus_scope: {corpus_scope}")


def rrf_fuse(
    sparse_results: List[Tuple[int, float]],
    dense_results: List[Tuple[int, float]],
    k: int = 60,
    top_n: int = 20,
) -> List[Tuple[int, float, Dict[str, Any]]]:
    """Combine Sparse and Dense ranked lists using standard Reciprocal Rank Fusion (RRF).

    Formula: score(d) = sum_{list} 1 / (k + rank_1based)
    """
    fused_scores: Dict[int, float] = {}
    sparse_ranks: Dict[int, Tuple[int, float]] = {}
    dense_ranks: Dict[int, Tuple[int, float]] = {}

    for rank, (idx, score) in enumerate(sparse_results, start=1):
        fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (k + rank)
        sparse_ranks[idx] = (rank, float(score))

    for rank, (idx, score) in enumerate(dense_results, start=1):
        fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (k + rank)
        dense_ranks[idx] = (rank, float(score))

    ordered = sorted(fused_scores.items(), key=lambda x: (-x[1], x[0]))[:top_n]
    out: List[Tuple[int, float, Dict[str, Any]]] = []
    for idx, rrf_score in ordered:
        sr = sparse_ranks.get(idx)
        dr = dense_ranks.get(idx)
        details = {
            "sparse_rank": sr[0] if sr else None,
            "sparse_score": round(sr[1], 6) if sr else None,
            "dense_rank": dr[0] if dr else None,
            "dense_score": round(dr[1], 6) if dr else None,
        }
        out.append((idx, float(rrf_score), details))
    return out


class LegalSearchEngine:
    """Unified CPU search engine wrapping BM25, FAISS Dense, and RRF Hybrid over the full corpus."""

    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        bm25: BM25Okapi,
        dense_index: faiss.Index,
        dense_model_name: str,
        dense_embeddings: Optional[np.ndarray] = None,
        coverage_summary: Optional[Dict[str, Any]] = None,
        lazy_encoder: Any = None,
    ) -> None:
        self.chunks = chunks
        self.bm25 = bm25
        self.dense_index = dense_index
        self.dense_model_name = dense_model_name
        self.dense_embeddings = dense_embeddings
        self._encoder = lazy_encoder
        self.coverage_summary = coverage_summary or {
            "corpus_records": len({ch["document_id"] for ch in chunks}),
            "total_chunks": len(chunks),
        }

    @classmethod
    def load(
        cls,
        chunks_path: Path,
        bm25_path: Path,
        faiss_path: Path,
        index_meta_path: Path,
        embeddings_path: Optional[Path] = None,
        preload_encoder: bool = False,
    ) -> "LegalSearchEngine":
        chunks = load_chunks(chunks_path)
        with bm25_path.open("rb") as f:
            bm25_blob = pickle.load(f)
        dense_index = faiss.read_index(str(faiss_path))
        meta = json.loads(index_meta_path.read_text(encoding="utf-8"))
        embs = np.load(str(embeddings_path)) if (embeddings_path and embeddings_path.exists()) else None

        engine = cls(
            chunks=chunks,
            bm25=bm25_blob["bm25"],
            dense_index=dense_index,
            dense_model_name=meta["dense"]["model_name"],
            dense_embeddings=embs,
            coverage_summary=meta.get("coverage"),
        )
        if preload_encoder:
            _ = engine._get_encoder()
        return engine

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._encoder = SentenceTransformer(
                    self.dense_model_name, device="cpu", local_files_only=True
                )
            except OSError:
                self._encoder = SentenceTransformer(self.dense_model_name, device="cpu")
        return self._encoder

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a normalized float32 vector."""
        encoder = self._get_encoder()
        text = query
        if "bge-" in self.dense_model_name.lower():
            text = _BGE_QUERY_PREFIX + query
        vec = encoder.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        return vec

    def _format_hit(
        self,
        chunk_idx: int,
        score: float,
        rank: int,
        method: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ch = self.chunks[chunk_idx]
        hit: Dict[str, Any] = {
            "rank": rank,
            "method": method,
            "score": round(float(score), 6),
            "chunk_id": ch["chunk_id"],
            "document_id": ch["document_id"],
            "case_family_id": ch.get("case_family_id"),
            "split": ch.get("split"),
            "document_type": ch.get("document_type"),
            "title": ch.get("title"),
            "court": ch.get("court"),
            "decision_date": ch.get("decision_date"),
            "language": ch.get("language", "en"),
            "text_sha256": ch.get("text_sha256"),
            "offset_start": ch["offset_start"],
            "offset_end": ch["offset_end"],
            "original_page_map_available": ch.get("original_page_map_available", False),
            "original_pdf": ch.get("original_pdf"),
            "pdf_pages": ch.get("pdf_pages", []),
            "text": ch["text"],
            "corpus_scope": "public_corpus",
        }
        if extra:
            hit["fusion_details"] = extra
        return hit

    def search_sparse(
        self,
        query: str,
        top_k: int = 20,
        allowed_indices: Optional[List[int]] = None,
    ) -> List[Tuple[int, float]]:
        tokens = tokenize_legal(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        indices = allowed_indices if allowed_indices is not None else list(range(len(self.chunks)))
        scored = [(idx, float(scores[idx])) for idx in indices]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]

    def search_dense(
        self,
        query_vec: np.ndarray,
        top_k: int = 20,
        allowed_indices: Optional[List[int]] = None,
    ) -> List[Tuple[int, float]]:
        if allowed_indices is not None:
            if not allowed_indices:
                return []
            if self.dense_embeddings is not None:
                arr = self.dense_embeddings[allowed_indices]
                sims = arr @ query_vec[0]
                order = np.argsort(-sims)[:top_k]
                return [(allowed_indices[int(i)], float(sims[int(i)])) for i in order]
            # Fallback if embeddings matrix not loaded: query full FAISS index and filter
            k_fetch = min(len(self.chunks), max(top_k * 10, 500))
            sims, idxs = self.dense_index.search(query_vec, k_fetch)
            allowed_set = set(allowed_indices)
            out: List[Tuple[int, float]] = []
            for idx, sim in zip(idxs[0], sims[0]):
                if idx >= 0 and int(idx) in allowed_set:
                    out.append((int(idx), float(sim)))
                    if len(out) >= top_k:
                        break
            return out

        sims, idxs = self.dense_index.search(query_vec, min(top_k, len(self.chunks)))
        return [(int(idx), float(sim)) for idx, sim in zip(idxs[0], sims[0]) if idx >= 0]

    def search(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 20,
        court: Optional[str] = None,
        decision_date_to: Optional[str] = None,
        document_type: Optional[str] = None,
        corpus_scope: str = "public_corpus",
        requesting_matter_id: Optional[str] = None,
        rrf_k: int = 60,
        candidate_depth: int = 100,
        query_vec: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Run sparse, dense, or hybrid search with strict metadata filters & scope guard."""
        validate_scope_access(corpus_scope=corpus_scope, requesting_matter_id=requesting_matter_id)

        allowed_indices, filter_stats = filter_chunks_with_stats(
            self.chunks,
            court=court,
            decision_date_to=decision_date_to,
            document_type=document_type,
        )
        method_low = method.strip().lower()
        hits: List[Dict[str, Any]] = []

        if not allowed_indices:
            return {
                "query": query,
                "method": method_low,
                "corpus_scope": corpus_scope,
                "filters": {
                    "court": court,
                    "decision_date_to": decision_date_to,
                    "document_type": document_type,
                },
                "filter_stats": filter_stats,
                "coverage": self.coverage_summary,
                "results": [],
            }

        if method_low == "sparse":
            raw = self.search_sparse(query, top_k=top_k, allowed_indices=allowed_indices)
            hits = [self._format_hit(idx, sc, rank, "sparse") for rank, (idx, sc) in enumerate(raw, start=1)]
        elif method_low == "dense":
            qv = query_vec if query_vec is not None else self.encode_query(query)
            raw = self.search_dense(qv, top_k=top_k, allowed_indices=allowed_indices)
            hits = [self._format_hit(idx, sc, rank, "dense") for rank, (idx, sc) in enumerate(raw, start=1)]
        elif method_low == "hybrid":
            qv = query_vec if query_vec is not None else self.encode_query(query)
            depth = min(len(allowed_indices), max(top_k, candidate_depth))
            sp = self.search_sparse(query, top_k=depth, allowed_indices=allowed_indices)
            dn = self.search_dense(qv, top_k=depth, allowed_indices=allowed_indices)
            fused = rrf_fuse(sp, dn, k=rrf_k, top_n=top_k)
            hits = [
                self._format_hit(idx, sc, rank, "hybrid", extra=details)
                for rank, (idx, sc, details) in enumerate(fused, start=1)
            ]
        else:
            raise ValueError(f"Unknown search method: {method}. Expected 'sparse', 'dense', or 'hybrid'.")

        return {
            "query": query,
            "method": method_low,
            "corpus_scope": corpus_scope,
            "filters": {
                "court": court,
                "decision_date_to": decision_date_to,
                "document_type": document_type,
            },
            "filter_stats": filter_stats,
            "coverage": self.coverage_summary,
            "results": hits,
        }
