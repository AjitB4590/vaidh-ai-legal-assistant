"""Unified client isolation, scoped caching, and structured failure handling (Task 5).

Key guarantees:
1. Valid client matters are explicitly checked (`matter-a`, `matter-b`). Invalid IDs fail loudly.
2. Cache keys ALWAYS include `(matter_id, active_version_id, operation, payload_hash)` so
   switching Client A -> Client B or response v1 -> v2 can never return another client's or
   stale version's cached output.
3. Client A's `public_eval` meeting transcript, predicted roles, and generated minutes remain
   strictly private Client A evidence (`matter-b` receives `PermissionError`).
4. `safe_execute` catches operational failures (missing PDF, corrupted PDF, OCR failure,
   unavailable model, invalid client, permission denial) and returns predictable structured
   diagnostics without inventing answers or leaking private data.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .claims import verify_claim
from .comparison import extract_payment_profile
from .registry import DocumentRegistry
from .retrieval import LegalSearchEngine

VALID_MATTERS = frozenset({"matter-a", "matter-b"})


def validate_matter_id(matter_id: Optional[str]) -> str:
    """Validate that a requesting client matter ID is well-formed and authorized."""
    if not matter_id or not isinstance(matter_id, str) or matter_id not in VALID_MATTERS:
        raise ValueError(
            f"Invalid client matter ID: {matter_id!r}. Allowed matters: {sorted(VALID_MATTERS)}."
        )
    return matter_id


def safe_execute(step: str, fn: Callable[[], Any]) -> Dict[str, Any]:
    """Run an operation and return a structured result or predictable diagnostic error."""
    try:
        result = fn()
        return {"ok": True, "failed_step": None, "result": result, "error": None}
    except PermissionError as exc:
        return {
            "ok": False,
            "failed_step": step,
            "result": None,
            "error": {
                "error_type": "PermissionError",
                "user_message": "Access denied: you are not authorized to access another client's private data.",
                "diagnostic": f"{step}: {exc}",
            },
        }
    except ValueError as exc:
        return {
            "ok": False,
            "failed_step": step,
            "result": None,
            "error": {
                "error_type": "ValueError",
                "user_message": "The request parameters are invalid. Please verify the selected client or input.",
                "diagnostic": f"{step}: {exc}",
            },
        }
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "failed_step": step,
            "result": None,
            "error": {
                "error_type": "FileNotFoundError",
                "user_message": "A required file or model checkpoint could not be found.",
                "diagnostic": f"{step}: {exc}",
            },
        }
    except Exception as exc:
        return {
            "ok": False,
            "failed_step": step,
            "result": None,
            "error": {
                "error_type": type(exc).__name__,
                "user_message": f"Operation '{step}' could not be completed. No fabricated result was returned.",
                "diagnostic": f"{step}: {type(exc).__name__}: {exc}",
            },
        }


class ScopedCache:
    """In-memory cache strictly partitioned by `(matter_id, doc_version_id, operation, query_hash)`."""

    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries = max_entries
        self._store: Dict[Tuple[str, str, str, str], Any] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(matter_id: str, doc_version_id: str, operation: str, payload: Any) -> Tuple[str, str, str, str]:
        valid_m = validate_matter_id(matter_id)
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
        return (valid_m, str(doc_version_id or "default"), str(operation), digest)

    def get(self, matter_id: str, doc_version_id: str, operation: str, payload: Any) -> Tuple[bool, Any]:
        key = self.make_key(matter_id, doc_version_id, operation, payload)
        if key in self._store:
            self.hits += 1
            return True, self._store[key]
        self.misses += 1
        return False, None

    def set(self, matter_id: str, doc_version_id: str, operation: str, payload: Any, value: Any) -> None:
        key = self.make_key(matter_id, doc_version_id, operation, payload)
        if len(self._store) >= self.max_entries:
            oldest_key = next(iter(self._store))
            del self._store[oldest_key]
        self._store[key] = value

    def stats(self) -> Dict[str, Any]:
        return {"entries": len(self._store), "hits": self.hits, "misses": self.misses}


class ScopedWorkspace:
    """Single client-isolated façade across docs, search, GraphRAG, claims, meetings & cache."""

    def __init__(
        self,
        registry: DocumentRegistry,
        extracted_docs: List[Dict[str, Any]],
        corpus_by_id: Dict[str, Dict[str, Any]],
        client_a_minutes: Optional[Dict[str, Any]] = None,
        client_a_transcript_path: Optional[Path] = None,
        search_engine: Optional[LegalSearchEngine] = None,
        cache: Optional[ScopedCache] = None,
    ) -> None:
        self.registry = registry
        self.extracted_by_key = {
            (r["document_id"], r["version_id"], int(r["page"])): r for r in extracted_docs
        }
        self.corpus_by_id = corpus_by_id
        self._client_a_minutes = client_a_minutes
        self._client_a_transcript_path = client_a_transcript_path
        self.search_engine = search_engine
        self.cache = cache if cache is not None else ScopedCache()

    def active_response_version(self, matter_id: str) -> str:
        valid_m = validate_matter_id(matter_id)
        doc_id = f"{valid_m}-response"
        try:
            entry = self.registry.get_document(doc_id, requesting_matter_id=valid_m)
            return entry["version_id"]
        except (KeyError, PermissionError):
            return "none"

    def list_documents(self, matter_id: str) -> List[Dict[str, Any]]:
        valid_m = validate_matter_id(matter_id)
        return self.registry.list_accessible(valid_m)

    def get_document_record(
        self, matter_id: str, document_id: str, version_id: Optional[str] = None, page: int = 1
    ) -> Dict[str, Any]:
        valid_m = validate_matter_id(matter_id)
        entry = self.registry.get_document(document_id, version_id=version_id, requesting_matter_id=valid_m)
        rec = self.extracted_by_key.get((entry["document_id"], entry["version_id"], page))
        return {"registry_entry": entry, "extracted": rec}

    def answer_invoice_question(self, matter_id: str, invoice_id: str) -> Dict[str, Any]:
        """Answer an invoice query strictly from the requesting client's own private files."""
        valid_m = validate_matter_id(matter_id)
        active_ver = self.active_response_version(valid_m)
        cache_payload = {"invoice_id": invoice_id}
        hit, cached = self.cache.get(valid_m, active_ver, "invoice_qa", cache_payload)
        if hit:
            return {**cached, "cache_hit": True}

        docs = self.registry.list_accessible(valid_m)
        priv_docs = [d for d in docs if d.get("scope") == "private_client" and d.get("is_active")]
        findings: List[Dict[str, Any]] = []
        for entry in priv_docs:
            rec = self.extracted_by_key.get((entry["document_id"], entry["version_id"], 1))
            if rec is None:
                continue
            if invoice_id.lower() not in rec["selected_text"].lower():
                continue
            prof = extract_payment_profile(rec, requesting_matter_id=valid_m)
            findings.append(
                {
                    "document_id": entry["document_id"],
                    "version_id": entry["version_id"],
                    "source_file": entry["source_file"],
                    "payment_status": prof["payment_status"]["value"],
                    "amount_paid": prof["amount_paid"]["value"],
                    "payment_date": prof["payment_date"]["value"] if prof["payment_date"]["status"] != "missing" else "missing",
                    "raw_excerpt": rec["selected_text"],
                }
            )

        out = {
            "matter_id": valid_m,
            "active_response_version": active_ver,
            "invoice_id": invoice_id,
            "documents_consulted": [f["document_id"] + "@" + f["version_id"] for f in findings],
            "findings": findings,
            "cache_hit": False,
        }
        self.cache.set(valid_m, active_ver, "invoice_qa", cache_payload, out)
        return out

    def check_claim(
        self, matter_id: str, claim_id: str, claim_text: str, cited_evidence: Dict[str, Any]
    ) -> Dict[str, Any]:
        valid_m = validate_matter_id(matter_id)
        return verify_claim(
            claim_id=claim_id,
            matter_id=valid_m,
            claim_text=claim_text,
            cited_evidence=cited_evidence,
            registry=self.registry,
            extracted_by_key=self.extracted_by_key,
            corpus_by_id=self.corpus_by_id,
        )

    def get_client_a_meeting_transcript(self, matter_id: str) -> str:
        """Client A's `public_eval` meeting remains STRICTLY private Client A evidence."""
        valid_m = validate_matter_id(matter_id)
        if valid_m != "matter-a":
            raise PermissionError(
                f"Access denied: matter '{valid_m}' cannot access Client A's private meeting transcript "
                "(evaluation split 'public_eval' does not grant cross-client access)."
            )
        if self._client_a_transcript_path is None or not self._client_a_transcript_path.exists():
            raise FileNotFoundError("Client A meeting transcript not found.")
        return self._client_a_transcript_path.read_text(encoding="utf-8")

    def get_client_a_minutes(self, matter_id: str) -> Dict[str, Any]:
        """Generated minutes for Client A remain STRICTLY private Client A evidence."""
        valid_m = validate_matter_id(matter_id)
        if valid_m != "matter-a":
            raise PermissionError(
                f"Access denied: matter '{valid_m}' cannot access Client A's generated minutes."
            )
        if self._client_a_minutes is None:
            raise FileNotFoundError("Client A minutes artifact not loaded.")
        return self._client_a_minutes
