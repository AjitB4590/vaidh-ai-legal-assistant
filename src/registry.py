"""Document registry with SHA-256 duplicate detection, versioning, and client isolation.

Key guarantees:
1. Uploading an exact byte duplicate under another filename records an alias without
   creating a duplicate logical document or re-extracting text.
2. Activating a newer revision (e.g. response_v2) preserves the original (v1) so old
   citations still resolve to v1 with `has_newer_version=True` and `newer_version_id='v2'`.
3. Client isolation: requesting another matter's private document raises PermissionError
   without revealing the private document's contents.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class DocumentRegistry:
    """In-memory and JSON-persisted registry of processed documents & versions."""

    def __init__(self, entries: Optional[List[Dict[str, Any]]] = None) -> None:
        self.entries: List[Dict[str, Any]] = entries if entries is not None else []

    @classmethod
    def load(cls, path: Path) -> "DocumentRegistry":
        if not path.exists():
            return cls([])
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data.get("documents", []))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "document_versions": len(self.entries),
            "documents": self.entries,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def find_by_sha256(self, sha256_hex: str, matter_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Find an existing document version with identical raw file bytes (same scope)."""
        target = sha256_hex.lower()
        for entry in self.entries:
            if entry["sha256"].lower() == target and entry.get("matter_id") == matter_id:
                return entry
        return None

    def register(
        self,
        document_id: str,
        version_id: str,
        source_file: str,
        sha256_hex: str,
        scope: str,
        matter_id: Optional[str] = None,
        language: str = "en",
        synthetic: bool = False,
        title: Optional[str] = None,
        revision_of: Optional[str] = None,
        is_active: bool = True,
        pages_processed: Optional[List[int]] = None,
        text_sha256: Optional[str] = None,
        extraction_method: Optional[str] = None,
        page_image_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Register a document version or record an exact-byte duplicate alias.

        Returns a dict with:
            {"decision": "registered" | "duplicate_of_existing" | "already_registered",
             "entry": <registry entry dict>}
        """
        norm_path = source_file.replace("\\", "/")
        sha_low = sha256_hex.lower()

        # 1. Exact duplicate check by SHA-256 within same matter scope
        existing = self.find_by_sha256(sha_low, matter_id=matter_id)
        if existing is not None:
            if existing["source_file"] == norm_path:
                return {"decision": "already_registered", "entry": existing}
            aliases = existing.setdefault("aliases", [])
            if norm_path not in aliases:
                aliases.append(norm_path)
            dup_records = existing.setdefault("duplicate_checks", [])
            if not any(d.get("alias_path") == norm_path for d in dup_records):
                dup_records.append(
                    {
                        "alias_path": norm_path,
                        "sha256": sha_low,
                        "matched_primary": existing["source_file"],
                        "checked_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
            return {"decision": "duplicate_of_existing", "entry": existing}

        # 2. Check if registering a new version of an existing document_id in same matter
        same_doc = [
            e for e in self.entries if e["document_id"] == document_id and e.get("matter_id") == matter_id
        ]

        entry: Dict[str, Any] = {
            "document_id": document_id,
            "version_id": version_id,
            "revision_of": revision_of,
            "is_active": is_active,
            "has_newer_version": False,
            "newer_version_id": None,
            "matter_id": matter_id,
            "scope": scope,  # "shared_public" | "private_client"
            "title": title,
            "language": language,
            "synthetic": synthetic,
            "source_file": norm_path,
            "sha256": sha_low,
            "aliases": [],
            "duplicate_checks": [],
            "pages_processed": pages_processed or [],
            "text_sha256": text_sha256,
            "extraction_method": extraction_method,
            "page_image_paths": page_image_paths or [],
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        self.entries.append(entry)

        # Link prior versions so old citations know a newer copy exists
        for prev in same_doc:
            if prev["version_id"] != version_id:
                prev["has_newer_version"] = True
                prev["newer_version_id"] = version_id
                if is_active:
                    prev["is_active"] = False

        return {"decision": "registered", "entry": entry}

    def set_active_version(
        self,
        document_id: str,
        version_id: str,
        matter_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Switch the active version for a document while retaining older versions for old links."""
        matches = [
            e for e in self.entries if e["document_id"] == document_id and e.get("matter_id") == matter_id
        ]
        target = next((e for e in matches if e["version_id"] == version_id), None)
        if target is None:
            raise KeyError(f"Document {document_id}@{version_id} not found for matter={matter_id}")
        for e in matches:
            e["is_active"] = e["version_id"] == version_id
        return target

    def get_document(
        self,
        document_id: str,
        version_id: Optional[str] = None,
        requesting_matter_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve a document entry while enforcing client isolation.

        - Shared public documents are readable by everyone.
        - Private client documents are readable ONLY when `requesting_matter_id == entry['matter_id']`.
        - If `version_id` is omitted, returns the currently active version.
        """
        candidates = [e for e in self.entries if e["document_id"] == document_id]
        if not candidates:
            raise KeyError(f"Document not found: {document_id}")

        if version_id is not None:
            entry = next((e for e in candidates if e["version_id"] == version_id), None)
            if entry is None:
                raise KeyError(f"Version {version_id} not found for document {document_id}")
        else:
            entry = next((e for e in candidates if e.get("is_active")), candidates[-1])

        if entry.get("scope") == "private_client":
            owner = entry.get("matter_id")
            if requesting_matter_id != owner:
                raise PermissionError(
                    f"Access denied: document '{document_id}' belongs to a different client matter."
                )
        return entry

    def list_accessible(self, requesting_matter_id: Optional[str]) -> List[Dict[str, Any]]:
        """List all registry entries accessible to the given matter (shared + own private docs)."""
        return [
            e
            for e in self.entries
            if e.get("scope") == "shared_public" or e.get("matter_id") == requesting_matter_id
        ]

    def summary(self) -> Dict[str, Any]:
        total_aliases = sum(len(e.get("aliases", [])) for e in self.entries)
        scopes: Dict[str, int] = {}
        for e in self.entries:
            key = e.get("matter_id") or e.get("scope", "unknown")
            scopes[key] = scopes.get(key, 0) + 1
        return {
            "logical_document_versions": len(self.entries),
            "unique_document_ids": len({e["document_id"] for e in self.entries}),
            "duplicate_aliases_recorded": total_aliases,
            "by_scope": scopes,
        }
