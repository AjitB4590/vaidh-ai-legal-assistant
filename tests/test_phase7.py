"""Pytest verification suite for Phase 7 (Task 5: Isolation, Versioning, Perf & Failures)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.isolation import ScopedCache, validate_matter_id


def test_phase7_metrics_artifact_complete():
    assert config.PHASE7_METRICS_PATH.exists()
    assert config.PHASE7_LOG_PATH.exists()
    m = json.loads(config.PHASE7_METRICS_PATH.read_text(encoding="utf-8"))
    assert m["client_isolation_matrix"]["all_passed"] is True
    assert m["versioning_check"]["passed"] is True
    assert m["failure_simulations"]["all_safe"] is True
    assert m["performance_benchmark"]["quality_preserved"] is True


def test_client_isolation_and_zero_cross_client_leaks():
    m = json.loads(config.PHASE7_METRICS_PATH.read_text(encoding="utf-8"))
    checks = m["client_isolation_matrix"]["checks"]
    assert checks["scope_a_inv_2026_017"]["client_b_secrets_leaked"] == []
    assert checks["scope_b_inv_2026_017"]["client_a_secrets_leaked"] == []
    assert checks["scope_b_inv_2026_017"]["cache_did_not_leak_from_a"] is True
    assert checks["cross_client_doc_a_from_b_blocked"]["passed"] is True
    assert checks["cross_client_doc_b_from_a_blocked"]["passed"] is True
    assert checks["cross_client_meeting_transcript_blocked"]["passed"] is True
    assert checks["cross_client_meeting_minutes_blocked"]["passed"] is True
    assert checks["claim_c07_blocked_no_b_leak"]["passed"] is True


def test_versioning_and_old_citation_preservation():
    m = json.loads(config.PHASE7_METRICS_PATH.read_text(encoding="utf-8"))
    v = m["versioning_check"]
    assert v["v1_date_before_switch"] == "2026-03-28"
    assert v["v2_date_after_switch"] == "2026-03-30"
    assert v["petition_date_remains_missing"] == "missing"
    assert v["cache_key_rotated_on_v2_switch"] is True
    assert v["old_v1_still_opens_v1"] if "old_v1_still_opens_v1" in v else v["old_v1_citation_still_opens_v1"] is True
    assert v["old_v1_newer_version_flag"] == "v2"


def test_scoped_cache_prevents_client_and_version_collisions():
    cache = ScopedCache()
    cache.set("matter-a", "v1", "invoice_qa", {"inv": "INV-2026-017"}, {"secret": "A-CEDAR-741"})
    # Same query, different client -> MISS!
    hit_b, val_b = cache.get("matter-b", "v1", "invoice_qa", {"inv": "INV-2026-017"})
    assert hit_b is False and val_b is None
    # Same client, newer version -> MISS!
    hit_v2, val_v2 = cache.get("matter-a", "v2", "invoice_qa", {"inv": "INV-2026-017"})
    assert hit_v2 is False and val_v2 is None
    # Exact same client & version -> HIT!
    hit_a, val_a = cache.get("matter-a", "v1", "invoice_qa", {"inv": "INV-2026-017"})
    assert hit_a is True and val_a["secret"] == "A-CEDAR-741"
    # Invalid client ID -> ValueError!
    with pytest.raises(ValueError):
        validate_matter_id("matter-unknown")


def test_benchmark_reports_before_after_and_preserves_quality():
    m = json.loads(config.PHASE7_METRICS_PATH.read_text(encoding="utf-8"))
    pb = m["performance_benchmark"]
    before = pb["before_stateless_no_cache"]
    after = pb["after_persistent_engine_no_query_cache"]
    warm = pb["after_with_warm_scoped_cache"]
    assert before["latency"]["runs"] == 10
    assert after["latency"]["runs"] == 30
    assert warm["latency"]["runs"] == 30
    assert after["latency"]["mean_ms"] < before["latency"]["mean_ms"]
    assert warm["latency"]["mean_ms"] < after["latency"]["mean_ms"]
    assert before["quality"] == after["quality"]
