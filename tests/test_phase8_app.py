"""Streamlit UI smoke tests for Phase 8 (`vaidh/app.py`) using `streamlit.testing.v1.AppTest`."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _run_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception, f"Streamlit exception: {at.exception}"
    return at


def test_dashboard_and_all_pages_render_for_client_a():
    at = _run_app()
    assert "Dashboard" in at.header[0].value

    for nav in [
        "Document Management",
        "Legal Search & RAG",
        "Client Review",
        "Meeting Assistant",
        "Performance & Diagnostics",
    ]:
        at.sidebar.radio[0].set_value(nav).run()
        assert not at.exception, f"Exception on page '{nav}': {at.exception}"
        assert len(at.header) >= 1


def test_client_b_isolation_blocks_client_a_meeting_and_review():
    at = _run_app()
    # Switch active client to Client B
    at.sidebar.selectbox[0].set_value("matter-b").run()
    assert not at.exception

    # Meeting Assistant MUST block Client B and leak zero Client A content
    at.sidebar.radio[0].set_value("Meeting Assistant").run()
    assert not at.exception
    assert len(at.error) >= 1
    assert any("access denied" in e.value.lower() for e in at.error)

    # Client Review MUST show Client B private note only, never A-CEDAR-741 or Aster
    at.sidebar.radio[0].set_value("Client Review").run()
    assert not at.exception
    all_md = " ".join(m.value for m in at.markdown) + " ".join(i.value for i in at.info)
    assert "a-cedar-741" not in all_md.lower()
    assert "aster components" not in all_md.lower()


def test_client_a_version_switch_v1_to_v2_updates_comparison():
    at = _run_app()
    at.sidebar.radio[0].set_value("Client Review").run()
    assert not at.exception
    # Switch Client A active reply version to v2
    at.sidebar.selectbox[1].set_value("v2").run()
    assert not at.exception
    assert any("v2" in i.value for i in at.info)
    # Verify C03/C04 counterfactual banners appear
    assert any("C03" in s.value for s in at.success)
    assert any("C04" in e.value for e in at.error)
