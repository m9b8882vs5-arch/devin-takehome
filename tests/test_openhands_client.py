"""
Unit tests for OpenHandsAgentClient parsing logic.

All tests feed fixture JSON directly into the parsing methods — no live HTTP.
The two extracted methods under test:
  _build_session_status(data, session_id) → SessionStatus
  _extract_summary(data) → str

These prove the status-mapping, cost-reading, pr_url-construction, and
failure-category logic are correct against real API response shapes.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent_orchestrator.adapters.openhands_client import OpenHandsAgentClient
from agent_orchestrator.domain.types import (
    FailureCategory,
    SessionState,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "openhands"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text())


def make_client() -> OpenHandsAgentClient:
    return OpenHandsAgentClient(base_url="http://127.0.0.1:3000")


# ---------------------------------------------------------------------------
# Status-mapping tests (via _build_session_status)
# ---------------------------------------------------------------------------

def test_running_returns_running_with_no_result():
    client = make_client()
    data = load_fixture("conversation_running.json")
    status = client._build_session_status(data, "any_id")
    assert status.status == SessionState.RUNNING
    assert status.result is None


def test_waiting_for_confirmation_maps_to_blocked():
    client = make_client()
    data = load_fixture("conversation_waiting.json")
    status = client._build_session_status(data, "any_id")
    assert status.status == SessionState.BLOCKED
    assert status.result is None


def test_finished_maps_to_succeeded_with_real_cost():
    """cost_units must equal the real fixture value 0.012919, not 0 or a default."""
    client = make_client()
    data = load_fixture("conversation_finished.json")
    status = client._build_session_status(data, "any_id")
    assert status.status == SessionState.SUCCEEDED
    assert status.result is not None
    assert status.result.cost_units == 0.012919


def test_finished_with_pr_constructs_github_url():
    client = make_client()
    client._session_repos["conv123"] = "myorg/myrepo"
    data = load_fixture("conversation_finished_with_pr.json")
    status = client._build_session_status(data, "conv123")
    assert status.status == SessionState.SUCCEEDED
    assert status.result is not None
    assert status.result.pr_url == "https://github.com/myorg/myrepo/pull/42"


def test_error_maps_to_failed_with_agent_error_category():
    client = make_client()
    data = load_fixture("conversation_error.json")
    status = client._build_session_status(data, "any_id")
    assert status.status == SessionState.FAILED
    assert status.result is not None
    assert status.result.failure_category == FailureCategory.AGENT_ERROR


def test_stuck_maps_to_failed_with_agent_stuck_category():
    client = make_client()
    data = load_fixture("conversation_stuck.json")
    status = client._build_session_status(data, "any_id")
    assert status.status == SessionState.FAILED
    assert status.result is not None
    assert status.result.failure_category == FailureCategory.AGENT_STUCK


def test_sandbox_missing_returns_timed_out_regardless_of_execution_status():
    """execution_status=finished but sandbox_status=MISSING → TIMED_OUT.
    Sandbox liveness takes priority over execution_status (verified server behavior)."""
    client = make_client()
    data = load_fixture("conversation_sandbox_missing.json")
    status = client._build_session_status(data, "any_id")
    assert status.status == SessionState.TIMED_OUT


# ---------------------------------------------------------------------------
# Events summary parsing test (via _extract_summary)
# ---------------------------------------------------------------------------

def test_extract_summary_returns_last_agent_message_event_text():
    """Must find the last agent MessageEvent and return llm_message.content[0].text."""
    client = make_client()
    data = load_fixture("events_with_message.json")
    summary = client._extract_summary(data)
    assert summary == "I have completed the task. The fix has been applied to fix_lint.py."


# ---------------------------------------------------------------------------
# Search-endpoint robustness tests (via get_session mocking HTTP layer)
# ---------------------------------------------------------------------------

def _make_search_mock(items: list) -> MagicMock:
    """Return a mock httpx Response whose .json() returns a search-shaped dict."""
    import json as _json
    payload = _json.dumps({"items": items}).encode()
    mock = MagicMock()
    mock.content = payload
    mock.raise_for_status.return_value = None
    mock.json.return_value = {"items": items}
    return mock


def test_get_session_returns_running_on_empty_200_body():
    """HTTP 200 with empty body from search endpoint is transient — must not crash.

    The real OpenHands server occasionally returns an empty body (verified).
    Treat it as not-yet-ready so the poller polls again next tick.
    """
    client = make_client()

    mock_resp = MagicMock()
    mock_resp.content = b""
    mock_resp.raise_for_status.return_value = None

    with patch.object(client._http, "get", return_value=mock_resp):
        status = client.get_session("any_id")

    assert status.status == SessionState.RUNNING
    assert status.result is None


def test_get_session_uses_individual_get_when_it_returns_valid_data():
    """Individual GET returns valid JSON → use it; no search call needed.

    When the search list is paginated and the session has scrolled off, the
    individual GET is the only reliable path to its status.  Current code
    (always-search) would return RUNNING here — this is a correctness gap.
    """
    import json as _json
    client = make_client()
    session_id = "conv-paginated-old"

    finished_data = {
        "id": session_id,
        "execution_status": "finished",
        "sandbox_status": "RUNNING",
        "metrics": {"accumulated_cost": 0.004383708},
        "pr_number": [],
    }
    individual_resp = MagicMock()
    individual_resp.content = _json.dumps(finished_data).encode()
    individual_resp.raise_for_status.return_value = None
    individual_resp.json.return_value = finished_data

    # Search returns nothing for this session (paginated away)
    def route_get(url, **kwargs):
        if url == "/api/v1/app-conversations/search":
            return _make_search_mock([])
        return individual_resp

    with patch.object(client._http, "get", side_effect=route_get):
        status = client.get_session(session_id)

    assert status.status == SessionState.SUCCEEDED
    assert status.result.cost_units == 0.004383708


def test_get_session_falls_back_to_search_on_empty_single_get_body():
    """Single-GET returns empty body → must fall back to search and return real cost.

    Verified: GET /api/v1/app-conversations/{id} intermittently returns HTTP 200
    with an empty body even AFTER the conversation is finished.  If we return
    RUNNING on empty body, the session hangs forever.  If we default cost to 0.0,
    the orchestrator permanently records $0.  The fix: fall back to /search for
    complete, stable data.
    """
    client = make_client()
    session_id = "conv-id-123"

    empty_resp = MagicMock()
    empty_resp.content = b""
    empty_resp.raise_for_status.return_value = None

    finished_item = {
        "id": session_id,
        "execution_status": "finished",
        "sandbox_status": "RUNNING",
        "metrics": {"accumulated_cost": 0.004383708},
        "pr_number": [],
    }
    search_resp = _make_search_mock([finished_item])

    def route_get(url, **kwargs):
        if url == "/api/v1/app-conversations/search":
            return search_resp
        return empty_resp  # individual GET or events

    with patch.object(client._http, "get", side_effect=route_get):
        status = client.get_session(session_id)

    assert status.status == SessionState.SUCCEEDED
    assert status.result is not None
    assert status.result.cost_units == 0.004383708


def test_get_session_returns_running_when_session_not_in_search_list():
    """Session absent from both single-GET and search list → RUNNING (transient).

    When the server hasn't propagated the session record yet, both endpoints may
    return nothing useful.  Return RUNNING so the poller retries next tick.
    """
    client = make_client()
    session_id = "our-session-id"

    empty_resp = MagicMock()
    empty_resp.content = b""
    empty_resp.raise_for_status.return_value = None

    # Search exists but does NOT contain our session_id
    search_resp = _make_search_mock([
        {"id": "other-session-id", "execution_status": "running", "sandbox_status": "RUNNING",
         "metrics": {"accumulated_cost": 0.0}, "pr_number": []},
    ])

    def route_get(url, **kwargs):
        if url == "/api/v1/app-conversations/search":
            return search_resp
        return empty_resp  # individual GET

    with patch.object(client._http, "get", side_effect=route_get):
        status = client.get_session(session_id)

    assert status.status == SessionState.RUNNING
    assert status.result is None
