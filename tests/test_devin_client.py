"""
Unit tests for DevinAgentClient parsing logic and HTTP layer.

All _build_session_status tests are pure (zero HTTP, zero ACU): they feed
real-captured fixture dicts directly into the function and assert exact values.

Key behavioral facts verified against the live Devin API:
- Completion is judged by pull_requests, NEVER by status literal.
  Devin does NOT self-terminate: a session with a merged PR still reports
  status="running", status_detail="waiting_for_user".
- PR object fields are {"pr_url": "...", "pr_state": "..."} — NOT url/html_url.
- acus_consumed is unreliable (observed 0.0 for a ~$2.5 session).
  cost_units is None at completion; settled cost is read from get_settled_cost().
- status="exit" only occurs after explicit cancel/terminate (DELETE).
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent_orchestrator.adapters.devin_client import DevinAgentClient, _build_session_status
from agent_orchestrator.domain.types import (
    FailureCategory,
    SessionState,
    Task,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "devin"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text())


def make_client() -> DevinAgentClient:
    return DevinAgentClient(api_key="cog_test_key", org_id="org-test-123")


def make_task() -> Task:
    return Task(
        idempotency_key="github:demo/repo:issue:1",
        repo="demo/repo",
        issue_id="1",
        issue_type="bug",
        title="Fix lint in src/",
        description="Run ruff and fix all lint errors.",
    )


def _mock_response(payload: dict | list, status_code: int = 200) -> MagicMock:
    body = json.dumps(payload).encode()
    mock = MagicMock()
    mock.content = body
    mock.status_code = status_code
    mock.raise_for_status.return_value = None
    mock.json.return_value = payload
    return mock


# ---------------------------------------------------------------------------
# _build_session_status — pure mapping tests (zero HTTP)
# The six required branches from the verified spec:
# ---------------------------------------------------------------------------

class TestBuildSessionStatus:

    def test_running_with_no_pr_returns_running(self):
        """status=running, status_detail=null, no PR → RUNNING, no result."""
        data = load_fixture("create_running.json")
        status = _build_session_status(data)
        assert status.status == SessionState.RUNNING
        assert status.result is None

    def test_waiting_for_user_with_no_pr_returns_blocked(self):
        """status=running, status_detail=waiting_for_user, no PR → BLOCKED.

        Verified: Devin pauses and waits for human input (e.g. GitHub write access
        not granted). No output yet — must NOT be mapped to SUCCEEDED.
        """
        data = load_fixture("waiting_for_user.json")
        status = _build_session_status(data)
        assert status.status == SessionState.BLOCKED
        assert status.result is None

    def test_exit_with_no_pr_returns_timed_out(self):
        """status=exit, no PR → TIMED_OUT.

        exit only occurs after explicit DELETE (cancel). No output produced.
        """
        data = load_fixture("exit_no_pr.json")
        status = _build_session_status(data)
        assert status.status == SessionState.TIMED_OUT
        assert status.result is not None
        assert status.result.cost_units is None  # pending settlement — NOT 0.0
        assert status.result.failure_category == FailureCategory.TIMED_OUT

    def test_completed_with_merged_pr_returns_succeeded(self):
        """pull_requests non-empty (pr_state=merged) → SUCCEEDED.

        The critical case: status is still "running" even though the PR merged.
        Completion is detected via pull_requests, not status.
        """
        data = load_fixture("completed_with_merged_pr.json")
        status = _build_session_status(data)
        assert status.status == SessionState.SUCCEEDED
        assert status.result is not None
        assert status.result.pr_url == "https://github.com/m9b8882vs5-arch/superset/pull/1"
        assert status.result.cost_units is None  # pending settlement — NOT 0.0

    def test_completed_pr_state_is_recorded_in_summary(self):
        """pr_state must be surfaced in summary since AgentResult has no pr_state field."""
        data = load_fixture("completed_with_merged_pr.json")
        status = _build_session_status(data)
        assert "merged" in status.result.summary

    def test_cost_is_none_not_zero_at_completion(self):
        """cost_units must be None (pending), not 0.0.

        acus_consumed is unreliable (verified: 0.0 even for ~$2.5 sessions).
        Recording 0.0 would permanently corrupt the unit-economics metrics.
        """
        data = load_fixture("completed_with_merged_pr.json")
        status = _build_session_status(data)
        assert status.result.cost_units is None

    def test_structured_output_used_as_summary_when_present(self):
        """structured_output (non-null) surfaces as result.summary."""
        data = dict(load_fixture("completed_with_merged_pr.json"),
                    structured_output="All lint errors fixed.")
        status = _build_session_status(data)
        assert status.result.summary == "All lint errors fixed."

    def test_open_pr_state_also_returns_succeeded(self):
        """pr_state=open → SUCCEEDED (PR raised, not yet merged — human decision)."""
        data = load_fixture("completed_with_merged_pr.json")
        pr_entry = dict(data["pull_requests"][0], pr_state="open")
        data = dict(data, pull_requests=[pr_entry])
        status = _build_session_status(data)
        assert status.status == SessionState.SUCCEEDED

    def test_closed_pr_state_also_returns_succeeded(self):
        """pr_state=closed → SUCCEEDED (edge case; don't over-engineer)."""
        data = load_fixture("completed_with_merged_pr.json")
        pr_entry = dict(data["pull_requests"][0], pr_state="closed")
        data = dict(data, pull_requests=[pr_entry])
        status = _build_session_status(data)
        assert status.status == SessionState.SUCCEEDED

    def test_empty_pr_url_falls_back_to_none(self):
        """Missing pr_url field in PR object → pr_url=None (defensive)."""
        data = load_fixture("completed_with_merged_pr.json")
        pr_entry = {"pr_state": "merged"}  # no pr_url
        data = dict(data, pull_requests=[pr_entry])
        status = _build_session_status(data)
        assert status.result.pr_url is None
        assert status.status == SessionState.SUCCEEDED  # still succeeded

    def test_unmapped_status_raises_value_error(self):
        """No silent default — unmapped status/detail must raise immediately."""
        data = dict(load_fixture("create_running.json"),
                    status="unknown_future_status",
                    status_detail=None)
        with pytest.raises(ValueError, match="Unmapped Devin"):
            _build_session_status(data)

    def test_claimed_status_returns_running(self):
        """status=claimed, status_detail=null, no PR → RUNNING.

        "claimed" is a pre-running state observed live immediately after session
        creation. Semantically "in progress, no output yet" — same as running.
        Observed: ValueError raised on the first get_session() poll of every new
        session. Poller exception containment recovered, but it was noisy.
        """
        data = load_fixture("claimed.json")
        status = _build_session_status(data)
        assert status.status == SessionState.RUNNING
        assert status.result is None

    def test_pull_requests_checked_before_status(self):
        """pull_requests present on any status → SUCCEEDED.

        Verifies the priority ordering: even if status=='exit', a PR present
        means the session produced output and should be SUCCEEDED, not TIMED_OUT.
        (Edge case not yet observed in practice but required by the spec.)
        """
        data = dict(load_fixture("exit_no_pr.json"),
                    pull_requests=[{"pr_url": "https://github.com/x/y/pull/1", "pr_state": "merged"}])
        status = _build_session_status(data)
        assert status.status == SessionState.SUCCEEDED
        assert status.result.pr_url == "https://github.com/x/y/pull/1"


# ---------------------------------------------------------------------------
# get_settled_cost — consumption endpoint (zero ACU)
# ---------------------------------------------------------------------------

class TestGetSettledCost:

    def test_returns_none_when_consumption_is_empty(self):
        """consumption_by_date=[] and total_acus=0.0 → None (pending), NOT 0.0.

        This is the verified live response under this org plan. Recording 0.0
        would permanently mark the session as free — the sentinel must be None.
        """
        client = make_client()
        mock_resp = _mock_response(load_fixture("consumption_empty.json"))

        with patch.object(client._http, "get", return_value=mock_resp):
            result = client.get_settled_cost("devin-abc123")

        assert result is None

    def test_returns_float_when_consumption_is_settled(self):
        """total_acus non-zero → return the float value."""
        client = make_client()
        payload = {"total_acus": 2.45, "consumption_by_date": [{"date": "2026-06-04", "acus": 2.45}]}
        mock_resp = _mock_response(payload)

        with patch.object(client._http, "get", return_value=mock_resp):
            result = client.get_settled_cost("devin-abc123")

        assert result == pytest.approx(2.45)

    def test_returns_none_on_http_error(self):
        """Network/HTTP errors must return None, not propagate."""
        import httpx as _httpx
        client = make_client()

        with patch.object(client._http, "get", side_effect=_httpx.HTTPError("timeout")):
            result = client.get_settled_cost("devin-abc123")

        assert result is None

    def test_calls_correct_consumption_url(self):
        """Verify the org-scoped consumption endpoint path."""
        client = make_client()
        mock_resp = _mock_response(load_fixture("consumption_empty.json"))

        with patch.object(client._http, "get", return_value=mock_resp) as mock_get:
            client.get_settled_cost("devin-abc123")

        url_called = mock_get.call_args.args[0]
        assert "org-test-123" in url_called
        assert "consumption" in url_called
        assert "devin-abc123" in url_called


# ---------------------------------------------------------------------------
# HTTP-layer tests
# ---------------------------------------------------------------------------

class TestCreateSession:

    def test_create_session_posts_prompt_and_returns_session_id(self):
        client = make_client()
        mock_resp = _mock_response(load_fixture("create_running.json"))

        with patch.object(client._http, "post", return_value=mock_resp) as mock_post:
            session_id = client.create_session(make_task())

        assert session_id == "devin-abc123"
        mock_post.assert_called_once()

    def test_create_session_sends_prompt_with_task_text(self):
        client = make_client()
        task = make_task()
        mock_resp = _mock_response(load_fixture("create_running.json"))

        with patch.object(client._http, "post", return_value=mock_resp) as mock_post:
            client.create_session(task)

        sent_json = mock_post.call_args.kwargs.get("json", {})
        assert "prompt" in sent_json
        assert task.title in sent_json["prompt"]
        assert task.description in sent_json["prompt"]


class TestGetSession:

    def test_get_session_maps_running_state(self):
        client = make_client()
        mock_resp = _mock_response(load_fixture("create_running.json"))

        with patch.object(client._http, "get", return_value=mock_resp):
            status = client.get_session("devin-abc123")

        assert status.status == SessionState.RUNNING

    def test_get_session_maps_completed_with_pr(self):
        client = make_client()
        mock_resp = _mock_response(load_fixture("completed_with_merged_pr.json"))

        with patch.object(client._http, "get", return_value=mock_resp):
            status = client.get_session("devin-abc123")

        assert status.status == SessionState.SUCCEEDED
        assert status.result.pr_url == "https://github.com/m9b8882vs5-arch/superset/pull/1"
        assert status.result.cost_units is None


class TestSendMessage:

    def test_send_message_posts_to_messages_endpoint(self):
        client = make_client()
        mock_resp = _mock_response({})

        with patch.object(client._http, "post", return_value=mock_resp) as mock_post:
            client.send_message("devin-abc123", "Please continue.")

        url_arg = mock_post.call_args.args[0]
        assert "devin-abc123" in url_arg
        assert "messages" in url_arg

    def test_send_message_uses_message_field(self):
        """Field name 'message' is verified — not 'content' or 'text'."""
        client = make_client()
        mock_resp = _mock_response({})

        with patch.object(client._http, "post", return_value=mock_resp) as mock_post:
            client.send_message("devin-abc123", "Please continue.")

        sent_json = mock_post.call_args.kwargs.get("json", {})
        assert sent_json.get("message") == "Please continue."


class TestCancelSession:

    def test_cancel_session_sends_delete(self):
        """cancel_session sends DELETE only — no pre-cancel GET needed for Devin."""
        client = make_client()

        with patch.object(client._http, "delete", return_value=_mock_response({})) as mock_del:
            client.cancel_session("devin-abc123")

        mock_del.assert_called_once()
        assert "devin-abc123" in mock_del.call_args.args[0]

    def test_cancel_session_survives_delete_failure(self):
        """DELETE errors must not propagate — poller must not crash."""
        import httpx as _httpx
        client = make_client()

        with patch.object(client._http, "delete", side_effect=_httpx.HTTPError("timeout")):
            client.cancel_session("devin-abc123")  # must not raise

    def test_get_session_after_cancel_returns_timed_out_with_null_cost(self):
        """After DELETE, Devin status becomes 'exit' — natural TIMED_OUT with cost=None.

        No stash mechanism needed: GET after DELETE returns the exit state directly.
        Cost is pending settlement; the poller must handle cost_units=None gracefully.
        """
        client = make_client()

        with patch.object(client._http, "delete", return_value=_mock_response({})):
            client.cancel_session("devin-abc123")

        exit_resp = _mock_response(load_fixture("exit_no_pr.json"))
        with patch.object(client._http, "get", return_value=exit_resp):
            status = client.get_session("devin-abc123")

        assert status.status == SessionState.TIMED_OUT
        assert status.result.cost_units is None  # pending settlement


class TestListSessions:

    def test_list_sessions_returns_session_ids(self):
        client = make_client()
        mock_resp = _mock_response(load_fixture("list_sessions.json"))

        with patch.object(client._http, "get", return_value=mock_resp):
            ids = client.list_sessions()

        assert ids == ["devin-abc123", "devin-def456"]
