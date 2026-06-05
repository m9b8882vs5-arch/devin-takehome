"""
Tests for MockAgentClient.

Goals:
- All five interface methods work correctly.
- Outcome distribution is seedable and matches configured weights (statistically).
- Sessions are non-blocking: get_session returns RUNNING before resolves_at.
- Terminal results are populated exactly when terminal, absent otherwise.
- cancel_session drives the session to TIMED_OUT regardless of outcome.
- send_message unblocks a BLOCKED session and lets it resolve to SUCCEEDED.
- Unknown session IDs raise ValueError.
"""
import time

import pytest

from agent_orchestrator.adapters.mock_client import MockAgentClient
from agent_orchestrator.domain.types import (
    FailureCategory,
    SessionState,
    Task,
    TERMINAL_SESSION_STATES,
)


def make_task(**overrides) -> Task:
    defaults = dict(
        idempotency_key="github:owner/repo:issue:1",
        repo="owner/repo",
        issue_id="1",
        issue_type="lint",
        title="Fix lint",
        description="...",
    )
    return Task(**{**defaults, **overrides})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def drain_until_not_running(client: MockAgentClient, session_id: str, *, timeout: float = 2.0) -> SessionState:
    """Poll until the session leaves RUNNING state (including BLOCKED). Returns the new state."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = client.get_session(session_id)
        if snap.status != SessionState.RUNNING:
            return snap.status
        time.sleep(0.01)
    raise TimeoutError(f"Session {session_id} did not leave RUNNING within {timeout}s")


# ---------------------------------------------------------------------------
# Basic lifecycle
# ---------------------------------------------------------------------------

def test_create_session_returns_string_id():
    client = MockAgentClient(seed=42)
    task = make_task()
    session_id = client.create_session(task)
    assert isinstance(session_id, str) and session_id


def test_new_session_is_running_immediately():
    client = MockAgentClient(seed=42, min_duration_s=5.0, max_duration_s=10.0)
    task = make_task()
    session_id = client.create_session(task)
    snap = client.get_session(session_id)
    assert snap.status == SessionState.RUNNING
    assert snap.result is None


def test_session_leaves_running_after_duration():
    """Session must leave RUNNING state; outcome may be terminal or BLOCKED."""
    client = MockAgentClient(seed=0, min_duration_s=0.01, max_duration_s=0.02)
    task = make_task()
    session_id = client.create_session(task)
    state = drain_until_not_running(client, session_id)
    assert state != SessionState.RUNNING


def test_terminal_session_has_result_when_not_blocked():
    """SUCCEEDED, NEEDS_REVIEW, and FAILED must carry an AgentResult; BLOCKED must not."""
    for seed in range(50):
        client = MockAgentClient(seed=seed, min_duration_s=0.01, max_duration_s=0.02)
        task = make_task()
        sid = client.create_session(task)
        state = drain_until_not_running(client, sid)
        snap = client.get_session(sid)
        if state in (SessionState.SUCCEEDED, SessionState.NEEDS_REVIEW, SessionState.FAILED):
            assert snap.result is not None, f"seed={seed} state={state} missing result"
        elif state == SessionState.BLOCKED:
            assert snap.result is None, f"seed={seed}: BLOCKED session should have no result yet"


def test_non_terminal_result_is_none():
    client = MockAgentClient(seed=42, min_duration_s=5.0, max_duration_s=10.0)
    sid = client.create_session(make_task())
    snap = client.get_session(sid)
    assert snap.status == SessionState.RUNNING
    assert snap.result is None


# ---------------------------------------------------------------------------
# list_sessions / cancel_session
# ---------------------------------------------------------------------------

def test_list_sessions_includes_created():
    client = MockAgentClient(seed=1)
    task = make_task()
    sid1 = client.create_session(task)
    sid2 = client.create_session(make_task(idempotency_key="github:owner/repo:issue:2", issue_id="2"))
    assert sid1 in client.list_sessions()
    assert sid2 in client.list_sessions()


def test_cancel_session_sets_timed_out():
    client = MockAgentClient(seed=1, min_duration_s=5.0, max_duration_s=10.0)
    sid = client.create_session(make_task())
    client.cancel_session(sid)
    snap = client.get_session(sid)
    assert snap.status == SessionState.TIMED_OUT


def test_cancel_already_terminal_session_stays_timed_out():
    client = MockAgentClient(seed=0, min_duration_s=0.01, max_duration_s=0.02)
    sid = client.create_session(make_task())
    drain_until_not_running(client, sid)
    client.cancel_session(sid)
    assert client.get_session(sid).status == SessionState.TIMED_OUT


# ---------------------------------------------------------------------------
# send_message (unblocking)
# ---------------------------------------------------------------------------

def test_send_message_unblocks_blocked_session():
    # Force a BLOCKED outcome by weighting it 100%.
    client = MockAgentClient(
        seed=7,
        min_duration_s=0.01,
        max_duration_s=0.02,
        outcome_weights={SessionState.BLOCKED: 1.0},
    )
    sid = client.create_session(make_task())
    stable = drain_until_not_running(client, sid)
    assert stable == SessionState.BLOCKED

    client.send_message(sid, "Here is the missing API key")
    # After unblocking the session transitions back through RUNNING → SUCCEEDED.
    state = drain_until_not_running(client, sid)
    assert state == SessionState.SUCCEEDED
    snap = client.get_session(sid)
    assert snap.result is not None


# ---------------------------------------------------------------------------
# Unknown session
# ---------------------------------------------------------------------------

def test_get_session_unknown_raises():
    client = MockAgentClient()
    with pytest.raises(ValueError, match="Unknown session_id"):
        client.get_session("nonexistent")


def test_cancel_session_unknown_raises():
    client = MockAgentClient()
    with pytest.raises(ValueError, match="Unknown session_id"):
        client.cancel_session("nonexistent")


# ---------------------------------------------------------------------------
# Seeded reproducibility
# ---------------------------------------------------------------------------

def test_same_seed_produces_same_outcomes():
    def run(seed: int) -> list[SessionState]:
        client = MockAgentClient(seed=seed, min_duration_s=0.01, max_duration_s=0.02)
        results = []
        for i in range(10):
            task = make_task(
                idempotency_key=f"github:owner/repo:issue:{i}",
                issue_id=str(i),
            )
            sid = client.create_session(task)
            results.append(drain_until_not_running(client, sid))
        return results

    assert run(99) == run(99)
    assert run(0) != run(1)  # different seeds differ (probabilistically true)


# ---------------------------------------------------------------------------
# Outcome distribution (statistical smoke test)
# ---------------------------------------------------------------------------

def test_outcome_distribution_roughly_matches_weights():
    """Over 200 sessions, SUCCEEDED should be the dominant outcome.

    BLOCKED is a valid non-RUNNING stable state and is counted in the distribution.
    The distribution test uses drain_until_not_running so BLOCKED sessions don't hang.
    """
    client = MockAgentClient(seed=123, min_duration_s=0.01, max_duration_s=0.02)
    counts: dict[SessionState, int] = {s: 0 for s in SessionState}

    for i in range(200):
        task = make_task(
            idempotency_key=f"github:owner/repo:issue:{i}",
            issue_id=str(i),
        )
        sid = client.create_session(task)
        state = drain_until_not_running(client, sid)
        counts[state] += 1

    total = sum(counts.values())
    succeeded_pct = counts[SessionState.SUCCEEDED] / total
    # With default weights ~70%, allow ±15% for variance over 200 trials.
    assert 0.55 <= succeeded_pct <= 0.85, f"SUCCEEDED rate out of range: {succeeded_pct:.2%}"

    # At least some non-succeeded outcomes (failures, reviews, blocks).
    non_success = total - counts[SessionState.SUCCEEDED]
    assert non_success >= 10, "Expected some non-SUCCEEDED outcomes"


# ---------------------------------------------------------------------------
# FailureCategory
# ---------------------------------------------------------------------------

def test_failed_session_has_failure_category():
    """Every FAILED result must carry a non-None failure_category."""
    client = MockAgentClient(
        seed=5,
        min_duration_s=0.01,
        max_duration_s=0.02,
        outcome_weights={SessionState.FAILED: 1.0},
    )
    for i in range(20):
        task = make_task(idempotency_key=f"github:owner/repo:issue:{i}", issue_id=str(i))
        sid = client.create_session(task)
        drain_until_not_running(client, sid)
        snap = client.get_session(sid)
        assert snap.result is not None
        assert snap.result.failure_category is not None
        assert isinstance(snap.result.failure_category, FailureCategory)


def test_succeeded_session_has_no_failure_category():
    client = MockAgentClient(
        seed=3,
        min_duration_s=0.01,
        max_duration_s=0.02,
        outcome_weights={SessionState.SUCCEEDED: 1.0},
    )
    for i in range(10):
        task = make_task(idempotency_key=f"github:owner/repo:issue:{i}", issue_id=str(i))
        sid = client.create_session(task)
        drain_until_not_running(client, sid)
        snap = client.get_session(sid)
        assert snap.result is not None
        assert snap.result.failure_category is None


def test_failure_category_distribution_covers_all_categories():
    """Over enough FAILED sessions, all non-timeout failure categories should appear.
    FailureCategory.TIMED_OUT is stamped by the poller on cancel, not by the mock client."""
    client = MockAgentClient(
        seed=77,
        min_duration_s=0.01,
        max_duration_s=0.02,
        outcome_weights={SessionState.FAILED: 1.0},
    )
    seen: set[FailureCategory] = set()
    for i in range(100):
        task = make_task(idempotency_key=f"github:owner/repo:issue:{i}", issue_id=str(i))
        sid = client.create_session(task)
        drain_until_not_running(client, sid)
        snap = client.get_session(sid)
        assert snap.result is not None and snap.result.failure_category is not None
        seen.add(snap.result.failure_category)

    # MockAgentClient emits exactly these four categories; TIMED_OUT is stamped
    # by the poller, and AGENT_STUCK/AGENT_ERROR are OpenHands-adapter-specific.
    mock_categories = {
        FailureCategory.TEST_FAILURE,
        FailureCategory.DEPENDENCY_CONFLICT,
        FailureCategory.NEEDS_ARCHITECTURAL_DECISION,
        FailureCategory.MERGE_CONFLICT,
    }
    assert seen == mock_categories, f"Missing categories: {mock_categories - seen}"
