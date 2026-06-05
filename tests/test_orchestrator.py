"""
Unit tests for Dispatcher, Poller, and EventInjector.

Strategy: inject `now` into every tick() call so time-dependent behaviour
(timeouts, not_before backoff) can be tested without real sleeps. The mock
client uses fast real-time durations (0.01–0.02 s) only where we need it to
actually resolve between calls; everywhere else we control time via `now`.

Layout:
- Dispatcher: dispatch, concurrency cap, not_before gate, idempotency
- Poller: succeeded/needs_review/failed paths, retry, dead-letter,
          RUNNING→BLOCKED transition, session timeout, BLOCKED timeout,
          unblock via send_message
- EventInjector: inject, duplicate idempotency
"""

import time
from datetime import timedelta

import pytest

from agent_orchestrator.adapters.mock_client import MockAgentClient
from agent_orchestrator.domain.agent_client import AgentClient
from agent_orchestrator.domain.types import (
    FailureCategory,
    SessionState,
    SessionStatus,
    Task,
    TaskStatus,
    TERMINAL_TASK_STATUSES,
    _now,
)
from agent_orchestrator.event_injector import EventInjector
from agent_orchestrator.orchestrator.config import OrchestratorConfig
from agent_orchestrator.orchestrator.dispatcher import Dispatcher
from agent_orchestrator.orchestrator.poller import Poller
from agent_orchestrator.persistence.repository import Repository


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def repo() -> Repository:
    r = Repository(":memory:")
    r.initialize()
    return r


@pytest.fixture
def config() -> OrchestratorConfig:
    return OrchestratorConfig(
        max_concurrency=3,
        session_timeout=timedelta(minutes=30),
        blocked_timeout=timedelta(hours=1),
        retry_delay=timedelta(seconds=10),
    )


def make_task(n: int = 1, **overrides) -> Task:
    defaults = dict(
        idempotency_key=f"github:owner/repo:issue:{n}",
        repo="owner/repo",
        issue_id=str(n),
        issue_type="lint",
        title=f"Fix issue {n}",
        description="...",
    )
    return Task(**{**defaults, **overrides})


def poll_until_stable(client: MockAgentClient, session_id: str, *, timeout: float = 2.0) -> SessionState:
    """Poll the mock until the session leaves RUNNING."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = client.get_session(session_id)
        if snap.status != SessionState.RUNNING:
            return snap.status
        time.sleep(0.01)
    raise TimeoutError(f"Session {session_id} did not leave RUNNING within {timeout}s")


def make_dispatcher(repo: Repository, client: MockAgentClient, config: OrchestratorConfig) -> Dispatcher:
    return Dispatcher(agent_client=client, repo=repo, config=config)


def make_poller(repo: Repository, client: MockAgentClient, config: OrchestratorConfig) -> Poller:
    return Poller(agent_client=client, repo=repo, config=config)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def test_dispatcher_dispatches_queued_task(repo, config):
    client = MockAgentClient(seed=0, min_duration_s=0.5, max_duration_s=1.0)
    dispatcher = make_dispatcher(repo, client, config)

    task = make_task()
    repo.insert_task(task)

    now = _now()
    count = dispatcher.tick(now)

    assert count == 1
    updated = repo.get_task(task.id)
    assert updated.status == TaskStatus.DISPATCHED
    assert updated.attempt_count == 1

    active = repo.list_active_attempts()
    assert len(active) == 1
    assert active[0].task_id == task.id
    assert active[0].status == SessionState.RUNNING
    assert active[0].attempt_number == 1


def test_dispatcher_respects_max_concurrency(repo, config):
    client = MockAgentClient(seed=1, min_duration_s=5.0, max_duration_s=10.0)
    dispatcher = make_dispatcher(repo, client, config)

    # Insert more tasks than max_concurrency (3)
    for i in range(5):
        repo.insert_task(make_task(i + 1))

    now = _now()
    count = dispatcher.tick(now)

    assert count == config.max_concurrency
    assert len(repo.list_active_attempts()) == config.max_concurrency

    # Remaining tasks stay QUEUED
    queued = repo.list_tasks_by_status(TaskStatus.QUEUED)
    assert len(queued) == 2


def test_dispatcher_does_not_exceed_concurrency_on_second_tick(repo, config):
    """Second tick with no completions should dispatch 0 — still at cap."""
    client = MockAgentClient(seed=2, min_duration_s=5.0, max_duration_s=10.0)
    dispatcher = make_dispatcher(repo, client, config)

    for i in range(5):
        repo.insert_task(make_task(i + 1))

    now = _now()
    count1 = dispatcher.tick(now)  # dispatches 3 (cap)
    count2 = dispatcher.tick(now)  # 0 free slots — nothing completed

    assert count1 == config.max_concurrency
    assert count2 == 0
    assert len(repo.list_active_attempts()) == config.max_concurrency


def test_dispatcher_skips_task_with_future_not_before(repo, config):
    client = MockAgentClient(seed=3)
    dispatcher = make_dispatcher(repo, client, config)

    now = _now()
    task = make_task(not_before=now + timedelta(minutes=10))
    repo.insert_task(task)

    count = dispatcher.tick(now)
    assert count == 0
    assert repo.get_task(task.id).status == TaskStatus.QUEUED


def test_dispatcher_dispatches_after_not_before_elapsed(repo, config):
    client = MockAgentClient(seed=4)
    dispatcher = make_dispatcher(repo, client, config)

    now = _now()
    task = make_task(not_before=now - timedelta(seconds=1))
    repo.insert_task(task)

    count = dispatcher.tick(now)
    assert count == 1


def test_dispatcher_increments_attempt_count(repo, config):
    client = MockAgentClient(seed=5, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.FAILED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task(max_attempts=3)
    repo.insert_task(task)
    now = _now()

    # Dispatch attempt 1
    dispatcher.tick(now)
    assert repo.get_task(task.id).attempt_count == 1

    # Resolve session and let poller requeue
    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)
    poller.tick(now + timedelta(seconds=5))

    # Task is QUEUED again with attempt_count=1
    assert repo.get_task(task.id).status == TaskStatus.QUEUED
    assert repo.get_task(task.id).attempt_count == 1

    # Clear not_before so dispatcher can pick it up, then dispatch attempt 2
    t = repo.get_task(task.id)
    t.not_before = None
    repo.update_task(t)

    dispatcher.tick(now)
    assert repo.get_task(task.id).attempt_count == 2


# ---------------------------------------------------------------------------
# Poller — happy paths
# ---------------------------------------------------------------------------

def test_poller_drives_succeeded_to_terminal(repo, config):
    client = MockAgentClient(seed=10, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.SUCCEEDED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task()
    repo.insert_task(task)
    now = _now()
    dispatcher.tick(now)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)
    poller.tick(now)

    updated = repo.get_task(task.id)
    assert updated.status == TaskStatus.SUCCEEDED


def test_poller_drives_needs_review_to_terminal(repo, config):
    client = MockAgentClient(seed=11, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.NEEDS_REVIEW: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task()
    repo.insert_task(task)
    now = _now()
    dispatcher.tick(now)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)
    poller.tick(now)

    updated = repo.get_task(task.id)
    assert updated.status == TaskStatus.NEEDS_REVIEW


# ---------------------------------------------------------------------------
# Poller — retry and dead-letter
# ---------------------------------------------------------------------------

def test_poller_requeues_failed_task_when_retries_remain(repo, config):
    client = MockAgentClient(seed=20, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.FAILED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task(max_attempts=3)
    repo.insert_task(task)
    now = _now()
    dispatcher.tick(now)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)
    poller.tick(now)

    updated = repo.get_task(task.id)
    assert updated.status == TaskStatus.QUEUED
    assert updated.not_before is not None
    assert updated.not_before > now
    assert updated.attempt_count == 1  # recorded first attempt


def test_poller_dead_letters_after_max_attempts(repo, config):
    client = MockAgentClient(seed=21, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.FAILED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task(max_attempts=1)
    repo.insert_task(task)
    now = _now()
    dispatcher.tick(now)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)
    poller.tick(now)

    updated = repo.get_task(task.id)
    assert updated.status == TaskStatus.DEAD_LETTER


def test_poller_dead_letters_timed_out_after_max_attempts(repo, config):
    """TIMED_OUT follows the same dead-letter path as FAILED."""
    client = MockAgentClient(seed=22, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.SUCCEEDED: 1.0})
    config_tight = OrchestratorConfig(
        max_concurrency=5,
        session_timeout=timedelta(milliseconds=1),  # immediately exceeded
        blocked_timeout=timedelta(hours=1),
        retry_delay=timedelta(seconds=10),
    )
    dispatcher = Dispatcher(agent_client=client, repo=repo, config=config_tight)
    poller = Poller(agent_client=client, repo=repo, config=config_tight)

    task = make_task(max_attempts=1)
    repo.insert_task(task)
    start = _now()
    dispatcher.tick(start)

    # Tick with now = start + 1 second so session_timeout (1ms) is exceeded
    poller.tick(start + timedelta(seconds=1))

    updated = repo.get_task(task.id)
    assert updated.status == TaskStatus.DEAD_LETTER


# ---------------------------------------------------------------------------
# Poller — BLOCKED transition
# ---------------------------------------------------------------------------

def test_poller_transitions_task_to_blocked(repo, config):
    client = MockAgentClient(seed=30, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.BLOCKED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task()
    repo.insert_task(task)
    now = _now()
    dispatcher.tick(now)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)   # waits for mock to reach BLOCKED
    poller.tick(now)

    updated = repo.get_task(task.id)
    assert updated.status == TaskStatus.BLOCKED

    attempt = repo.get_attempt_by_session_id(sid)
    assert attempt.status == SessionState.BLOCKED


def test_poller_times_out_blocked_session(repo, config):
    client = MockAgentClient(seed=31, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.BLOCKED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task(max_attempts=2)
    repo.insert_task(task)
    start = _now()
    dispatcher.tick(start)

    # Let the session reach BLOCKED state and tick once to persist the transition
    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)
    poller.tick(start)  # records BLOCKED with updated_at = start

    assert repo.get_task(task.id).status == TaskStatus.BLOCKED

    # Advance time past blocked_timeout (1 hour in config fixture)
    future = start + config.blocked_timeout + timedelta(seconds=1)
    poller.tick(future)  # should cancel and requeue (attempt_count=1 < max_attempts=2)

    updated = repo.get_task(task.id)
    assert updated.status == TaskStatus.QUEUED
    assert updated.not_before is not None


def test_poller_times_out_blocked_dead_letters_at_max_attempts(repo, config):
    client = MockAgentClient(seed=32, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.BLOCKED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task(max_attempts=1)
    repo.insert_task(task)
    start = _now()
    dispatcher.tick(start)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)
    poller.tick(start)  # record BLOCKED

    future = start + config.blocked_timeout + timedelta(seconds=1)
    poller.tick(future)

    assert repo.get_task(task.id).status == TaskStatus.DEAD_LETTER


def test_poller_unblocks_session_after_send_message(repo, config):
    """Proves the BLOCKED→RUNNING reconciliation path is exercised.

    After send_message the session re-enters RUNNING with a new resolves_at.
    The test ticks BEFORE that deadline to capture the intermediate state, then
    continues to SUCCEEDED.  Removing the RUNNING branch from poller.tick would
    leave the task BLOCKED after the first post-send tick, failing the mid-state
    assertions.
    """
    # Use 50–100 ms durations so there is a comfortable window between
    # send_message and the mock resolving; 10 ms would be a race on slow CI.
    client = MockAgentClient(seed=33, min_duration_s=0.05, max_duration_s=0.10,
                             outcome_weights={SessionState.BLOCKED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task()
    repo.insert_task(task)
    now = _now()
    dispatcher.tick(now)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)   # wait for mock to reach BLOCKED
    poller.tick(now)                 # reconcile: task/attempt → BLOCKED

    assert repo.get_task(task.id).status == TaskStatus.BLOCKED

    # Human sends a message — session flips back to RUNNING, new resolves_at set.
    client.send_message(sid, "Here is the token")

    # Tick immediately (no sleep) before the 50 ms resolves_at.
    # The poller should see RUNNING and advance task→DISPATCHED, attempt→RUNNING.
    now2 = _now()
    poller.tick(now2)

    mid_task = repo.get_task(task.id)
    mid_attempt = repo.list_active_attempts()[0]
    assert mid_task.status == TaskStatus.DISPATCHED, (
        "BLOCKED→RUNNING reconciliation failed: task should be DISPATCHED after send_message tick"
    )
    assert mid_attempt.status == SessionState.RUNNING, (
        "BLOCKED→RUNNING reconciliation failed: attempt should be RUNNING after send_message tick"
    )

    # Wait for the session to resolve to SUCCEEDED, then drive to terminal.
    poll_until_stable(client, sid)
    poller.tick(_now())

    assert repo.get_task(task.id).status == TaskStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# Poller — session timeout (RUNNING)
# ---------------------------------------------------------------------------

def test_poller_times_out_running_session(repo, config):
    client = MockAgentClient(seed=40, min_duration_s=5.0, max_duration_s=10.0,
                             outcome_weights={SessionState.SUCCEEDED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task(max_attempts=2)
    repo.insert_task(task)
    start = _now()
    dispatcher.tick(start)

    # Session won't resolve naturally (5–10s). Advance now past session_timeout (30 min).
    future = start + config.session_timeout + timedelta(seconds=1)
    poller.tick(future)

    updated = repo.get_task(task.id)
    assert updated.status == TaskStatus.QUEUED  # retried (max_attempts=2, attempt_count=1)
    assert updated.not_before is not None


# ---------------------------------------------------------------------------
# Poller — attempt result persisted
# ---------------------------------------------------------------------------

def test_poller_persists_result_on_success(repo, config):
    client = MockAgentClient(seed=50, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.SUCCEEDED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task()
    repo.insert_task(task)
    now = _now()
    dispatcher.tick(now)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)
    poller.tick(now)

    attempt = repo.get_attempt_by_session_id(sid)
    assert attempt is not None
    assert attempt.status == SessionState.SUCCEEDED
    assert attempt.ended_at is not None
    assert attempt.result is not None
    assert attempt.result.pr_url is not None


def test_poller_persists_failure_category_on_failure(repo, config):
    client = MockAgentClient(seed=51, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.FAILED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task(max_attempts=1)
    repo.insert_task(task)
    now = _now()
    dispatcher.tick(now)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)
    poller.tick(now)

    attempt = repo.get_attempt_by_session_id(sid)
    assert attempt.result is not None
    assert attempt.result.failure_category is not None


# ---------------------------------------------------------------------------
# Poller — timeout cost synthesis (adapter returns result=None)
# ---------------------------------------------------------------------------

class _NullResultClient(AgentClient):
    """Stub that returns result=None from get_session() after cancel_session().

    Models an adapter that does NOT implement the cost-stashing contract — i.e.
    it cancels the session but reports no cost metadata.  The poller must not
    silently pass that None through; it must synthesize an AgentResult instead.
    """

    def create_session(self, task: Task) -> str:
        return "stub-session"

    def get_session(self, session_id: str) -> SessionStatus:
        # Always returns TIMED_OUT with no result — cost metadata deliberately absent.
        return SessionStatus(status=SessionState.TIMED_OUT, result=None)

    def send_message(self, session_id: str, text: str) -> None:
        pass

    def list_sessions(self) -> list[str]:
        return ["stub-session"]

    def cancel_session(self, session_id: str) -> None:
        pass


def test_poller_synthesizes_timeout_result_when_adapter_returns_none(repo, config):
    """Poller must not pass result=None through on the timeout path.

    This test uses a stub adapter that deliberately returns result=None after
    cancel_session() — a valid but unhelpful adapter response.  The poller must
    synthesize an AgentResult with a non-zero elapsed-time cost estimate rather
    than silently recording cost=0.

    Run this BEFORE the fix: it must FAIL (result=None / cost=0.0).
    Run it AFTER: it must PASS.
    """
    client = _NullResultClient()
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task(max_attempts=1)
    repo.insert_task(task)

    start = _now()
    dispatcher.tick(start)
    sid = repo.list_active_attempts()[0].session_id

    # Advance time past session_timeout so the timeout branch fires.
    future = start + config.session_timeout + timedelta(seconds=1)
    poller.tick(future)

    attempt = repo.get_attempt_by_session_id(sid)
    assert attempt.status == SessionState.TIMED_OUT
    assert attempt.result is not None, (
        "Poller must synthesize a result even when the adapter returns None after cancel"
    )
    assert attempt.result.cost_units > 0, (
        f"Expected non-zero synthesized cost, got {attempt.result.cost_units!r}; "
        "poller must estimate from elapsed time, not silently record 0"
    )
    assert attempt.result.failure_category == FailureCategory.TIMED_OUT
    assert repo.get_task(task.id).status == TaskStatus.DEAD_LETTER


class _SpontaneousTimeoutClient(AgentClient):
    """Stub that reports TIMED_OUT with result=None via the normal polling path.

    Unlike _NullResultClient (which only surfaces TIMED_OUT after cancel_session),
    this adapter returns TIMED_OUT from the first get_session() call — before the
    poller's deadline logic has a chance to fire.  This exercises the gap where
    an adapter decides to time out a session on its own side and the result is None.
    """

    def create_session(self, task: Task) -> str:
        return "spontaneous-timeout-session"

    def get_session(self, session_id: str) -> SessionStatus:
        return SessionStatus(status=SessionState.TIMED_OUT, result=None)

    def send_message(self, session_id: str, text: str) -> None:
        pass

    def list_sessions(self) -> list[str]:
        return ["spontaneous-timeout-session"]

    def cancel_session(self, session_id: str) -> None:
        pass


def test_poller_tags_timed_out_failure_category_when_adapter_returns_no_result(repo, config):
    """TIMED_OUT failure_category must be set even when the adapter spontaneously
    returns TIMED_OUT with result=None via the normal polling path.

    This test targets the gap where tagging was guarded by `result is not None`:
    the deadline-exceeded path always synthesises a result first, so that guard
    never fired there — but the normal terminal path passes result through as-is.

    Run BEFORE the fix: must FAIL (attempt.result is None → failure_category not set).
    Run AFTER the fix: must PASS (result synthesised, failure_category = TIMED_OUT).
    """
    client = _SpontaneousTimeoutClient()
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task(max_attempts=1)
    repo.insert_task(task)

    start = _now()
    dispatcher.tick(start)
    sid = repo.list_active_attempts()[0].session_id

    # Tick well within session_timeout so the deadline-exceeded branch does NOT fire.
    # The adapter still returns TIMED_OUT via the normal get_session() polling path.
    before_deadline = start + timedelta(seconds=1)
    poller.tick(before_deadline)

    attempt = repo.get_attempt_by_session_id(sid)
    assert attempt.status == SessionState.TIMED_OUT
    assert attempt.result is not None, (
        "Poller must synthesise a result when the adapter returns TIMED_OUT "
        "with result=None via the normal polling path"
    )
    assert attempt.result.failure_category == FailureCategory.TIMED_OUT, (
        f"Expected FailureCategory.TIMED_OUT, got {attempt.result.failure_category!r}; "
        "TIMED_OUT tagging must be unconditional regardless of which path fires"
    )


# ---------------------------------------------------------------------------
# Poller — atomic paired writes
# ---------------------------------------------------------------------------

def test_poller_terminal_transition_is_atomic(repo, config, monkeypatch):
    """If the task-side write fails mid-transition, the attempt write must be
    rolled back too — preventing the stranded state where the attempt is terminal
    but the task stays DISPATCHED (invisible to both dispatcher and poller forever).

    With per-attempt exception handling in place (item 3), the error is caught and
    logged rather than propagated. We verify atomicity by checking the DB state
    directly: both records must be in their pre-transition state after the failure.
    """
    client = MockAgentClient(seed=99, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.SUCCEEDED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task()
    repo.insert_task(task)
    now = _now()
    dispatcher.tick(now)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)  # session resolves to SUCCEEDED

    def _raise(_task):
        raise RuntimeError("simulated db failure on task write")
    monkeypatch.setattr(repo, '_execute_update_task', _raise)

    # tick() catches and logs the exception; it must not propagate
    poller.tick(now)

    attempt_after = repo.get_attempt_by_session_id(sid)
    task_after = repo.get_task(task.id)

    # After atomic rollback both must be in their pre-transition state.
    assert attempt_after.status == SessionState.RUNNING, (
        f"Attempt committed to {attempt_after.status} while task write failed — "
        "task is now stranded DISPATCHED with no active attempt"
    )
    assert task_after.status == TaskStatus.DISPATCHED


def test_poller_blocked_transition_is_atomic(repo, config, monkeypatch):
    """Same atomicity requirement for the RUNNING→BLOCKED state transition.
    The error is caught by the per-attempt handler; DB state must be rolled back.
    """
    client = MockAgentClient(seed=98, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.BLOCKED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    task = make_task()
    repo.insert_task(task)
    now = _now()
    dispatcher.tick(now)

    sid = repo.list_active_attempts()[0].session_id
    poll_until_stable(client, sid)  # session resolves to BLOCKED

    def _raise(_task):
        raise RuntimeError("simulated db failure on task write")
    monkeypatch.setattr(repo, '_execute_update_task', _raise)

    # tick() catches and logs the exception; it must not propagate
    poller.tick(now)

    attempt_after = repo.get_attempt_by_session_id(sid)
    task_after = repo.get_task(task.id)

    # Both must roll back to pre-transition state (RUNNING / DISPATCHED).
    assert attempt_after.status == SessionState.RUNNING
    assert task_after.status == TaskStatus.DISPATCHED


# ---------------------------------------------------------------------------
# Exception containment — one bad session must not abort the whole tick
# ---------------------------------------------------------------------------

def test_poller_tick_continues_after_one_session_raises(repo, config, monkeypatch):
    """get_session raising for one session must not propagate out of tick() and
    must not prevent other sessions from being reconciled."""
    client = MockAgentClient(seed=200, min_duration_s=0.01, max_duration_s=0.02,
                             outcome_weights={SessionState.SUCCEEDED: 1.0})
    dispatcher = make_dispatcher(repo, client, config)
    poller = make_poller(repo, client, config)

    for i in range(1, 4):
        repo.insert_task(make_task(i))
    now = _now()
    dispatcher.tick(now)

    active = repo.list_active_attempts()
    assert len(active) == 3
    for a in active:
        poll_until_stable(client, a.session_id)

    fail_sid = active[0].session_id
    fail_task_id = active[0].task_id
    ok_task_ids = {a.task_id for a in active[1:]}

    original_get_session = client.get_session
    def patched_get_session(session_id):
        if session_id == fail_sid:
            raise RuntimeError("agent API unavailable")
        return original_get_session(session_id)
    monkeypatch.setattr(client, 'get_session', patched_get_session)

    # Must not raise even though one session fails
    poller.tick(now)

    # The two working sessions must be reconciled to SUCCEEDED
    for task_id in ok_task_ids:
        task = repo.get_task(task_id)
        assert task.status == TaskStatus.SUCCEEDED, (
            f"Task {task_id} not reconciled after a sibling session raised"
        )

    # The failing session's task must still be DISPATCHED — retryable next tick
    assert repo.get_task(fail_task_id).status == TaskStatus.DISPATCHED
    assert repo.get_attempt_by_session_id(fail_sid).status == SessionState.RUNNING


def test_dispatcher_tick_continues_after_create_session_raises(repo, config, monkeypatch):
    """create_session raising for one task must not propagate out of tick() and
    must not prevent other tasks from being dispatched."""
    client = MockAgentClient(seed=201, min_duration_s=5.0, max_duration_s=10.0)
    dispatcher = make_dispatcher(repo, client, config)

    for i in range(1, 4):
        repo.insert_task(make_task(i))

    # First call to create_session raises; subsequent calls work normally
    call_count = [0]
    original_create_session = client.create_session
    def patched_create_session(task):
        call_count[0] += 1
        if call_count[0] == 1:
            raise RuntimeError("agent API unavailable")
        return original_create_session(task)
    monkeypatch.setattr(client, 'create_session', patched_create_session)

    now = _now()
    count = dispatcher.tick(now)

    # 2 of 3 dispatched successfully
    assert count == 2
    assert len(repo.list_active_attempts()) == 2

    # The failed task must still be QUEUED with its original attempt_count
    queued = repo.list_tasks_by_status(TaskStatus.QUEUED)
    assert len(queued) == 1
    assert queued[0].attempt_count == 0  # DB was never written for the failed dispatch


# ---------------------------------------------------------------------------
# EventInjector
# ---------------------------------------------------------------------------

def test_event_injector_inserts_task(repo):
    injector = EventInjector(repo=repo)
    task = make_task()
    result = injector.inject(task)
    assert result.id == task.id
    assert repo.get_task(task.id) is not None


def test_event_injector_is_idempotent(repo):
    """Injecting the same event twice returns the existing task, no error."""
    injector = EventInjector(repo=repo)
    task = make_task()
    first = injector.inject(task)

    duplicate = make_task()  # same idempotency_key, different object/id
    second = injector.inject(duplicate)

    assert second.id == first.id
    # Only one task in the DB
    all_tasks = repo.list_tasks_by_status(TaskStatus.QUEUED)
    assert len(all_tasks) == 1
