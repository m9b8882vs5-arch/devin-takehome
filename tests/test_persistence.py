"""
Tests for the Repository persistence layer.

Goals:
- Every Task field round-trips through SQLite with the same value and type.
- Every SessionAttempt field round-trips, including failure_category (None and non-None).
- attempt_cost_units and result_cost_units are stored and read back independently.
- Idempotency key uniqueness is enforced at the DB level.
- list_dispatchable_tasks correctly filters on status=QUEUED and not_before <= now.
- list_tasks_by_status filters by one or more statuses.
- update_task persists status, updated_at, not_before, attempt_count.
- update_attempt persists all result columns including failure_category.
- list_active_attempts returns only RUNNING and BLOCKED attempts.
- Naive datetimes are rejected at the boundary (not silently stored).
- Timezone-aware datetimes survive the round-trip (no naive/aware mixing).
"""
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from agent_orchestrator.domain.types import (
    AgentResult,
    FailureCategory,
    SessionAttempt,
    SessionState,
    Task,
    TaskStatus,
    _now,
)
from agent_orchestrator.persistence.repository import Repository


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def repo() -> Repository:
    r = Repository(":memory:")
    r.initialize()
    return r


def make_task(**overrides) -> Task:
    defaults = dict(
        idempotency_key="github:owner/repo:issue:1",
        repo="owner/repo",
        issue_id="1",
        issue_type="lint",
        title="Fix lint",
        description="Remove unused imports",
    )
    return Task(**{**defaults, **overrides})


def make_attempt(task: Task, session_id: str = "sess-1", **overrides) -> SessionAttempt:
    defaults = dict(task_id=task.id, session_id=session_id, attempt_number=1)
    return SessionAttempt(**{**defaults, **overrides})


# ---------------------------------------------------------------------------
# Task round-trip
# ---------------------------------------------------------------------------

def test_task_insert_and_get(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    fetched = repo.get_task(task.id)
    assert fetched is not None
    assert fetched.id == task.id
    assert fetched.idempotency_key == task.idempotency_key
    assert fetched.repo == task.repo
    assert fetched.issue_id == task.issue_id
    assert fetched.issue_type == task.issue_type
    assert fetched.title == task.title
    assert fetched.description == task.description
    assert fetched.status == TaskStatus.QUEUED
    assert fetched.max_attempts == 3
    assert fetched.attempt_count == 0
    assert fetched.not_before is None


def test_task_timestamps_are_timezone_aware(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    fetched = repo.get_task(task.id)
    assert fetched is not None
    for dt in [fetched.created_at, fetched.updated_at]:
        assert dt.tzinfo is not None
        assert dt.tzinfo == timezone.utc


def test_task_not_before_round_trips(repo: Repository):
    future = _now() + timedelta(minutes=5)
    task = make_task(not_before=future)
    repo.insert_task(task)
    fetched = repo.get_task(task.id)
    assert fetched is not None
    assert fetched.not_before is not None
    # Compare to millisecond precision (isoformat round-trips microseconds).
    assert abs((fetched.not_before - future).total_seconds()) < 0.001


def test_get_task_by_idempotency_key(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    fetched = repo.get_task_by_idempotency_key(task.idempotency_key)
    assert fetched is not None
    assert fetched.id == task.id


def test_get_task_missing_returns_none(repo: Repository):
    assert repo.get_task("nonexistent") is None


def test_idempotency_key_uniqueness_enforced(repo: Repository):
    task1 = make_task()
    task2 = make_task()  # same idempotency_key, different id
    repo.insert_task(task1)
    with pytest.raises(sqlite3.IntegrityError):
        repo.insert_task(task2)


# ---------------------------------------------------------------------------
# Task update
# ---------------------------------------------------------------------------

def test_update_task_persists_status_and_attempt_count(repo: Repository):
    task = make_task()
    repo.insert_task(task)

    task.status = TaskStatus.DISPATCHED
    task.attempt_count = 1
    task.updated_at = _now()
    repo.update_task(task)

    fetched = repo.get_task(task.id)
    assert fetched is not None
    assert fetched.status == TaskStatus.DISPATCHED
    assert fetched.attempt_count == 1


def test_update_task_sets_not_before(repo: Repository):
    task = make_task()
    repo.insert_task(task)

    backoff_until = _now() + timedelta(seconds=30)
    task.not_before = backoff_until
    task.status = TaskStatus.QUEUED
    task.updated_at = _now()
    repo.update_task(task)

    fetched = repo.get_task(task.id)
    assert fetched is not None
    assert fetched.not_before is not None
    assert abs((fetched.not_before - backoff_until).total_seconds()) < 0.001


def test_update_task_clears_not_before(repo: Repository):
    task = make_task(not_before=_now() + timedelta(seconds=60))
    repo.insert_task(task)

    task.not_before = None
    task.updated_at = _now()
    repo.update_task(task)

    fetched = repo.get_task(task.id)
    assert fetched is not None
    assert fetched.not_before is None


# ---------------------------------------------------------------------------
# list_dispatchable_tasks
# ---------------------------------------------------------------------------

def test_list_dispatchable_tasks_returns_queued_with_no_not_before(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    results = repo.list_dispatchable_tasks(_now())
    assert any(t.id == task.id for t in results)


def test_list_dispatchable_tasks_excludes_future_not_before(repo: Repository):
    task = make_task(not_before=_now() + timedelta(hours=1))
    repo.insert_task(task)
    results = repo.list_dispatchable_tasks(_now())
    assert not any(t.id == task.id for t in results)


def test_list_dispatchable_tasks_includes_elapsed_not_before(repo: Repository):
    task = make_task(not_before=_now() - timedelta(seconds=1))
    repo.insert_task(task)
    results = repo.list_dispatchable_tasks(_now())
    assert any(t.id == task.id for t in results)


def test_list_dispatchable_tasks_excludes_non_queued(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    task.status = TaskStatus.DISPATCHED
    task.updated_at = _now()
    repo.update_task(task)
    results = repo.list_dispatchable_tasks(_now())
    assert not any(t.id == task.id for t in results)


def test_list_dispatchable_tasks_ordered_by_created_at(repo: Repository):
    t1 = make_task(idempotency_key="k1", issue_id="1")
    t2 = make_task(idempotency_key="k2", issue_id="2")
    repo.insert_task(t1)
    repo.insert_task(t2)
    results = repo.list_dispatchable_tasks(_now())
    ids = [t.id for t in results]
    assert ids.index(t1.id) < ids.index(t2.id)


# ---------------------------------------------------------------------------
# list_tasks_by_status
# ---------------------------------------------------------------------------

def test_list_tasks_by_status_single(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    results = repo.list_tasks_by_status(TaskStatus.QUEUED)
    assert any(t.id == task.id for t in results)


def test_list_tasks_by_status_multiple(repo: Repository):
    t1 = make_task(idempotency_key="k1", issue_id="1")
    t2 = make_task(idempotency_key="k2", issue_id="2")
    repo.insert_task(t1)
    repo.insert_task(t2)
    t2.status = TaskStatus.DISPATCHED
    t2.updated_at = _now()
    repo.update_task(t2)

    results = repo.list_tasks_by_status(TaskStatus.QUEUED, TaskStatus.DISPATCHED)
    ids = {t.id for t in results}
    assert t1.id in ids
    assert t2.id in ids


def test_list_tasks_by_status_excludes_others(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    results = repo.list_tasks_by_status(TaskStatus.DISPATCHED)
    assert not any(t.id == task.id for t in results)


# ---------------------------------------------------------------------------
# dispatch_task conditional guard
# ---------------------------------------------------------------------------

def test_dispatch_task_guard_rejects_already_dispatched(repo: Repository):
    """dispatch_task must return False and make no DB changes when the task's
    status is no longer QUEUED (it was already claimed by a prior dispatch)."""
    task = make_task()
    repo.insert_task(task)
    now = _now()

    task.status = TaskStatus.DISPATCHED
    task.attempt_count = 1
    task.updated_at = now
    attempt1 = make_attempt(task, session_id="sess-1",
                            attempt_number=1, started_at=now, updated_at=now)

    # First dispatch: task is QUEUED → succeeds.
    claimed = repo.dispatch_task(task, attempt1)
    assert claimed is True
    assert repo.get_task(task.id).status == TaskStatus.DISPATCHED
    assert repo.get_task(task.id).attempt_count == 1

    # Second dispatch: task is now DISPATCHED, guard rejects it.
    task.attempt_count = 2
    attempt2 = make_attempt(task, session_id="sess-2",
                            attempt_number=2, started_at=now, updated_at=now)
    claimed = repo.dispatch_task(task, attempt2)
    assert claimed is False

    # DB must be unchanged: status, attempt_count, and attempt list all as-was.
    after = repo.get_task(task.id)
    assert after.status == TaskStatus.DISPATCHED
    assert after.attempt_count == 1
    assert len(repo.list_active_attempts()) == 1


# ---------------------------------------------------------------------------
# SessionAttempt round-trip
# ---------------------------------------------------------------------------

def test_attempt_insert_and_get(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    attempt = make_attempt(task)
    repo.insert_attempt(attempt)

    fetched = repo.get_attempt_by_session_id(attempt.session_id)
    assert fetched is not None
    assert fetched.id == attempt.id
    assert fetched.task_id == task.id
    assert fetched.session_id == attempt.session_id
    assert fetched.attempt_number == 1
    assert fetched.status == SessionState.RUNNING
    assert fetched.result is None
    assert fetched.ended_at is None


def test_attempt_timestamps_are_timezone_aware(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    attempt = make_attempt(task)
    repo.insert_attempt(attempt)

    fetched = repo.get_attempt_by_session_id(attempt.session_id)
    assert fetched is not None
    for dt in [fetched.started_at, fetched.updated_at]:
        assert dt.tzinfo is not None


def test_attempt_with_succeeded_result_round_trips(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    result = AgentResult(
        summary="All lint fixed",
        files_touched=["src/foo.py", "src/bar.py"],
        cost_units=1.23,
        pr_url="https://github.com/owner/repo/pull/42",
        failure_category=None,
    )
    # attempt_cost_units (orchestrator side) deliberately differs from result.cost_units.
    attempt = make_attempt(task, result=result, status=SessionState.SUCCEEDED,
                           ended_at=_now(), cost_units=0.0)
    repo.insert_attempt(attempt)

    fetched = repo.get_attempt_by_session_id(attempt.session_id)
    assert fetched is not None
    assert fetched.cost_units == 0.0           # attempt_cost_units column
    assert fetched.result is not None
    assert fetched.result.summary == "All lint fixed"
    assert fetched.result.files_touched == ["src/foo.py", "src/bar.py"]
    assert fetched.result.cost_units == 1.23   # result_cost_units column
    assert fetched.result.pr_url == "https://github.com/owner/repo/pull/42"
    assert fetched.result.failure_category is None


def test_attempt_failure_category_round_trips(repo: Repository):
    """failure_category must survive the storage layer for every FailureCategory value."""
    task = make_task()
    repo.insert_task(task)

    for i, category in enumerate(FailureCategory):
        result = AgentResult(
            summary=f"Failed: {category.value}",
            files_touched=[],
            cost_units=0.5,
            failure_category=category,
        )
        attempt = make_attempt(
            task,
            session_id=f"sess-{i}",
            attempt_number=i + 1,
            result=result,
            status=SessionState.FAILED,
            ended_at=_now(),
            cost_units=result.cost_units,
        )
        repo.insert_attempt(attempt)

        fetched = repo.get_attempt_by_session_id(f"sess-{i}")
        assert fetched is not None
        assert fetched.result is not None
        assert fetched.result.failure_category == category


def test_attempt_failure_category_none_round_trips(repo: Repository):
    """None failure_category must come back as None, not some default."""
    task = make_task()
    repo.insert_task(task)
    result = AgentResult(
        summary="Needs review",
        files_touched=["main.py"],
        cost_units=2.0,
        failure_category=None,
    )
    attempt = make_attempt(task, result=result, status=SessionState.NEEDS_REVIEW,
                           ended_at=_now(), cost_units=result.cost_units)
    repo.insert_attempt(attempt)

    fetched = repo.get_attempt_by_session_id(attempt.session_id)
    assert fetched is not None
    assert fetched.result is not None
    assert fetched.result.failure_category is None


# ---------------------------------------------------------------------------
# SessionAttempt update
# ---------------------------------------------------------------------------

def test_update_attempt_persists_terminal_state(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    attempt = make_attempt(task)
    repo.insert_attempt(attempt)

    ended = _now()
    result = AgentResult(
        summary="Done",
        files_touched=["a.py"],
        cost_units=3.5,
        pr_url="https://github.com/owner/repo/pull/99",
        failure_category=None,
    )
    attempt.status = SessionState.SUCCEEDED
    attempt.ended_at = ended
    attempt.result = result
    attempt.cost_units = result.cost_units
    attempt.updated_at = ended
    repo.update_attempt(attempt)

    fetched = repo.get_attempt_by_session_id(attempt.session_id)
    assert fetched is not None
    assert fetched.status == SessionState.SUCCEEDED
    assert fetched.ended_at is not None
    assert fetched.result is not None
    assert fetched.result.pr_url == "https://github.com/owner/repo/pull/99"


def test_update_attempt_sets_failure_category(repo: Repository):
    task = make_task()
    repo.insert_task(task)
    attempt = make_attempt(task)
    repo.insert_attempt(attempt)

    result = AgentResult(
        summary="Tests broke",
        files_touched=[],
        cost_units=1.0,
        failure_category=FailureCategory.TEST_FAILURE,
    )
    attempt.status = SessionState.FAILED
    attempt.ended_at = _now()
    attempt.result = result
    attempt.cost_units = result.cost_units
    attempt.updated_at = _now()
    repo.update_attempt(attempt)

    fetched = repo.get_attempt_by_session_id(attempt.session_id)
    assert fetched is not None
    assert fetched.result is not None
    assert fetched.result.failure_category == FailureCategory.TEST_FAILURE


# ---------------------------------------------------------------------------
# list_active_attempts
# ---------------------------------------------------------------------------

def test_list_active_attempts_returns_running_and_blocked(repo: Repository):
    task = make_task()
    repo.insert_task(task)

    running = make_attempt(task, session_id="sess-run", attempt_number=1,
                           status=SessionState.RUNNING)
    blocked = make_attempt(task, session_id="sess-blk", attempt_number=2,
                           status=SessionState.BLOCKED)
    done = make_attempt(task, session_id="sess-done", attempt_number=3,
                        status=SessionState.SUCCEEDED)
    repo.insert_attempt(running)
    repo.insert_attempt(blocked)
    repo.insert_attempt(done)

    active = repo.list_active_attempts()
    session_ids = {a.session_id for a in active}
    assert "sess-run" in session_ids
    assert "sess-blk" in session_ids
    assert "sess-done" not in session_ids


def test_list_active_attempts_empty_when_none(repo: Repository):
    assert repo.list_active_attempts() == []


# ---------------------------------------------------------------------------
# cost_units separation (attempt_cost_units vs result_cost_units)
# ---------------------------------------------------------------------------

def test_attempt_and_result_cost_units_are_stored_independently(repo: Repository):
    """attempt_cost_units and result_cost_units must be read back as distinct values."""
    task = make_task()
    repo.insert_task(task)
    result = AgentResult(
        summary="Done",
        files_touched=[],
        cost_units=9.99,   # agent-reported cost
    )
    attempt = make_attempt(task, result=result, status=SessionState.SUCCEEDED,
                           ended_at=_now(), cost_units=0.0)  # orchestrator tracked 0 so far
    repo.insert_attempt(attempt)

    fetched = repo.get_attempt_by_session_id(attempt.session_id)
    assert fetched is not None
    assert fetched.cost_units == 0.0            # attempt_cost_units
    assert fetched.result is not None
    assert fetched.result.cost_units == 9.99    # result_cost_units


def test_attempt_cost_units_updates_independently(repo: Repository):
    """update_attempt can change attempt_cost_units without affecting result_cost_units."""
    task = make_task()
    repo.insert_task(task)
    attempt = make_attempt(task, cost_units=0.0)
    repo.insert_attempt(attempt)

    result = AgentResult(summary="Done", files_touched=[], cost_units=5.0)
    attempt.cost_units = 3.0        # orchestrator's tracked value
    attempt.result = result         # agent reported 5.0
    attempt.status = SessionState.SUCCEEDED
    attempt.ended_at = _now()
    attempt.updated_at = _now()
    repo.update_attempt(attempt)

    fetched = repo.get_attempt_by_session_id(attempt.session_id)
    assert fetched is not None
    assert fetched.cost_units == 3.0            # attempt_cost_units
    assert fetched.result is not None
    assert fetched.result.cost_units == 5.0     # result_cost_units


def test_result_cost_units_is_null_without_result(repo: Repository):
    """A running attempt with no result must have NULL result_cost_units on read."""
    task = make_task()
    repo.insert_task(task)
    attempt = make_attempt(task, cost_units=0.0)
    repo.insert_attempt(attempt)

    fetched = repo.get_attempt_by_session_id(attempt.session_id)
    assert fetched is not None
    assert fetched.result is None       # no result yet
    assert fetched.cost_units == 0.0   # attempt_cost_units is 0


# ---------------------------------------------------------------------------
# Naive datetime rejection
# ---------------------------------------------------------------------------

def test_insert_task_rejects_naive_datetime(repo: Repository):
    task = make_task()
    task.created_at = datetime(2024, 1, 1, 12, 0, 0)  # naive
    with pytest.raises(ValueError, match="timezone-aware"):
        repo.insert_task(task)


def test_insert_task_rejects_naive_not_before(repo: Repository):
    task = make_task()
    task.not_before = datetime(2024, 1, 1, 12, 0, 0)  # naive
    with pytest.raises(ValueError, match="timezone-aware"):
        repo.insert_task(task)


def test_list_dispatchable_tasks_rejects_naive_now(repo: Repository):
    with pytest.raises(ValueError, match="timezone-aware"):
        repo.list_dispatchable_tasks(datetime(2024, 1, 1, 12, 0, 0))  # naive


# ---------------------------------------------------------------------------
# UTC normalization (non-UTC aware datetimes)
# ---------------------------------------------------------------------------

def test_non_utc_not_before_is_dispatchable_when_now_is_past_that_instant(repo: Repository):
    """A task whose not_before is in a non-UTC timezone must still be returned
    by list_dispatchable_tasks when the UTC now is past that instant.

    Without UTC normalization the ISO strings compare lexically wrong:
        "2024-01-01T10:00:00+09:00" > "2024-01-01T02:00:00+00:00"  (string order)
    even though +09:00 is one hour BEFORE UTC 02:00, making the task dispatchable.
    This test is RED on the current code and GREEN after the fix.
    """
    jst = timezone(timedelta(hours=9))
    # not_before = 2024-01-01 10:00 JST = 2024-01-01 01:00 UTC
    not_before_jst = datetime(2024, 1, 1, 10, 0, 0, tzinfo=jst)

    task = make_task(not_before=not_before_jst)
    repo.insert_task(task)

    # now = 2024-01-01 02:00 UTC — one hour after not_before in real time
    now_utc = datetime(2024, 1, 1, 2, 0, 0, tzinfo=timezone.utc)

    results = repo.list_dispatchable_tasks(now_utc)
    assert any(t.id == task.id for t in results), (
        "Task with +09:00 not_before was not returned even though now is past that instant; "
        "likely caused by lexical ISO-string comparison without UTC normalization"
    )


def test_non_utc_not_before_is_not_dispatchable_before_its_instant(repo: Repository):
    """Mirror test: same non-UTC not_before must NOT appear when now is before the instant."""
    jst = timezone(timedelta(hours=9))
    # not_before = 2024-01-01 10:00 JST = 2024-01-01 01:00 UTC
    not_before_jst = datetime(2024, 1, 1, 10, 0, 0, tzinfo=jst)

    task = make_task(not_before=not_before_jst)
    repo.insert_task(task)

    # now = 2024-01-01 00:30 UTC — 30 minutes BEFORE the not_before instant
    now_utc = datetime(2024, 1, 1, 0, 30, 0, tzinfo=timezone.utc)

    results = repo.list_dispatchable_tasks(now_utc)
    assert not any(t.id == task.id for t in results)


def test_non_utc_now_normalizes_correctly(repo: Repository):
    """A non-UTC now passed to list_dispatchable_tasks must be normalized
    to the correct UTC instant for comparison, not compared as a raw string."""
    jst = timezone(timedelta(hours=9))
    task = make_task()  # no not_before
    repo.insert_task(task)

    # now = 2024-01-01 11:00 JST = 2024-01-01 02:00 UTC — definitely past any backoff
    now_jst = datetime(2024, 1, 1, 11, 0, 0, tzinfo=jst)

    results = repo.list_dispatchable_tasks(now_jst)
    assert any(t.id == task.id for t in results)


def test_round_trip_preserves_utc_equivalence_for_non_utc_input(repo: Repository):
    """A datetime stored in +09:00 must round-trip as the same UTC instant (not same wall clock)."""
    jst = timezone(timedelta(hours=9))
    not_before_jst = datetime(2024, 1, 1, 10, 0, 0, tzinfo=jst)
    expected_utc = datetime(2024, 1, 1, 1, 0, 0, tzinfo=timezone.utc)

    task = make_task(not_before=not_before_jst)
    repo.insert_task(task)

    fetched = repo.get_task(task.id)
    assert fetched.not_before is not None
    # After normalization the stored value is UTC; the instant must match.
    assert fetched.not_before == expected_utc
