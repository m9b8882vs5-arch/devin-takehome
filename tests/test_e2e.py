"""
End-to-end tests: dispatcher + poller + mock agent + SQLite persistence.

These tests run both control loops in a tick loop and verify the full
state machine from task injection through terminal outcome. Unlike the unit
tests they prove that the two loops work correctly together, that retry/backoff
cycles complete, and that all metrics data (cost, failure_category) survives
the storage layer.

Config choices:
  - retry_delay=100ms, blocked_timeout=200ms  — fast enough for tests
  - min/max_duration_s=0.01/0.03             — sessions resolve quickly
  - tick_sleep=0.02s                         — enough headroom for resolution
"""
import time
from datetime import timedelta

import pytest

from agent_orchestrator.adapters.mock_client import MockAgentClient
from agent_orchestrator.domain.types import (
    FailureCategory,
    SessionState,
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
# Fixtures and helpers
# ---------------------------------------------------------------------------

FAST_SESSION = dict(min_duration_s=0.01, max_duration_s=0.03)

E2E_CONFIG = OrchestratorConfig(
    max_concurrency=5,
    session_timeout=timedelta(seconds=5),
    blocked_timeout=timedelta(milliseconds=200),
    retry_delay=timedelta(milliseconds=100),
)


@pytest.fixture
def repo() -> Repository:
    r = Repository(":memory:")
    r.initialize()
    return r


def make_components(repo: Repository, seed: int, config: OrchestratorConfig = E2E_CONFIG,
                    **client_kwargs) -> tuple[MockAgentClient, Dispatcher, Poller, EventInjector]:
    client = MockAgentClient(seed=seed, **{**FAST_SESSION, **client_kwargs})
    dispatcher = Dispatcher(agent_client=client, repo=repo, config=config)
    poller = Poller(agent_client=client, repo=repo, config=config)
    injector = EventInjector(repo=repo)
    return client, dispatcher, poller, injector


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


def run_to_completion(
    dispatcher: Dispatcher,
    poller: Poller,
    repo: Repository,
    expected_count: int,
    *,
    max_ticks: int = 500,
    tick_sleep_s: float = 0.02,
) -> int:
    """Tick both loops until `expected_count` tasks are terminal. Returns tick count."""
    for tick in range(max_ticks):
        now = _now()
        dispatcher.tick(now)
        poller.tick(now)
        if len(repo.list_tasks_by_status(*TERMINAL_TASK_STATUSES)) == expected_count:
            return tick
        time.sleep(tick_sleep_s)

    counts = {s.value: len(repo.list_tasks_by_status(s)) for s in TaskStatus}
    pytest.fail(
        f"run_to_completion: {expected_count} tasks did not reach terminal within "
        f"{max_ticks} ticks. Current status counts: {counts}"
    )


# ---------------------------------------------------------------------------
# 1. Single-task full lifecycle
# ---------------------------------------------------------------------------

def test_single_task_full_lifecycle(repo):
    """One task goes QUEUED → DISPATCHED → SUCCEEDED with all result fields set."""
    _, dispatcher, poller, injector = make_components(
        repo, seed=0, outcome_weights={SessionState.SUCCEEDED: 1.0}
    )

    task = injector.inject(make_task())
    assert repo.get_task(task.id).status == TaskStatus.QUEUED

    run_to_completion(dispatcher, poller, repo, expected_count=1)

    final = repo.get_task(task.id)
    assert final.status == TaskStatus.SUCCEEDED
    assert final.attempt_count == 1
    assert final.not_before is None  # cleared; no pending retry

    attempts = repo.list_attempts_for_task(task.id)
    assert len(attempts) == 1
    a = attempts[0]
    assert a.status == SessionState.SUCCEEDED
    assert a.attempt_number == 1
    assert a.started_at is not None
    assert a.ended_at is not None
    assert a.ended_at >= a.started_at
    assert a.result is not None
    assert a.result.pr_url is not None
    assert a.result.cost_units > 0
    assert a.result.failure_category is None


# ---------------------------------------------------------------------------
# 2. Batch — all succeed
# ---------------------------------------------------------------------------

def test_batch_all_succeed(repo):
    """10 tasks seeded to SUCCEEDED all reach SUCCEEDED with PRs."""
    _, dispatcher, poller, injector = make_components(
        repo, seed=1, outcome_weights={SessionState.SUCCEEDED: 1.0}
    )

    tasks = [injector.inject(make_task(i)) for i in range(10)]
    run_to_completion(dispatcher, poller, repo, expected_count=10)

    for task in tasks:
        final = repo.get_task(task.id)
        assert final.status == TaskStatus.SUCCEEDED
        attempts = repo.list_attempts_for_task(task.id)
        assert len(attempts) == 1
        assert attempts[0].result.pr_url is not None


# ---------------------------------------------------------------------------
# 3. Mixed outcomes — all reach terminal
# ---------------------------------------------------------------------------

def test_all_tasks_reach_terminal_with_mixed_outcomes(repo):
    """20 tasks with default distribution all reach a terminal state."""
    _, dispatcher, poller, injector = make_components(repo, seed=42)

    for i in range(20):
        injector.inject(make_task(i))

    run_to_completion(dispatcher, poller, repo, expected_count=20)

    terminal = repo.list_tasks_by_status(*TERMINAL_TASK_STATUSES)
    assert len(terminal) == 20
    # At least some variety — with default weights the mix should have succeeded + others
    statuses = {t.status for t in terminal}
    assert TaskStatus.SUCCEEDED in statuses


# ---------------------------------------------------------------------------
# 4. Retry → dead-letter
# ---------------------------------------------------------------------------

def test_retry_exhaustion_produces_dead_letter(repo):
    """FAILED 100%, max_attempts=2: two attempts created, task ends DEAD_LETTER."""
    _, dispatcher, poller, injector = make_components(
        repo, seed=10,
        outcome_weights={SessionState.FAILED: 1.0},
    )

    task = injector.inject(make_task(max_attempts=2))
    run_to_completion(dispatcher, poller, repo, expected_count=1)

    final = repo.get_task(task.id)
    assert final.status == TaskStatus.DEAD_LETTER
    assert final.attempt_count == 2

    attempts = repo.list_attempts_for_task(task.id)
    assert len(attempts) == 2
    assert attempts[0].attempt_number == 1
    assert attempts[1].attempt_number == 2
    for a in attempts:
        assert a.status == SessionState.FAILED
        assert a.ended_at is not None
        assert a.result is not None
        assert a.result.failure_category is not None


def test_first_failure_sets_not_before_then_clears_on_dispatch(repo):
    """After a FAILED attempt not_before is set (backoff window).  It must be cleared
    once the task settles — exercising the task.not_before = None line in _apply_terminal.
    Removing that line would leave a stale not_before on the final task record."""
    _, dispatcher, poller, injector = make_components(
        repo, seed=11,
        forced_outcomes=[SessionState.FAILED, SessionState.SUCCEEDED],
    )

    task = injector.inject(make_task(max_attempts=2))

    # Phase 1: run until the first failure puts the task back in QUEUED with not_before set.
    dispatched = False
    failed_once = False
    for _ in range(200):
        now = _now()
        dispatcher.tick(now)
        poller.tick(now)
        t = repo.get_task(task.id)
        if t.status == TaskStatus.DISPATCHED:
            dispatched = True
        if dispatched and t.status == TaskStatus.QUEUED and t.not_before is not None:
            failed_once = True
            assert t.not_before > now  # backoff window is in the future
            break
        time.sleep(0.01)

    assert failed_once, "Task never entered QUEUED-with-not_before after first failure"

    # Phase 2: continue ticking past the retry delay.  The second attempt succeeds and
    # _apply_terminal must clear not_before.  This assertion goes red if that line is removed.
    run_to_completion(dispatcher, poller, repo, expected_count=1)

    final = repo.get_task(task.id)
    assert final.status == TaskStatus.SUCCEEDED
    assert final.attempt_count == 2                # retry genuinely happened
    assert final.not_before is None                # cleared by _apply_terminal; fails if removed
    assert len(repo.list_attempts_for_task(task.id)) == 2


# ---------------------------------------------------------------------------
# 5. Concurrency cap
# ---------------------------------------------------------------------------

def test_concurrency_cap_never_exceeded(repo):
    """Active-attempt count never exceeds max_concurrency across all ticks."""
    cap = 3
    config = OrchestratorConfig(
        max_concurrency=cap,
        session_timeout=timedelta(seconds=5),
        blocked_timeout=timedelta(milliseconds=200),
        retry_delay=timedelta(milliseconds=100),
    )
    _, dispatcher, poller, injector = make_components(repo, seed=20, config=config)

    for i in range(10):
        injector.inject(make_task(i))

    max_observed = 0
    for _ in range(500):
        now = _now()
        dispatcher.tick(now)
        active = len(repo.list_active_attempts())
        max_observed = max(max_observed, active)
        poller.tick(now)
        if len(repo.list_tasks_by_status(*TERMINAL_TASK_STATUSES)) == 10:
            break
        time.sleep(0.02)

    assert max_observed <= cap, f"Concurrency cap {cap} exceeded: observed {max_observed}"


# ---------------------------------------------------------------------------
# 6. Idempotent injection
# ---------------------------------------------------------------------------

def test_duplicate_events_produce_single_task(repo):
    """Injecting the same event twice produces exactly one task and one session attempt."""
    _, dispatcher, poller, injector = make_components(
        repo, seed=30, outcome_weights={SessionState.SUCCEEDED: 1.0}
    )

    task = make_task()
    first = injector.inject(task)
    second = injector.inject(make_task())  # same idempotency_key, new object

    assert first.id == second.id
    assert len(repo.list_tasks_by_status(TaskStatus.QUEUED)) == 1

    run_to_completion(dispatcher, poller, repo, expected_count=1)
    assert len(repo.list_tasks_by_status(*TERMINAL_TASK_STATUSES)) == 1


# ---------------------------------------------------------------------------
# 7. Failure taxonomy survives full loop
# ---------------------------------------------------------------------------

def test_failure_category_persists_through_full_loop(repo):
    """Every FAILED attempt's failure_category is non-None in the DB after poller writes it."""
    _, dispatcher, poller, injector = make_components(
        repo, seed=40,
        outcome_weights={SessionState.FAILED: 1.0},
    )

    for i in range(5):
        injector.inject(make_task(i, max_attempts=1))

    run_to_completion(dispatcher, poller, repo, expected_count=5)

    dead = repo.list_tasks_by_status(TaskStatus.DEAD_LETTER)
    assert len(dead) == 5

    for task in dead:
        attempts = repo.list_attempts_for_task(task.id)
        assert len(attempts) == 1
        assert attempts[0].result is not None
        assert attempts[0].result.failure_category is not None
        assert isinstance(attempts[0].result.failure_category, FailureCategory)


def test_failure_category_covers_all_values_across_batch(repo):
    """Over 50 FAILED sessions all non-timeout FailureCategory values appear in the DB.
    FailureCategory.TIMED_OUT is stamped by the poller on cancel, not by the FAILED path."""
    _, dispatcher, poller, injector = make_components(
        repo, seed=41,
        outcome_weights={SessionState.FAILED: 1.0},
    )

    for i in range(50):
        injector.inject(make_task(i, max_attempts=1))

    run_to_completion(dispatcher, poller, repo, expected_count=50, max_ticks=1000)

    all_categories: set[FailureCategory] = set()
    for task in repo.list_tasks_by_status(TaskStatus.DEAD_LETTER):
        for a in repo.list_attempts_for_task(task.id):
            if a.result and a.result.failure_category:
                all_categories.add(a.result.failure_category)

    # MockAgentClient emits exactly these four categories; TIMED_OUT is stamped
    # by the poller, and AGENT_STUCK/AGENT_ERROR are OpenHands-adapter-specific.
    mock_categories = {
        FailureCategory.TEST_FAILURE,
        FailureCategory.DEPENDENCY_CONFLICT,
        FailureCategory.NEEDS_ARCHITECTURAL_DECISION,
        FailureCategory.MERGE_CONFLICT,
    }
    assert all_categories == mock_categories, (
        f"Missing categories: {mock_categories - all_categories}"
    )


# ---------------------------------------------------------------------------
# 8. Timed-out session records non-zero cost
# ---------------------------------------------------------------------------

def test_timed_out_session_records_nonzero_cost(repo):
    """A session killed by session_timeout has cost_units > 0 in the DB."""
    tight_config = OrchestratorConfig(
        max_concurrency=5,
        session_timeout=timedelta(milliseconds=1),   # fires immediately
        blocked_timeout=timedelta(hours=1),
        retry_delay=timedelta(milliseconds=100),
    )
    # Long sessions so they don't resolve naturally before timeout
    client = MockAgentClient(seed=50, min_duration_s=5.0, max_duration_s=10.0,
                             outcome_weights={SessionState.SUCCEEDED: 1.0})
    dispatcher = Dispatcher(agent_client=client, repo=repo, config=tight_config)
    poller = Poller(agent_client=client, repo=repo, config=tight_config)

    task = make_task(max_attempts=1)
    repo.insert_task(task)

    start = _now()
    dispatcher.tick(start)
    sid = repo.list_active_attempts()[0].session_id

    # Sleep briefly so real elapsed time is non-trivial for prorate calc
    time.sleep(0.02)

    # Tick with now = start + 1s — well past the 1ms session_timeout
    poller.tick(start + timedelta(seconds=1))

    final = repo.get_task(task.id)
    assert final.status == TaskStatus.DEAD_LETTER  # max_attempts=1, no retry

    attempt = repo.get_attempt_by_session_id(sid)
    assert attempt.result is not None, "Timed-out attempt must have a result for cost tracking"
    assert attempt.result.cost_units > 0, (
        f"Expected non-zero cost for timed-out session, got {attempt.result.cost_units}"
    )


# ---------------------------------------------------------------------------
# 9. BLOCKED timeout → dead-letter
# ---------------------------------------------------------------------------

def test_blocked_timeout_produces_dead_letter(repo):
    """A session stuck BLOCKED past blocked_timeout is cancelled and dead-lettered."""
    _, dispatcher, poller, injector = make_components(
        repo, seed=60,
        outcome_weights={SessionState.BLOCKED: 1.0},
    )

    task = injector.inject(make_task(max_attempts=1))
    run_to_completion(dispatcher, poller, repo, expected_count=1)

    final = repo.get_task(task.id)
    assert final.status == TaskStatus.DEAD_LETTER

    attempts = repo.list_attempts_for_task(task.id)
    assert len(attempts) == 1
    assert attempts[0].status == SessionState.TIMED_OUT
    assert attempts[0].result is not None
    assert attempts[0].result.cost_units > 0  # prorated cost captured


def test_blocked_timeout_retries_until_dead_letter(repo):
    """BLOCKED 100%, max_attempts=2: both attempts time out, task dead-letters."""
    _, dispatcher, poller, injector = make_components(
        repo, seed=61,
        outcome_weights={SessionState.BLOCKED: 1.0},
    )

    task = injector.inject(make_task(max_attempts=2))
    run_to_completion(dispatcher, poller, repo, expected_count=1)

    final = repo.get_task(task.id)
    assert final.status == TaskStatus.DEAD_LETTER
    assert final.attempt_count == 2

    attempts = repo.list_attempts_for_task(task.id)
    assert len(attempts) == 2
    for a in attempts:
        assert a.status == SessionState.TIMED_OUT


# ---------------------------------------------------------------------------
# 10. Golden retry path: FAILED → retry → SUCCEEDED
# ---------------------------------------------------------------------------

def test_failed_once_then_retry_succeeds(repo):
    """Attempt 1 fails, task is requeued, attempt 2 succeeds.

    Uses forced_outcomes to script the exact sequence without relying on seed
    luck. Proves that retries can save a task, not just delay dead-lettering.
    """
    _, dispatcher, poller, injector = make_components(
        repo, seed=70,
        forced_outcomes=[SessionState.FAILED, SessionState.SUCCEEDED],
    )

    task = injector.inject(make_task(max_attempts=2))
    run_to_completion(dispatcher, poller, repo, expected_count=1)

    final = repo.get_task(task.id)
    assert final.status == TaskStatus.SUCCEEDED
    assert final.attempt_count == 2
    assert final.not_before is None  # cleared after successful dispatch

    attempts = repo.list_attempts_for_task(task.id)
    assert len(attempts) == 2
    assert attempts[0].attempt_number == 1
    assert attempts[0].status == SessionState.FAILED
    assert attempts[0].result is not None
    assert attempts[0].result.failure_category is not None  # cause recorded

    assert attempts[1].attempt_number == 2
    assert attempts[1].status == SessionState.SUCCEEDED
    assert attempts[1].result is not None
    assert attempts[1].result.pr_url is not None            # PR created on recovery
