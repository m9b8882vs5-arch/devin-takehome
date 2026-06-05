"""
Unit tests for MetricsService.

Each test constructs an exact DB state and asserts the computed metric value.
The in-memory Repository is initialised fresh per test so there is no bleed
between fixtures.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import pytest

from agent_orchestrator.domain.types import (
    AgentResult,
    FailureCategory,
    SessionAttempt,
    SessionState,
    Task,
    TaskStatus,
)
from agent_orchestrator.metrics.service import (
    MetricsService,
    TaskStatusCounts,
    ThroughputMetrics,
    OutcomeBreakdown,
    FailureCategoryCount,
    RetryEffectivenessMetrics,
    CostSummary,
    CycleTimeMetrics,
)
from agent_orchestrator.persistence.repository import Repository


# ── helpers ───────────────────────────────────────────────────────────────

UTC = timezone.utc
BASE = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)


def _repo() -> Repository:
    r = Repository(":memory:")
    r.initialize()
    return r


def _task(key: str, status: TaskStatus, created_at=BASE, updated_at=BASE,
          attempt_count: int = 1) -> Task:
    t = Task(
        idempotency_key=key,
        repo="owner/repo",
        issue_id=key,
        issue_type="fix",
        title=key,
        description="",
        status=status,
        created_at=created_at,
        updated_at=updated_at,
        attempt_count=attempt_count,
    )
    return t


def _attempt(
    task: Task,
    session_id: str,
    status: SessionState,
    attempt_number: int = 1,
    cost: Optional[float] = 0.0,
    pr_url: str | None = None,
    failure_category: FailureCategory | None = None,
    ended_at: datetime | None = None,
) -> SessionAttempt:
    # result (and cost within it) only applies to terminal states.
    # cost=None means pending settlement (Devin nightly billing); result_cost_units
    # will be NULL in the DB while attempt_cost_units stays 0.0 (NOT NULL column).
    result = None
    if status in (SessionState.SUCCEEDED, SessionState.NEEDS_REVIEW,
                  SessionState.FAILED, SessionState.TIMED_OUT):
        result = AgentResult(
            summary="done",
            files_touched=[],
            cost_units=cost,  # None → result_cost_units = NULL
            pr_url=pr_url,
            failure_category=failure_category,
        )
    a = SessionAttempt(
        task_id=task.id,
        session_id=session_id,
        attempt_number=attempt_number,
        status=status,
        started_at=BASE,
        updated_at=BASE,
        ended_at=ended_at or (BASE if status in (
            SessionState.SUCCEEDED, SessionState.FAILED,
            SessionState.TIMED_OUT, SessionState.NEEDS_REVIEW,
        ) else None),
        result=result,
        cost_units=cost if cost is not None else 0.0,  # attempt_cost_units is NOT NULL
    )
    return a


# ── Group A: Liveness ─────────────────────────────────────────────────────

def test_task_counts_empty_db():
    repo = _repo()
    svc = MetricsService(repo)
    counts = svc.task_counts_by_status()
    assert counts == TaskStatusCounts(
        queued=0, dispatched=0, blocked=0,
        needs_review=0, succeeded=0, dead_letter=0,
    )
    assert counts.total == 0


def test_task_counts_mixed():
    repo = _repo()
    for key, status in [
        ("q1", TaskStatus.QUEUED),
        ("q2", TaskStatus.QUEUED),
        ("d1", TaskStatus.DISPATCHED),
        ("s1", TaskStatus.SUCCEEDED),
        ("s2", TaskStatus.SUCCEEDED),
        ("s3", TaskStatus.SUCCEEDED),
        ("dl", TaskStatus.DEAD_LETTER),
    ]:
        repo.insert_task(_task(key, status))
    svc = MetricsService(repo)
    counts = svc.task_counts_by_status()
    assert counts.queued == 2
    assert counts.dispatched == 1
    assert counts.succeeded == 3
    assert counts.dead_letter == 1
    assert counts.total == 7


def test_in_flight_count():
    repo = _repo()
    t1 = _task("t1", TaskStatus.DISPATCHED)
    t2 = _task("t2", TaskStatus.BLOCKED)
    t3 = _task("t3", TaskStatus.SUCCEEDED)
    for t in (t1, t2, t3):
        repo.insert_task(t)
    repo.insert_attempt(_attempt(t1, "s1", SessionState.RUNNING))
    repo.insert_attempt(_attempt(t2, "s2", SessionState.BLOCKED))
    repo.insert_attempt(_attempt(t3, "s3", SessionState.SUCCEEDED, pr_url="http://pr/1"))
    svc = MetricsService(repo)
    assert svc.in_flight_count() == 2


def test_aggregate_throughput_filters_by_since_window():
    # Tests filtering logic directly on the repository aggregate — MetricsService.throughput()
    # delegates to this with `since = now - window`, which is time-dependent and can't be
    # pinned with a fixed BASE constant without injecting a clock.
    repo = _repo()
    recent = BASE + timedelta(minutes=30)
    old    = BASE - timedelta(hours=2)

    t_new = _task("new", TaskStatus.SUCCEEDED, updated_at=recent)
    t_old = _task("old", TaskStatus.SUCCEEDED, updated_at=old)
    repo.insert_task(t_new)
    repo.insert_task(t_old)

    a_new = _attempt(t_new, "s-new", SessionState.SUCCEEDED,
                     pr_url="http://pr/new", ended_at=recent)
    a_old = _attempt(t_old, "s-old", SessionState.SUCCEEDED,
                     pr_url="http://pr/old", ended_at=old)
    repo.insert_attempt(a_new)
    repo.insert_attempt(a_old)

    since = recent - timedelta(hours=1)
    tasks_c, prs_c = repo.aggregate_throughput(since)
    assert tasks_c == 1
    assert prs_c == 1


def test_throughput_service_path_uses_injected_now():
    """MetricsService.throughput() correctly passes (now - window) to aggregate_throughput."""
    repo = _repo()
    pinned_now = BASE + timedelta(hours=2)
    window = timedelta(hours=1)

    t_in  = _task("in",  TaskStatus.SUCCEEDED, updated_at=BASE + timedelta(minutes=90))
    t_out = _task("out", TaskStatus.SUCCEEDED, updated_at=BASE + timedelta(minutes=30))
    repo.insert_task(t_in)
    repo.insert_task(t_out)

    a_in  = _attempt(t_in,  "s-in",  SessionState.SUCCEEDED,
                     pr_url="http://pr/in",  ended_at=BASE + timedelta(minutes=90))
    a_out = _attempt(t_out, "s-out", SessionState.SUCCEEDED,
                     pr_url="http://pr/out", ended_at=BASE + timedelta(minutes=30))
    repo.insert_attempt(a_in)
    repo.insert_attempt(a_out)

    svc = MetricsService(repo)
    result = svc.throughput(window, _now=pinned_now)  # since = BASE+2h - 1h = BASE+1h
    assert result.tasks_completed == 1   # t_in updated_at=BASE+90m > BASE+1h
    assert result.prs_produced    == 1
    assert result.window_seconds  == 3600.0


# ── Group B: Quality ──────────────────────────────────────────────────────

def test_outcome_breakdown_three_buckets():
    repo = _repo()
    for key, status in [
        ("s1", TaskStatus.SUCCEEDED),
        ("s2", TaskStatus.SUCCEEDED),
        ("nr", TaskStatus.NEEDS_REVIEW),
        ("dl", TaskStatus.DEAD_LETTER),
    ]:
        repo.insert_task(_task(key, status))
    svc = MetricsService(repo)
    ob = svc.outcome_breakdown()
    assert ob == OutcomeBreakdown(succeeded=2, needs_review=1, dead_letter=1)
    assert ob.total_terminal == 4


def test_outcome_breakdown_needs_review_not_collapsed():
    """NEEDS_REVIEW must be its own bucket — not merged into succeeded or failed."""
    repo = _repo()
    repo.insert_task(_task("nr", TaskStatus.NEEDS_REVIEW))
    svc = MetricsService(repo)
    ob = svc.outcome_breakdown()
    assert ob.needs_review == 1
    assert ob.succeeded == 0
    assert ob.dead_letter == 0


def test_failure_taxonomy_counts_by_category():
    repo = _repo()
    t = _task("t", TaskStatus.DEAD_LETTER)
    repo.insert_task(t)
    # Two FAILED with TEST_FAILURE, one FAILED with DEPENDENCY_CONFLICT,
    # one TIMED_OUT with TIMED_OUT category (the actual production path)
    for i, (state, fc) in enumerate([
        (SessionState.FAILED,    FailureCategory.TEST_FAILURE),
        (SessionState.FAILED,    FailureCategory.TEST_FAILURE),
        (SessionState.FAILED,    FailureCategory.DEPENDENCY_CONFLICT),
        (SessionState.TIMED_OUT, FailureCategory.TIMED_OUT),
    ]):
        repo.insert_attempt(_attempt(t, f"s{i}", state, failure_category=fc))
    svc = MetricsService(repo)
    taxonomy = {fc.category: fc.count for fc in svc.failure_taxonomy()}
    assert taxonomy[FailureCategory.TEST_FAILURE.value] == 2
    assert taxonomy[FailureCategory.DEPENDENCY_CONFLICT.value] == 1
    assert taxonomy[FailureCategory.TIMED_OUT.value] == 1


def test_failure_taxonomy_timed_out_is_own_bucket():
    """TIMED_OUT must appear as its own named bucket, not as None."""
    repo = _repo()
    t = _task("t", TaskStatus.DEAD_LETTER)
    repo.insert_task(t)
    repo.insert_attempt(
        _attempt(t, "s1", SessionState.TIMED_OUT, failure_category=FailureCategory.TIMED_OUT)
    )
    svc = MetricsService(repo)
    taxonomy = {fc.category: fc.count for fc in svc.failure_taxonomy()}
    assert taxonomy.get(None, 0) == 0, "TIMED_OUT must not land in the None bucket"
    assert taxonomy[FailureCategory.TIMED_OUT.value] == 1


def test_retry_effectiveness_first_try():
    repo = _repo()
    t = _task("t", TaskStatus.SUCCEEDED, attempt_count=1)
    repo.insert_task(t)
    repo.insert_attempt(_attempt(t, "s1", SessionState.SUCCEEDED, attempt_number=1, pr_url="u"))
    svc = MetricsService(repo)
    rm = svc.retry_effectiveness()
    assert rm == RetryEffectivenessMetrics(first_attempt_successes=1, retry_successes=0)


def test_retry_effectiveness_after_retry():
    repo = _repo()
    t = _task("t", TaskStatus.SUCCEEDED, attempt_count=2)
    repo.insert_task(t)
    repo.insert_attempt(_attempt(t, "s1", SessionState.FAILED, attempt_number=1,
                                 failure_category=FailureCategory.TEST_FAILURE))
    repo.insert_attempt(_attempt(t, "s2", SessionState.SUCCEEDED, attempt_number=2, pr_url="u"))
    svc = MetricsService(repo)
    rm = svc.retry_effectiveness()
    assert rm == RetryEffectivenessMetrics(first_attempt_successes=0, retry_successes=1)


def test_retry_effectiveness_mixed():
    repo = _repo()
    t1 = _task("t1", TaskStatus.SUCCEEDED)
    repo.insert_task(t1)
    repo.insert_attempt(_attempt(t1, "s1", SessionState.SUCCEEDED, attempt_number=1, pr_url="u1"))
    t2 = _task("t2", TaskStatus.SUCCEEDED, attempt_count=2)
    repo.insert_task(t2)
    repo.insert_attempt(_attempt(t2, "s2", SessionState.FAILED, attempt_number=1,
                                 failure_category=FailureCategory.MERGE_CONFLICT))
    repo.insert_attempt(_attempt(t2, "s3", SessionState.SUCCEEDED, attempt_number=2, pr_url="u2"))
    svc = MetricsService(repo)
    rm = svc.retry_effectiveness()
    assert rm.first_attempt_successes == 1
    assert rm.retry_successes == 1
    assert rm.total_succeeded == 2


# ── Group C: Unit economics ───────────────────────────────────────────────

def test_cost_summary_empty():
    repo = _repo()
    svc = MetricsService(repo)
    cs = svc.cost_summary()
    assert cs.total_cost_units == 0.0
    assert cs.settled_pr_count == 0
    assert cs.cost_per_pr is None


def test_cost_summary_accumulates_all_attempts():
    """Retried attempts each contribute cost — total is sum across all attempts."""
    repo = _repo()
    t = _task("t", TaskStatus.SUCCEEDED, attempt_count=2)
    repo.insert_task(t)
    repo.insert_attempt(_attempt(t, "s1", SessionState.FAILED, cost=100.0,
                                 failure_category=FailureCategory.TEST_FAILURE))
    repo.insert_attempt(_attempt(t, "s2", SessionState.SUCCEEDED, cost=80.0, pr_url="u"))
    svc = MetricsService(repo)
    cs = svc.cost_summary()
    assert cs.total_cost_units == 180.0
    assert cs.settled_pr_count == 1
    assert cs.cost_per_pr == pytest.approx(180.0)


def test_cost_per_pr_denominator_uses_attempt_pr_url():
    """cost_per_pr divides by PRs actually delivered (pr_url IS NOT NULL on
    SUCCEEDED attempt), not by tasks.status=SUCCEEDED."""
    repo = _repo()
    t = _task("no-pr", TaskStatus.SUCCEEDED)
    repo.insert_task(t)
    repo.insert_attempt(_attempt(t, "s1", SessionState.SUCCEEDED, cost=50.0, pr_url=None))
    svc = MetricsService(repo)
    cs = svc.cost_summary()
    assert cs.settled_pr_count == 0
    assert cs.cost_per_pr is None


def test_cycle_time_median():
    repo = _repo()
    t1 = _task("t1", TaskStatus.SUCCEEDED,
                created_at=BASE,
                updated_at=BASE + timedelta(minutes=10))
    t2 = _task("t2", TaskStatus.SUCCEEDED,
                created_at=BASE,
                updated_at=BASE + timedelta(minutes=20))
    t3 = _task("t3", TaskStatus.SUCCEEDED,
                created_at=BASE,
                updated_at=BASE + timedelta(minutes=30))
    for t in (t1, t2, t3):
        repo.insert_task(t)
    svc = MetricsService(repo)
    ct = svc.cycle_time()
    assert ct.sample_count == 3
    assert ct.median_seconds == pytest.approx(20 * 60)


def test_cycle_time_empty():
    repo = _repo()
    svc = MetricsService(repo)
    ct = svc.cycle_time()
    assert ct.median_seconds is None
    assert ct.sample_count == 0


def test_human_hours_saved_counts_succeeded_only():
    """NEEDS_REVIEW tasks do NOT count — review work is not yet delivered."""
    repo = _repo()
    repo.insert_task(_task("s1", TaskStatus.SUCCEEDED))
    repo.insert_task(_task("s2", TaskStatus.SUCCEEDED))
    repo.insert_task(_task("nr", TaskStatus.NEEDS_REVIEW))
    svc = MetricsService(repo, hours_per_pr=2.0)
    assert svc.human_hours_saved() == pytest.approx(4.0)


def test_snapshot_returns_all_groups():
    """snapshot() populates every field — verify none are missing/None unexpectedly."""
    repo = _repo()
    svc = MetricsService(repo)
    snap = svc.snapshot()
    assert snap.task_counts is not None
    assert snap.throughput is not None
    assert snap.outcome_breakdown is not None
    assert snap.failure_taxonomy == []
    assert snap.cycle_time.sample_count == 0
    assert snap.computed_at  # non-empty ISO string
    assert snap.in_flight_count == 0
    assert snap.retry_effectiveness == RetryEffectivenessMetrics(
        first_attempt_successes=0, retry_successes=0
    )
    assert snap.cost_summary.cost_per_pr is None
    assert snap.cost_summary.pending_cost_count == 0
    assert snap.human_hours_saved == 0.0


# ── Group C: Pending-cost semantics (Devin nightly billing) ──────────────────
#
# These tests verify that result_cost_units=NULL ("pending settlement") is
# treated differently from 0.0 ("verified zero cost") throughout the metrics
# pipeline.  Each assertion is designed to fail if None is silently coerced
# to 0.0 — the coercion would produce a different (wrong) numeric result.

def test_cost_settled_and_pending_mix():
    """Mix of settled (float) and pending (None) costs.

    Total must sum only settled values.
    Denominator (settled_pr_count) must exclude pending PRs.
    cost_per_pr = settled_total / settled_pr_count, not total / all_pr_count.
    pending_cost_count must reflect the pending sessions.

    If None is coerced to 0.0:
    - settled_pr_count would be 3 (all PRs), giving cost_per_pr = 5.0 ≠ 7.5.
    """
    repo = _repo()
    t1 = _task("t1", TaskStatus.SUCCEEDED)
    repo.insert_task(t1)
    repo.insert_attempt(_attempt(t1, "s1", SessionState.SUCCEEDED, cost=10.0, pr_url="u1"))

    t2 = _task("t2", TaskStatus.SUCCEEDED)
    repo.insert_task(t2)
    repo.insert_attempt(_attempt(t2, "s2", SessionState.SUCCEEDED, cost=5.0,  pr_url="u2"))

    t3 = _task("t3", TaskStatus.SUCCEEDED)
    repo.insert_task(t3)
    repo.insert_attempt(_attempt(t3, "s3", SessionState.SUCCEEDED, cost=None, pr_url="u3"))

    cs = MetricsService(repo).cost_summary()

    assert cs.total_cost_units   == pytest.approx(15.0)  # 10 + 5, not 10 + 5 + 0
    assert cs.delivered_pr_count == 3                    # all 3 PRs, regardless of settlement
    assert cs.settled_pr_count   == 2                    # settled PRs only, not 3
    assert cs.cost_per_pr        == pytest.approx(7.5)   # 15 / 2, not 15 / 3 = 5.0
    assert cs.pending_cost_count == 1


def test_cost_all_pending():
    """All sessions have pending (None) cost.

    cost_per_pr must be None — not 0.0.
    If None is coerced to 0: pr_count=3, cost_per_pr=0.0, pending_count=0 (all wrong).
    """
    repo = _repo()
    for i in range(3):
        t = _task(f"t{i}", TaskStatus.SUCCEEDED)
        repo.insert_task(t)
        repo.insert_attempt(_attempt(t, f"s{i}", SessionState.SUCCEEDED,
                                     cost=None, pr_url=f"u{i}"))

    cs = MetricsService(repo).cost_summary()

    assert cs.total_cost_units    == 0.0   # no settled data yet
    assert cs.settled_pr_count == 0     # zero settled PRs, not 3
    assert cs.cost_per_pr         is None  # not 0.0 — no meaningful per-PR figure
    assert cs.pending_cost_count  == 3


def test_cost_pending_count_includes_all_terminal_states():
    """pending_cost_count tracks any terminal session with NULL result_cost_units —
    not only SUCCEEDED ones.  A Devin session cancelled before opening a PR
    (TIMED_OUT) still has pending settlement and needs backfilling.
    """
    repo = _repo()
    t = _task("t", TaskStatus.DEAD_LETTER)
    repo.insert_task(t)
    repo.insert_attempt(_attempt(t, "s1", SessionState.TIMED_OUT, cost=None,
                                  failure_category=FailureCategory.TIMED_OUT))
    repo.insert_attempt(_attempt(t, "s2", SessionState.FAILED,    cost=None,
                                  failure_category=FailureCategory.TEST_FAILURE))

    cs = MetricsService(repo).cost_summary()

    assert cs.pending_cost_count == 2
    assert cs.total_cost_units   == 0.0


def test_delivered_pr_count_is_independent_of_cost_settlement():
    """SUCCEEDED attempts with pr_url but NULL cost must appear in delivered_pr_count.

    Live scenario: Devin produced pull/4 and pull/5, both with NULL cost
    (consumption API unavailable on this plan, nightly settlement pending).
    The dashboard was showing 0 PRs delivered because settled_pr_count was
    gated on result_cost_units IS NOT NULL — excluding all Devin PRs.

    delivered_pr_count = COUNT(SUCCEEDED + pr_url) regardless of cost settlement.
    settled_pr_count = settled denominator for cost_per_pr (may be 0).
    Must fail on current code (no delivered_pr_count field, settled_pr_count=0).
    """
    repo = _repo()
    for i in range(2):
        t = _task(f"t{i}", TaskStatus.SUCCEEDED)
        repo.insert_task(t)
        repo.insert_attempt(_attempt(
            t, f"s{i}", SessionState.SUCCEEDED,
            cost=None,
            pr_url=f"https://github.com/m9b8882vs5-arch/superset/pull/{i + 4}",
        ))

    cs = MetricsService(repo).cost_summary()

    assert cs.delivered_pr_count  == 2     # both PRs delivered — not 0
    assert cs.settled_pr_count == 0     # no settled cost — cost-per-PR denominator
    assert cs.cost_per_pr         is None  # no settled data, not 0.0
    assert cs.pending_cost_count  == 2     # both awaiting nightly settlement
