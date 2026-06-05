from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from agent_orchestrator.domain.types import (
    SessionState,
    TaskStatus,
)
from agent_orchestrator.persistence.repository import Repository


# ── Group A: Liveness ─────────────────────────────────────────────────────

@dataclass
class TaskStatusCounts:
    queued:       int
    dispatched:   int
    blocked:      int
    needs_review: int
    succeeded:    int
    dead_letter:  int

    @property
    def total(self) -> int:
        return (
            self.queued + self.dispatched + self.blocked
            + self.needs_review + self.succeeded + self.dead_letter
        )


@dataclass
class ThroughputMetrics:
    window_seconds:  float
    tasks_completed: int
    prs_produced:    int


# ── Group B: Quality ──────────────────────────────────────────────────────

@dataclass
class OutcomeBreakdown:
    succeeded:    int
    needs_review: int
    dead_letter:  int

    @property
    def total_terminal(self) -> int:
        return self.succeeded + self.needs_review + self.dead_letter


@dataclass
class FailureCategoryCount:
    category: Optional[str]   # None = uncategorised (should not occur post-fix)
    count:    int


@dataclass
class RetryEffectivenessMetrics:
    first_attempt_successes: int
    retry_successes:         int

    @property
    def total_succeeded(self) -> int:
        return self.first_attempt_successes + self.retry_successes


# ── Group C: Unit economics ───────────────────────────────────────────────

@dataclass
class CostSummary:
    total_cost_units:    float          # sum of settled result_cost_units; excludes pending
    delivered_pr_count:  int            # ALL SUCCEEDED attempts with pr_url (cost-settlement-agnostic)
    settled_pr_count:    int            # PRs with settled cost (denominator for cost_per_pr only)
    cost_per_pr:         Optional[float]  # None when no settled PRs exist
    pending_cost_count:  int            # terminal sessions where cost is not yet settled
    # Reserved for future per-outcome cost split without a signature change:
    # cost_by_outcome: Optional[dict[str, float]] = None


@dataclass
class CycleTimeMetrics:
    median_seconds: Optional[float]   # None when no terminal tasks exist
    sample_count:   int
    # Reserved for future outcome-level split:
    # succeeded_median: Optional[float] = None
    # failed_median:    Optional[float] = None


# ── Composite snapshot ────────────────────────────────────────────────────

@dataclass
class DashboardSnapshot:
    task_counts:         TaskStatusCounts
    in_flight_count:     int
    throughput:          ThroughputMetrics
    outcome_breakdown:   OutcomeBreakdown
    failure_taxonomy:    list[FailureCategoryCount]
    retry_effectiveness: RetryEffectivenessMetrics
    cost_summary:        CostSummary
    cycle_time:          CycleTimeMetrics
    human_hours_saved:   float
    computed_at:         str           # ISO-8601 UTC


# ── Service ───────────────────────────────────────────────────────────────

class MetricsService:
    """Reads from Repository.aggregate_* and returns plain dataclasses.

    Knows nothing about HTTP, HTML, or rendering — the dashboard is one
    consumer; a CLI printer or Slack digest could be others.
    """

    def __init__(self, repo: Repository, hours_per_pr: float = 2.0) -> None:
        self._repo = repo
        self._hours_per_pr = hours_per_pr

    # ── Group A ──────────────────────────────────────────────────────────

    def task_counts_by_status(self) -> TaskStatusCounts:
        counts = self._repo.aggregate_task_status_counts()
        return TaskStatusCounts(
            queued       = counts.get(TaskStatus.QUEUED.value,       0),
            dispatched   = counts.get(TaskStatus.DISPATCHED.value,   0),
            blocked      = counts.get(TaskStatus.BLOCKED.value,      0),
            needs_review = counts.get(TaskStatus.NEEDS_REVIEW.value, 0),
            succeeded    = counts.get(TaskStatus.SUCCEEDED.value,    0),
            dead_letter  = counts.get(TaskStatus.DEAD_LETTER.value,  0),
        )

    def in_flight_count(self) -> int:
        return self._repo.aggregate_in_flight_count()

    def throughput(
        self, window: timedelta, _now: Optional[datetime] = None
    ) -> ThroughputMetrics:
        now = _now or datetime.now(timezone.utc)
        since = now - window
        tasks_completed, prs_produced = self._repo.aggregate_throughput(since)
        return ThroughputMetrics(
            window_seconds  = window.total_seconds(),
            tasks_completed = tasks_completed,
            prs_produced    = prs_produced,
        )

    # ── Group B ──────────────────────────────────────────────────────────

    def outcome_breakdown(self) -> OutcomeBreakdown:
        counts = self._repo.aggregate_outcome_breakdown()
        return OutcomeBreakdown(
            succeeded    = counts.get(TaskStatus.SUCCEEDED.value,    0),
            needs_review = counts.get(TaskStatus.NEEDS_REVIEW.value, 0),
            dead_letter  = counts.get(TaskStatus.DEAD_LETTER.value,  0),
        )

    def failure_taxonomy(self) -> list[FailureCategoryCount]:
        rows = self._repo.aggregate_failure_taxonomy()
        return [FailureCategoryCount(category=cat, count=cnt) for cat, cnt in rows]

    def retry_effectiveness(self) -> RetryEffectivenessMetrics:
        first_try, after_retry = self._repo.aggregate_retry_effectiveness()
        return RetryEffectivenessMetrics(
            first_attempt_successes = first_try,
            retry_successes         = after_retry,
        )

    # ── Group C ──────────────────────────────────────────────────────────

    def cost_summary(self) -> CostSummary:
        total, delivered, settled, pending = self._repo.aggregate_cost_totals()
        return CostSummary(
            total_cost_units   = total,
            delivered_pr_count = delivered,
            settled_pr_count   = settled,
            cost_per_pr        = (total / settled) if settled > 0 else None,
            pending_cost_count = pending,
        )

    def cycle_time(self) -> CycleTimeMetrics:
        seconds_list = self._repo.aggregate_terminal_cycle_times()
        if not seconds_list:
            return CycleTimeMetrics(median_seconds=None, sample_count=0)
        return CycleTimeMetrics(
            median_seconds = statistics.median(seconds_list),
            sample_count   = len(seconds_list),
        )

    def human_hours_saved(self) -> float:
        """Successful PRs × hours_per_pr.

        Assumption: counts SUCCEEDED only, not NEEDS_REVIEW — review work is
        not yet delivered, so including it would overstate saved hours.
        """
        breakdown = self.outcome_breakdown()
        return breakdown.succeeded * self._hours_per_pr

    # ── Composite ────────────────────────────────────────────────────────

    def snapshot(self, window: timedelta = timedelta(hours=1)) -> DashboardSnapshot:
        ob = self.outcome_breakdown()
        return DashboardSnapshot(
            task_counts         = self.task_counts_by_status(),
            in_flight_count     = self.in_flight_count(),
            throughput          = self.throughput(window),
            outcome_breakdown   = ob,
            failure_taxonomy    = self.failure_taxonomy(),
            retry_effectiveness = self.retry_effectiveness(),
            cost_summary        = self.cost_summary(),
            cycle_time          = self.cycle_time(),
            human_hours_saved   = ob.succeeded * self._hours_per_pr,
            computed_at         = datetime.now(timezone.utc).isoformat(),
        )
