from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# TaskStatus — legal states for the Task entity
# ---------------------------------------------------------------------------
# QUEUED      task is waiting to be dispatched (also set when retrying)
# DISPATCHED  a SessionAttempt is live; the task itself is not "running"
# BLOCKED     active attempt is waiting for human input
# NEEDS_REVIEW terminal: agent finished but output needs human eye
# SUCCEEDED   terminal: done
# DEAD_LETTER terminal: exhausted all retries, or BLOCKED timeout exceeded
#
# Note: FAILED and TIMED_OUT are SessionState concepts, not TaskStatus ones.
# When a session fails or times out, the task moves to QUEUED (retry) or
# DEAD_LETTER (exhausted) — it never holds FAILED or TIMED_OUT itself.
#
# Known simplification: single-threaded execution assumed; no row-level
# locking needed to guard QUEUED → DISPATCHED transitions.
class TaskStatus(str, Enum):
    QUEUED       = "QUEUED"
    DISPATCHED   = "DISPATCHED"
    BLOCKED      = "BLOCKED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    SUCCEEDED    = "SUCCEEDED"
    DEAD_LETTER  = "DEAD_LETTER"


# ---------------------------------------------------------------------------
# SessionState — legal states for the SessionAttempt entity
# ---------------------------------------------------------------------------
# Mirrors the agent-side vocabulary; adapter normalises into these values.
# No QUEUED (attempts are created already running) or DEAD_LETTER (that is
# a task-level concept, not a single-session concept).
class SessionState(str, Enum):
    RUNNING      = "RUNNING"
    BLOCKED      = "BLOCKED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    SUCCEEDED    = "SUCCEEDED"
    FAILED       = "FAILED"
    TIMED_OUT    = "TIMED_OUT"


TERMINAL_TASK_STATUSES: frozenset[TaskStatus] = frozenset({
    TaskStatus.NEEDS_REVIEW,
    TaskStatus.SUCCEEDED,
    TaskStatus.DEAD_LETTER,
})

TERMINAL_SESSION_STATES: frozenset[SessionState] = frozenset({
    SessionState.NEEDS_REVIEW,
    SessionState.SUCCEEDED,
    SessionState.FAILED,
    SessionState.TIMED_OUT,
})


class FailureCategory(str, Enum):
    """Why an agent session failed. Data source for the failure-taxonomy metric."""
    TEST_FAILURE                  = "test_failure"
    DEPENDENCY_CONFLICT           = "dependency_conflict"
    NEEDS_ARCHITECTURAL_DECISION  = "needs_architectural_decision"
    MERGE_CONFLICT                = "merge_conflict"
    TIMED_OUT                     = "timeout"
    # OpenHands-specific categories (MockAgentClient never emits these)
    AGENT_STUCK                   = "agent_stuck"
    AGENT_ERROR                   = "agent_error"


@dataclass
class AgentResult:
    summary: str
    files_touched: list[str]
    # None means "pending settlement" (e.g. Devin, where cost is billed on a
    # nightly cycle and cannot be read at session completion time).
    # Distinct from 0.0 which means "verified zero cost".
    cost_units: Optional[float]
    pr_url: Optional[str] = None
    raw_output: Optional[str] = None
    # Populated for FAILED and TIMED_OUT outcomes; None for SUCCEEDED / NEEDS_REVIEW.
    failure_category: Optional[FailureCategory] = None


@dataclass
class SessionStatus:
    """Snapshot returned by AgentClient.get_session()."""
    status: SessionState
    result: Optional[AgentResult] = None  # populated only when terminal


@dataclass
class Task:
    idempotency_key: str       # e.g. "github:owner/repo:issue:42"
    repo: str
    issue_id: str
    issue_type: str
    title: str
    description: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: TaskStatus = TaskStatus.QUEUED
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)
    # Dispatcher skips tasks where not_before > now (retry backoff after a failed/timed-out attempt).
    not_before: Optional[datetime] = None
    max_attempts: int = 3
    attempt_count: int = 0


@dataclass
class SessionAttempt:
    task_id: str
    session_id: str       # opaque identifier returned by AgentClient.create_session()
    attempt_number: int   # 1-based; mirrors task.attempt_count at dispatch time
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: SessionState = SessionState.RUNNING
    started_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)
    ended_at: Optional[datetime] = None
    result: Optional[AgentResult] = None
    cost_units: float = 0.0
