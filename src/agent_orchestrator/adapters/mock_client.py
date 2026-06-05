from __future__ import annotations

import random
import time
import uuid
from dataclasses import dataclass, field
from typing import ClassVar, Optional

from agent_orchestrator.domain.agent_client import AgentClient
from agent_orchestrator.domain.types import (
    AgentResult,
    FailureCategory,
    SessionState,
    SessionStatus,
    Task,
    TERMINAL_SESSION_STATES,
)

# States that are stable once entered: get_session returns them as-is without
# re-running any transition logic.
# Derived from TERMINAL_SESSION_STATES so new terminal states are picked up
# automatically.  BLOCKED is stable but intentionally non-terminal: it only
# advances via send_message (→ RUNNING) or the poller's timeout gate
# (→ cancel_session).  The difference from TERMINAL_SESSION_STATES is exactly
# one element.
_STABLE_STATES: frozenset[SessionState] = TERMINAL_SESSION_STATES | {SessionState.BLOCKED}


@dataclass
class _MockSession:
    session_id: str
    task_id: str
    resolves_at: float          # time.monotonic() deadline
    outcome: SessionState       # pre-determined terminal state (set at create time)
    task: Task                  # kept for result generation at resolve time
    created_at: float = field(default_factory=time.monotonic)
    current_state: SessionState = SessionState.RUNNING
    result: Optional[AgentResult] = None
    cancelled: bool = False
    cancelled_cost_units: float = 0.0  # prorated on cancel; 0 until cancel_session called


@dataclass
class MockAgentClient(AgentClient):
    """
    Simulates an async, long-running, sometimes-failing agent.

    Outcomes are drawn from a configurable, seedable probability distribution
    so the orchestration logic is exercised against realistic failure modes.
    Session durations vary so concurrent sessions finish in different orders.

    Outcome weights (approximate defaults):
        SUCCEEDED    70 %
        NEEDS_REVIEW 15 %
        FAILED       10 %
        BLOCKED       5 %

    Failure categories (when outcome is FAILED):
        TEST_FAILURE                 40 %
        DEPENDENCY_CONFLICT          30 %
        NEEDS_ARCHITECTURAL_DECISION 20 %
        MERGE_CONFLICT               10 %

    Known simplifications:
    - cost_units assigned once at resolution time, not accumulated incrementally.
    - Session duration is configurable for demo pacing (min/max_duration_s).
    - files_touched on failure paths may be empty or partial (realistic).
    """

    # Upper bound of the cost_units range used in _make_result.
    # Also used in cancel_session to prorate cost — kept here so the two
    # sites can't drift independently. ClassVar excludes it from the
    # dataclass-generated __init__ so callers can't accidentally pass it.
    _MAX_COST_UNITS: ClassVar[float] = 5.0

    seed: Optional[int] = None
    min_duration_s: float = 0.05
    max_duration_s: float = 0.30
    outcome_weights: dict[SessionState, float] = field(default_factory=lambda: {
        SessionState.SUCCEEDED:    0.70,
        SessionState.NEEDS_REVIEW: 0.15,
        SessionState.FAILED:       0.10,
        SessionState.BLOCKED:      0.05,
    })
    failure_category_weights: dict[FailureCategory, float] = field(default_factory=lambda: {
        FailureCategory.TEST_FAILURE:                 0.40,
        FailureCategory.DEPENDENCY_CONFLICT:          0.30,
        FailureCategory.NEEDS_ARCHITECTURAL_DECISION: 0.20,
        FailureCategory.MERGE_CONFLICT:               0.10,
    })
    # Optional ordered list of outcomes dispensed in sequence (first session gets
    # index 0, second gets index 1, etc.). Falls back to outcome_weights once
    # exhausted. Useful for scripting exact retry scenarios in tests.
    forced_outcomes: Optional[list[SessionState]] = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._sessions: dict[str, _MockSession] = {}
        self._forced_outcome_index: int = 0

    # ------------------------------------------------------------------
    # AgentClient interface
    # ------------------------------------------------------------------

    def create_session(self, task: Task) -> str:
        session_id = str(uuid.uuid4())
        duration = self._rng.uniform(self.min_duration_s, self.max_duration_s)
        outcome = self._draw_outcome()

        self._sessions[session_id] = _MockSession(
            session_id=session_id,
            task_id=task.id,
            task=task,
            resolves_at=time.monotonic() + duration,
            outcome=outcome,
        )
        return session_id

    def get_session(self, session_id: str) -> SessionStatus:
        session = self._get_or_raise(session_id)

        if session.cancelled:
            # Return a result with prorated cost so the poller can record it.
            # Without this, timed-out sessions (often the most expensive) record 0 cost
            # and systematically understate unit economics.
            result = AgentResult(
                summary="Session cancelled due to timeout",
                files_touched=[],
                cost_units=session.cancelled_cost_units,
            )
            return SessionStatus(status=SessionState.TIMED_OUT, result=result)

        # Stable states: return as-is without re-running transition logic.
        # BLOCKED is stable here — it only moves via send_message or cancel_session.
        if session.current_state in _STABLE_STATES:
            return SessionStatus(status=session.current_state, result=session.result)

        if time.monotonic() >= session.resolves_at:
            session.current_state = session.outcome
            if session.current_state != SessionState.BLOCKED:
                session.result = self._make_result(session.task, session.current_state)
            return SessionStatus(status=session.current_state, result=session.result)

        return SessionStatus(status=session.current_state)

    def send_message(self, session_id: str, text: str) -> None:
        """Flip a BLOCKED session's pending outcome to SUCCEEDED and re-enter RUNNING.
        Result is generated at actual resolve time, not here."""
        session = self._get_or_raise(session_id)
        if session.current_state == SessionState.BLOCKED:
            session.outcome = SessionState.SUCCEEDED
            session.current_state = SessionState.RUNNING
            session.resolves_at = time.monotonic() + self._rng.uniform(
                self.min_duration_s, self.max_duration_s
            )

    def list_sessions(self) -> list[str]:
        return list(self._sessions.keys())

    def cancel_session(self, session_id: str) -> None:
        session = self._get_or_raise(session_id)
        # Prorate cost by elapsed fraction of expected duration (capped at 1.0).
        # Uses _MAX_COST_UNITS so this stays consistent with _make_result.
        elapsed = time.monotonic() - session.created_at
        expected = session.resolves_at - session.created_at
        fraction = min(elapsed / expected, 1.0) if expected > 0 else 1.0
        session.cancelled_cost_units = round(fraction * self._MAX_COST_UNITS, 3)
        session.cancelled = True
        session.current_state = SessionState.TIMED_OUT

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_or_raise(self, session_id: str) -> _MockSession:
        try:
            return self._sessions[session_id]
        except KeyError:
            raise ValueError(f"Unknown session_id: {session_id!r}")

    def _draw_outcome(self) -> SessionState:
        if self.forced_outcomes is not None:
            idx = self._forced_outcome_index
            self._forced_outcome_index += 1
            if idx < len(self.forced_outcomes):
                return self.forced_outcomes[idx]
        states = list(self.outcome_weights.keys())
        weights = [self.outcome_weights[s] for s in states]
        return self._rng.choices(states, weights=weights, k=1)[0]

    def _draw_failure_category(self) -> FailureCategory:
        categories = list(self.failure_category_weights.keys())
        weights = [self.failure_category_weights[c] for c in categories]
        return self._rng.choices(categories, weights=weights, k=1)[0]

    def _make_result(self, task: Task, outcome: SessionState) -> AgentResult:
        is_success = outcome == SessionState.SUCCEEDED
        # Failure paths may have empty or partial files_touched (realistic).
        files_touched = (
            [f"src/file_{self._rng.randint(1, 20)}.py"]
            if is_success or self._rng.random() > 0.4
            else []
        )
        return AgentResult(
            summary=f"Mock agent: {outcome.value} on {task.issue_type} in {task.repo}",
            files_touched=files_touched,
            cost_units=round(self._rng.uniform(0.5, self._MAX_COST_UNITS), 3),
            pr_url=(
                f"https://github.com/{task.repo}/pull/{self._rng.randint(100, 999)}"
                if is_success else None
            ),
            failure_category=(
                self._draw_failure_category() if outcome == SessionState.FAILED else None
            ),
        )
