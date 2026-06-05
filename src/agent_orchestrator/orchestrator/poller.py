from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from agent_orchestrator.domain.agent_client import AgentClient
from agent_orchestrator.domain.types import (
    AgentResult,
    FailureCategory,
    SessionAttempt,
    SessionState,
    Task,
    TaskStatus,
    TERMINAL_SESSION_STATES,
    _now,
)
from agent_orchestrator.orchestrator.config import OrchestratorConfig
from agent_orchestrator.persistence.repository import Repository

_log = logging.getLogger(__name__)

# Explicit mapping from the two session outcomes that mirror task outcomes.
# Using TaskStatus(state.value) would silently mis-map if either enum's string
# value were renamed; a missing key here raises KeyError immediately.
_SESSION_TO_TASK_STATUS: dict[SessionState, TaskStatus] = {
    SessionState.SUCCEEDED:    TaskStatus.SUCCEEDED,
    SessionState.NEEDS_REVIEW: TaskStatus.NEEDS_REVIEW,
}


@dataclass
class Poller:
    """Tracks in-flight work and drives terminal transitions.

    Each tick: iterates over all active (RUNNING + BLOCKED) attempts, checks
    timeout deadlines, polls the agent, and reconciles state changes back to
    both the SessionAttempt and its parent Task.

    RUNNING timeout → cancel → TIMED_OUT → retry or dead-letter.
    BLOCKED timeout → cancel → TIMED_OUT → retry or dead-letter.
    BLOCKED transitions use attempt.updated_at (set at BLOCKED entry time) as
    the deadline baseline, not started_at, so a long RUNNING session that
    briefly became BLOCKED doesn't immediately expire on the shorter
    session_timeout.
    """

    agent_client: AgentClient
    repo: Repository
    config: OrchestratorConfig

    def tick(self, now: Optional[datetime] = None) -> None:
        """Reconcile all active sessions for this tick.

        Exceptions from agent client calls (get_session, cancel_session) are
        caught per-attempt: the failing attempt stays RUNNING/BLOCKED and will
        be retried on the next tick; other attempts in the same tick are
        unaffected. This prevents one bad session from wedging the entire loop.
        """
        if now is None:
            now = _now()

        for attempt in self.repo.list_active_attempts():
            try:
                task = self.repo.get_task(attempt.task_id)
                if task is None:
                    continue  # defensive; DB should always be consistent

                if self._is_deadline_exceeded(attempt, now):
                    self.agent_client.cancel_session(attempt.session_id)
                    # Ask the adapter for a snapshot — a cooperative adapter stashes
                    # prorated cost in cancel_session() and returns it here.
                    # Seam note: this contract is documented on AgentClient.get_session
                    # but is NOT required — the poller synthesizes a fallback below.
                    snapshot = self.agent_client.get_session(attempt.session_id)
                    result = snapshot.result
                    if result is None:
                        # Adapter did not volunteer cost metadata.  Synthesize a result
                        # using elapsed wall-clock time as a non-zero cost proxy: a
                        # timed-out session ran for at least its timeout window, so
                        # elapsed seconds is a sound lower bound on resource consumption.
                        result = self._synthesize_timeout_result(attempt, now)
                    self._apply_terminal(
                        attempt, SessionState.TIMED_OUT, result, now, task
                    )
                    continue

                snapshot = self.agent_client.get_session(attempt.session_id)

                if snapshot.status == attempt.status:
                    continue  # no state change this tick

                if snapshot.status == SessionState.BLOCKED:
                    # Record the transition time in updated_at so the blocked_timeout
                    # baseline is accurate from this moment forward.
                    attempt.status = SessionState.BLOCKED
                    attempt.updated_at = now
                    task.status = TaskStatus.BLOCKED
                    task.updated_at = now
                    self.repo.update_attempt_and_task(attempt, task)


                elif snapshot.status == SessionState.RUNNING:
                    # Session was unblocked via send_message — resume normal tracking.
                    attempt.status = SessionState.RUNNING
                    attempt.updated_at = now
                    task.status = TaskStatus.DISPATCHED
                    task.updated_at = now
                    self.repo.update_attempt_and_task(attempt, task)

                elif snapshot.status in TERMINAL_SESSION_STATES:
                    self._apply_terminal(attempt, snapshot.status, snapshot.result, now, task)

            except Exception:
                _log.exception(
                    "Error reconciling attempt %s (session %s); "
                    "attempt stays active and will be retried next tick",
                    attempt.id,
                    attempt.session_id,
                )

    def run(self, tick_interval_s: float = 2.0) -> None:
        """Block forever, ticking on each interval. Call from a thread.

        A failing tick is logged and swallowed so a transient error (network
        hiccup, DB lock) doesn't kill the poller thread permanently.
        """
        while True:
            try:
                self.tick()
            except Exception:
                _log.exception("Unexpected error in poller tick; continuing")
            time.sleep(tick_interval_s)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_deadline_exceeded(self, attempt: SessionAttempt, now: datetime) -> bool:
        """One gate for both RUNNING and BLOCKED timeouts; separate thresholds."""
        if attempt.status == SessionState.RUNNING:
            return (now - attempt.started_at) > self.config.session_timeout
        if attempt.status == SessionState.BLOCKED:
            # attempt.updated_at is set to the moment the session entered BLOCKED,
            # making it the correct baseline for the blocked_timeout window.
            return (now - attempt.updated_at) > self.config.blocked_timeout
        return False

    def _synthesize_timeout_result(self, attempt: SessionAttempt, now: datetime) -> AgentResult:
        """Fallback result when the adapter returns None after cancel_session().

        Uses elapsed wall-clock time (seconds) as the cost_units proxy: a session
        that reached its timeout ran for at least that many seconds, so the value
        is guaranteed > 0.  For RUNNING timeouts the baseline is started_at; for
        BLOCKED timeouts it is updated_at (the moment the session entered BLOCKED).
        """
        if attempt.status == SessionState.BLOCKED:
            elapsed_s = (now - attempt.updated_at).total_seconds()
        else:
            elapsed_s = (now - attempt.started_at).total_seconds()
        return AgentResult(
            summary="Session cancelled due to timeout (cost estimated from elapsed time)",
            files_touched=[],
            cost_units=round(elapsed_s, 3),
            failure_category=FailureCategory.TIMED_OUT,
        )

    def _apply_terminal(
        self,
        attempt: SessionAttempt,
        state: SessionState,
        result: Optional[AgentResult],
        now: datetime,
        task: Task,
    ) -> None:
        # For TIMED_OUT: guarantee a result with failure_category set before
        # storing anything. Synthesise if the adapter returned None — this can
        # happen when an adapter reports TIMED_OUT spontaneously via the normal
        # polling path without going through the deadline-exceeded guard (which
        # has its own synthesis step). Both paths end here, so the guarantee
        # lives here unconditionally rather than in each call site.
        if state == SessionState.TIMED_OUT:
            if result is None:
                result = AgentResult(
                    summary="Session timed out (no result provided by adapter)",
                    files_touched=[],
                    cost_units=0.0,
                    failure_category=FailureCategory.TIMED_OUT,
                )
            elif result.failure_category is None:
                result.failure_category = FailureCategory.TIMED_OUT

        attempt.status = state
        attempt.ended_at = now
        attempt.updated_at = now
        attempt.result = result
        if result is not None:
            if result.cost_units is not None:
                attempt.cost_units = result.cost_units

        if state in (SessionState.SUCCEEDED, SessionState.NEEDS_REVIEW):
            task.status = _SESSION_TO_TASK_STATUS[state]
            task.not_before = None  # clear any backoff left from a prior attempt
        else:
            # FAILED or TIMED_OUT: retry if budget remains, else dead-letter.
            if task.attempt_count < task.max_attempts:
                task.status = TaskStatus.QUEUED
                task.not_before = now + self.config.retry_delay
            else:
                task.status = TaskStatus.DEAD_LETTER
                task.not_before = None  # terminal; no future dispatch

        task.updated_at = now
        self.repo.update_attempt_and_task(attempt, task)
