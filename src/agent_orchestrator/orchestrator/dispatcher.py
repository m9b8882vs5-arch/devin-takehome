from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from agent_orchestrator.domain.agent_client import AgentClient
from agent_orchestrator.domain.types import SessionAttempt, TaskStatus, _now
from agent_orchestrator.orchestrator.config import OrchestratorConfig
from agent_orchestrator.persistence.repository import Repository

_log = logging.getLogger(__name__)


@dataclass
class Dispatcher:
    """Decides when to START work.

    Each tick: counts in-flight sessions, fills available slots from the QUEUED
    backlog (respecting not_before), calls create_session, and persists the new
    SessionAttempt + updated Task in a single DB transaction.

    Single-dispatcher assumption: this class is designed for ONE dispatcher
    instance.  Running multiple concurrently is unsupported — the concurrency
    slot count is read and written non-atomically, so two dispatchers could each
    see N free slots and collectively over-dispatch.  dispatch_task's conditional
    guard (WHERE status = QUEUED) prevents silent DB corruption in that scenario
    but does NOT provide correct slot accounting.  Full multi-dispatcher support
    would require atomic claim semantics (e.g. SELECT FOR UPDATE or a lease
    table), which is intentionally out of scope for this project.

    Known limitation — ghost sessions under concurrent dispatchers: a losing
    dispatcher calls create_session() before its dispatch_task() write is rejected.
    The code best-effort-cancels the orphaned session, but if that cancel also
    fails the session runs untracked.  The complete fix (write-ahead intent record
    + reconciliation pass) is intentionally out of scope; see README.

    Known limitation — crash window A (single-dispatcher): same ghost-session risk
    when the process dies after create_session() but before dispatch_task() commits.
    Same production fix applies; not built here.

    Idempotency note: list_dispatchable_tasks only returns QUEUED tasks, so a
    task that is already DISPATCHED/BLOCKED/terminal is never re-dispatched.
    Duplicate events are deduped before reaching the dispatcher (EventInjector).
    """

    agent_client: AgentClient
    repo: Repository
    config: OrchestratorConfig

    def tick(self, now: Optional[datetime] = None) -> int:
        """Dispatch queued tasks into available concurrency slots.
        Returns the number of tasks successfully dispatched this tick.

        Exceptions from create_session (agent unavailable, network error, etc.)
        are caught per-task: the failing task stays QUEUED and is retried on the
        next tick; other tasks in the same tick are unaffected.
        """
        if now is None:
            now = _now()

        active_count = len(self.repo.list_active_attempts())
        slots = self.config.max_concurrency - active_count
        if slots <= 0:
            return 0

        tasks = self.repo.list_dispatchable_tasks(now)
        dispatched = 0

        for task in tasks[:slots]:
            try:
                task.attempt_count += 1
                # Known limitation — crash window (a): if the process dies after
                # create_session() returns but before dispatch_task() commits, a ghost
                # session exists with no DB record. Closing this requires a write-ahead
                # intent record + reconciliation pass (not built yet). See README.
                session_id = self.agent_client.create_session(task)
                attempt = SessionAttempt(
                    task_id=task.id,
                    session_id=session_id,
                    attempt_number=task.attempt_count,
                    started_at=now,
                    updated_at=now,
                )
                task.status = TaskStatus.DISPATCHED
                task.updated_at = now
                # dispatch_task commits insert + update in one transaction, closing
                # crash window (b): task can't re-enter QUEUED with a live attempt.
                if not self.repo.dispatch_task(task, attempt):
                    # Guard fired: task already claimed — unsupported concurrent-dispatcher
                    # race (see class docstring).  Best-effort cancel the orphaned session;
                    # if cancel fails, log and move on rather than breaking the loop.
                    _log.warning(
                        "Task %s already claimed; best-effort cancelling orphaned session %s",
                        task.id, session_id,
                    )
                    try:
                        self.agent_client.cancel_session(session_id)
                    except Exception:
                        _log.exception(
                            "Failed to cancel orphaned session %s; it may continue running",
                            session_id,
                        )
                    continue
                dispatched += 1
            except Exception:
                _log.exception(
                    "Error dispatching task %s; task stays QUEUED and will be retried next tick",
                    task.id,
                )

        return dispatched

    def run(self, tick_interval_s: float = 2.0) -> None:
        """Block forever, ticking on each interval. Call from a thread.

        A failing tick is logged and swallowed so a transient error (network
        hiccup, DB lock) doesn't kill the dispatcher thread permanently.
        """
        while True:
            try:
                self.tick()
            except Exception:
                _log.exception("Unexpected error in dispatcher tick; continuing")
            time.sleep(tick_interval_s)
