from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Optional

from agent_orchestrator.domain.types import (
    AgentResult,
    FailureCategory,
    SessionAttempt,
    SessionState,
    Task,
    TaskStatus,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id              TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    repo            TEXT NOT NULL,
    issue_id        TEXT NOT NULL,
    issue_type      TEXT NOT NULL,
    title           TEXT NOT NULL,
    description     TEXT NOT NULL,
    status          TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    not_before      TEXT,
    max_attempts    INTEGER NOT NULL DEFAULT 3,
    attempt_count   INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_tasks_status          ON tasks(status);
CREATE INDEX IF NOT EXISTS idx_tasks_idempotency_key ON tasks(idempotency_key);

CREATE TABLE IF NOT EXISTS session_attempts (
    id                  TEXT PRIMARY KEY,
    task_id             TEXT NOT NULL REFERENCES tasks(id),
    session_id          TEXT NOT NULL UNIQUE,
    attempt_number      INTEGER NOT NULL,
    status              TEXT NOT NULL,
    started_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    ended_at            TEXT,
    pr_url              TEXT,
    summary             TEXT,
    files_touched       TEXT,
    attempt_cost_units  REAL NOT NULL DEFAULT 0.0,
    result_cost_units   REAL,
    raw_output          TEXT,
    failure_category    TEXT
);

CREATE INDEX IF NOT EXISTS idx_attempts_task_id    ON session_attempts(task_id);
CREATE INDEX IF NOT EXISTS idx_attempts_session_id ON session_attempts(session_id);
CREATE INDEX IF NOT EXISTS idx_attempts_status     ON session_attempts(status);
"""


# ---------------------------------------------------------------------------
# Datetime helpers
# ---------------------------------------------------------------------------

def _require_aware(dt: datetime, name: str = "datetime") -> datetime:
    """Raise ValueError if dt is naive. Enforces the aware-UTC invariant at
    the repository boundary so string comparisons in SQLite stay correct."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(
            f"{name} must be timezone-aware; got naive datetime: {dt!r}. "
            "Use _now() or datetime.now(timezone.utc)."
        )
    return dt


def _dt_to_str(dt: datetime, name: str = "datetime") -> str:
    # Normalize to UTC before storing so SQLite's lexical string comparison
    # remains correct across timezones. _require_aware rejects naive; this
    # converts non-UTC aware datetimes to the equivalent UTC instant.
    return _require_aware(dt, name).astimezone(timezone.utc).isoformat()


def _str_to_dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _opt_dt_to_str(dt: Optional[datetime], name: str = "datetime") -> Optional[str]:
    if dt is None:
        return None
    return _require_aware(dt, name).astimezone(timezone.utc).isoformat()


def _opt_str_to_dt(s: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(s) if s is not None else None


# ---------------------------------------------------------------------------
# Row mappers
# ---------------------------------------------------------------------------

def _row_to_task(row: sqlite3.Row) -> Task:
    return Task(
        id=row["id"],
        idempotency_key=row["idempotency_key"],
        repo=row["repo"],
        issue_id=row["issue_id"],
        issue_type=row["issue_type"],
        title=row["title"],
        description=row["description"],
        status=TaskStatus(row["status"]),
        created_at=_str_to_dt(row["created_at"]),
        updated_at=_str_to_dt(row["updated_at"]),
        not_before=_opt_str_to_dt(row["not_before"]),
        max_attempts=row["max_attempts"],
        attempt_count=row["attempt_count"],
    )


def _row_to_attempt(row: sqlite3.Row) -> SessionAttempt:
    # summary IS NULL is the sentinel for "no result recorded yet" (session still active
    # or cancelled before a result was written). All result columns are NULL in that case.
    result: Optional[AgentResult] = None
    if row["summary"] is not None:
        fc_raw = row["failure_category"]
        result = AgentResult(
            summary=row["summary"],
            files_touched=json.loads(row["files_touched"]) if row["files_touched"] else [],
            # None means "pending settlement" (Devin nightly billing); distinct from 0.0.
            cost_units=row["result_cost_units"],  # may be None
            pr_url=row["pr_url"],
            raw_output=row["raw_output"],
            failure_category=FailureCategory(fc_raw) if fc_raw is not None else None,
        )
    return SessionAttempt(
        id=row["id"],
        task_id=row["task_id"],
        session_id=row["session_id"],
        attempt_number=row["attempt_number"],
        status=SessionState(row["status"]),
        started_at=_str_to_dt(row["started_at"]),
        updated_at=_str_to_dt(row["updated_at"]),
        ended_at=_opt_str_to_dt(row["ended_at"]),
        result=result,
        # attempt_cost_units tracks orchestrator-side cost; may differ from result_cost_units.
        cost_units=row["attempt_cost_units"],
    )


# ---------------------------------------------------------------------------
# Repository
# ---------------------------------------------------------------------------

class Repository:
    """SQLite-backed store for Task and SessionAttempt records.

    Known simplification: assumes single-threaded access — no connection pool
    or row-level locking. check_same_thread=False lets tests share one in-memory
    database across fixtures; production callers should use one Repository per
    thread if multi-threading is added later.

    Note: WAL mode is set but is a no-op on :memory: databases.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

    def initialize(self) -> None:
        """Create tables and indexes. Safe to call multiple times."""
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Task
    # ------------------------------------------------------------------

    def insert_task(self, task: Task) -> None:
        """Insert a new task. Raises sqlite3.IntegrityError on duplicate idempotency_key."""
        self._conn.execute(
            """
            INSERT INTO tasks
                (id, idempotency_key, repo, issue_id, issue_type, title, description,
                 status, created_at, updated_at, not_before, max_attempts, attempt_count)
            VALUES
                (:id, :ik, :repo, :issue_id, :issue_type, :title, :desc,
                 :status, :created_at, :updated_at, :not_before, :max_attempts, :attempt_count)
            """,
            {
                "id": task.id,
                "ik": task.idempotency_key,
                "repo": task.repo,
                "issue_id": task.issue_id,
                "issue_type": task.issue_type,
                "title": task.title,
                "desc": task.description,
                "status": task.status.value,
                "created_at": _dt_to_str(task.created_at, "created_at"),
                "updated_at": _dt_to_str(task.updated_at, "updated_at"),
                "not_before": _opt_dt_to_str(task.not_before, "not_before"),
                "max_attempts": task.max_attempts,
                "attempt_count": task.attempt_count,
            },
        )
        self._conn.commit()

    def update_task(self, task: Task) -> None:
        """Persist mutable task fields: status, updated_at, not_before, attempt_count."""
        self._execute_update_task(task)
        self._conn.commit()

    def _execute_update_task(self, task: Task) -> None:
        self._conn.execute(
            """
            UPDATE tasks
               SET status        = :status,
                   updated_at    = :updated_at,
                   not_before    = :not_before,
                   attempt_count = :attempt_count
             WHERE id = :id
            """,
            {
                "id": task.id,
                "status": task.status.value,
                "updated_at": _dt_to_str(task.updated_at, "updated_at"),
                "not_before": _opt_dt_to_str(task.not_before, "not_before"),
                "attempt_count": task.attempt_count,
            },
        )

    def get_task(self, task_id: str) -> Optional[Task]:
        row = self._conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        return _row_to_task(row) if row else None

    def get_task_by_idempotency_key(self, key: str) -> Optional[Task]:
        row = self._conn.execute(
            "SELECT * FROM tasks WHERE idempotency_key = ?", (key,)
        ).fetchone()
        return _row_to_task(row) if row else None

    def list_dispatchable_tasks(self, now: datetime) -> list[Task]:
        """QUEUED tasks whose not_before has elapsed (or is unset), oldest first.
        Raises ValueError if now is naive — avoids silent lexical mis-comparison."""
        rows = self._conn.execute(
            """
            SELECT * FROM tasks
             WHERE status = :queued
               AND (not_before IS NULL OR not_before <= :now)
             ORDER BY created_at ASC
            """,
            {"queued": TaskStatus.QUEUED.value, "now": _dt_to_str(now, "now")},
        ).fetchall()
        return [_row_to_task(r) for r in rows]

    def list_tasks_by_status(self, *statuses: TaskStatus) -> list[Task]:
        placeholders = ",".join("?" * len(statuses))
        rows = self._conn.execute(
            f"SELECT * FROM tasks WHERE status IN ({placeholders}) ORDER BY created_at ASC",
            [s.value for s in statuses],
        ).fetchall()
        return [_row_to_task(r) for r in rows]

    def dispatch_task(self, task: Task, attempt: SessionAttempt) -> bool:
        """Conditionally claim a QUEUED task and insert its attempt atomically.

        Updates the task only if its current DB status is still QUEUED (the guard).
        Returns True when the task was claimed and both writes committed; returns
        False when the task was already claimed (DB status != QUEUED) — in which
        case the attempt is NOT inserted and no writes are committed.

        Under the project's single-dispatcher assumption the False branch is never
        hit.  With multiple concurrent dispatchers the guard turns a silent double-
        write into a detectable no-op; the caller logs and skips rather than
        double-dispatching.

        Closes crash window (b): task cannot re-enter QUEUED with a live attempt
        if the process dies between the two writes.
        """
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE tasks
                   SET status        = :status,
                       updated_at    = :updated_at,
                       not_before    = :not_before,
                       attempt_count = :attempt_count
                 WHERE id            = :id
                   AND status        = :expected_status
                """,
                {
                    "id":              task.id,
                    "status":          task.status.value,
                    "updated_at":      _dt_to_str(task.updated_at, "updated_at"),
                    "not_before":      _opt_dt_to_str(task.not_before, "not_before"),
                    "attempt_count":   task.attempt_count,
                    "expected_status": TaskStatus.QUEUED.value,
                },
            )
            if cursor.rowcount == 0:
                return False
            self._execute_insert_attempt(attempt)
        return True

    # ------------------------------------------------------------------
    # SessionAttempt
    # ------------------------------------------------------------------

    def insert_attempt(self, attempt: SessionAttempt) -> None:
        self._execute_insert_attempt(attempt)
        self._conn.commit()

    def _execute_insert_attempt(self, attempt: SessionAttempt) -> None:
        result = attempt.result
        self._conn.execute(
            """
            INSERT INTO session_attempts
                (id, task_id, session_id, attempt_number, status,
                 started_at, updated_at, ended_at,
                 pr_url, summary, files_touched,
                 attempt_cost_units, result_cost_units,
                 raw_output, failure_category)
            VALUES
                (:id, :task_id, :session_id, :attempt_number, :status,
                 :started_at, :updated_at, :ended_at,
                 :pr_url, :summary, :files_touched,
                 :attempt_cost_units, :result_cost_units,
                 :raw_output, :failure_category)
            """,
            {
                "id": attempt.id,
                "task_id": attempt.task_id,
                "session_id": attempt.session_id,
                "attempt_number": attempt.attempt_number,
                "status": attempt.status.value,
                "started_at": _dt_to_str(attempt.started_at, "started_at"),
                "updated_at": _dt_to_str(attempt.updated_at, "updated_at"),
                "ended_at": _opt_dt_to_str(attempt.ended_at, "ended_at"),
                "pr_url": result.pr_url if result else None,
                "summary": result.summary if result else None,
                "files_touched": json.dumps(result.files_touched) if result else None,
                "attempt_cost_units": attempt.cost_units,
                "result_cost_units": result.cost_units if result else None,
                "raw_output": result.raw_output if result else None,
                "failure_category": (
                    result.failure_category.value
                    if result and result.failure_category is not None
                    else None
                ),
            },
        )

    def update_attempt(self, attempt: SessionAttempt) -> None:
        """Persist mutable attempt fields: status, updated_at, ended_at, result columns."""
        self._execute_update_attempt(attempt)
        self._conn.commit()

    def _execute_update_attempt(self, attempt: SessionAttempt) -> None:
        result = attempt.result
        self._conn.execute(
            """
            UPDATE session_attempts
               SET status              = :status,
                   updated_at          = :updated_at,
                   ended_at            = :ended_at,
                   pr_url              = :pr_url,
                   summary             = :summary,
                   files_touched       = :files_touched,
                   attempt_cost_units  = :attempt_cost_units,
                   result_cost_units   = :result_cost_units,
                   raw_output          = :raw_output,
                   failure_category    = :failure_category
             WHERE id = :id
            """,
            {
                "id": attempt.id,
                "status": attempt.status.value,
                "updated_at": _dt_to_str(attempt.updated_at, "updated_at"),
                "ended_at": _opt_dt_to_str(attempt.ended_at, "ended_at"),
                "pr_url": result.pr_url if result else None,
                "summary": result.summary if result else None,
                "files_touched": json.dumps(result.files_touched) if result else None,
                "attempt_cost_units": attempt.cost_units,
                "result_cost_units": result.cost_units if result else None,
                "raw_output": result.raw_output if result else None,
                "failure_category": (
                    result.failure_category.value
                    if result and result.failure_category is not None
                    else None
                ),
            },
        )

    def update_attempt_and_task(self, attempt: SessionAttempt, task: Task) -> None:
        """Update attempt + task in one transaction (single commit).

        All paired attempt+task writes in the poller go through here so a crash
        or exception mid-write leaves neither record partially updated. The
        with-self._conn context manager commits on success and rolls back on any
        exception, including exceptions raised by _execute_update_task.
        """
        with self._conn:
            self._execute_update_attempt(attempt)
            self._execute_update_task(task)

    def get_attempt_by_session_id(self, session_id: str) -> Optional[SessionAttempt]:
        row = self._conn.execute(
            "SELECT * FROM session_attempts WHERE session_id = ?", (session_id,)
        ).fetchone()
        return _row_to_attempt(row) if row else None

    def list_active_attempts(self) -> list[SessionAttempt]:
        """Attempts with status RUNNING or BLOCKED — the poller's working set."""
        rows = self._conn.execute(
            "SELECT * FROM session_attempts WHERE status IN (?, ?)",
            (SessionState.RUNNING.value, SessionState.BLOCKED.value),
        ).fetchall()
        return [_row_to_attempt(r) for r in rows]

    def list_attempts_for_task(self, task_id: str) -> list[SessionAttempt]:
        """All attempts for a task, ordered by attempt_number ascending."""
        rows = self._conn.execute(
            "SELECT * FROM session_attempts WHERE task_id = ? ORDER BY attempt_number ASC",
            (task_id,),
        ).fetchall()
        return [_row_to_attempt(r) for r in rows]

    # ------------------------------------------------------------------
    # Aggregations (read-only — used by MetricsService)
    # ------------------------------------------------------------------

    def aggregate_task_status_counts(self) -> dict[str, int]:
        """Returns {status_value: count} for every TaskStatus that has rows."""
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM tasks GROUP BY status"
        ).fetchall()
        return {r["status"]: r["cnt"] for r in rows}

    def aggregate_in_flight_count(self) -> int:
        """Count of RUNNING + BLOCKED session attempts."""
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM session_attempts WHERE status IN (?, ?)",
            (SessionState.RUNNING.value, SessionState.BLOCKED.value),
        ).fetchone()
        return row["cnt"]

    def aggregate_throughput(self, since: datetime) -> tuple[int, int]:
        """(tasks_completed, prs_produced) whose terminal transition falls in [since, now).

        tasks_completed: terminal tasks (SUCCEEDED/NEEDS_REVIEW/DEAD_LETTER)
            with updated_at >= since.
        prs_produced: SUCCEEDED session_attempts with pr_url IS NOT NULL
            and ended_at >= since.
        """
        since_str = _dt_to_str(since, "since")
        terminal = (
            TaskStatus.SUCCEEDED.value,
            TaskStatus.NEEDS_REVIEW.value,
            TaskStatus.DEAD_LETTER.value,
        )
        placeholders = ",".join("?" * len(terminal))
        tasks_row = self._conn.execute(
            f"SELECT COUNT(*) AS cnt FROM tasks WHERE status IN ({placeholders}) AND updated_at >= ?",
            (*terminal, since_str),
        ).fetchone()
        prs_row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM session_attempts "
            "WHERE status = ? AND pr_url IS NOT NULL AND ended_at >= ?",
            (SessionState.SUCCEEDED.value, since_str),
        ).fetchone()
        return tasks_row["cnt"], prs_row["cnt"]

    def aggregate_outcome_breakdown(self) -> dict[str, int]:
        """Returns {status_value: count} for the three terminal task statuses."""
        terminal = (
            TaskStatus.SUCCEEDED.value,
            TaskStatus.NEEDS_REVIEW.value,
            TaskStatus.DEAD_LETTER.value,
        )
        placeholders = ",".join("?" * len(terminal))
        rows = self._conn.execute(
            f"SELECT status, COUNT(*) AS cnt FROM tasks WHERE status IN ({placeholders}) GROUP BY status",
            terminal,
        ).fetchall()
        return {r["status"]: r["cnt"] for r in rows}

    def aggregate_failure_taxonomy(self) -> list[tuple[Optional[str], int]]:
        """(failure_category, count) for FAILED and TIMED_OUT session attempts."""
        rows = self._conn.execute(
            "SELECT failure_category, COUNT(*) AS cnt FROM session_attempts "
            "WHERE status IN (?, ?) GROUP BY failure_category",
            (SessionState.FAILED.value, SessionState.TIMED_OUT.value),
        ).fetchall()
        return [(r["failure_category"], r["cnt"]) for r in rows]

    def aggregate_retry_effectiveness(self) -> tuple[int, int]:
        """(first_attempt_successes, retry_successes) across SUCCEEDED tasks.

        Uses the attempt table to find the minimum attempt_number that achieved
        SUCCEEDED for each task — avoids relying on tasks.attempt_count which
        reflects the total number of attempts dispatched, not the winning attempt.
        """
        row = self._conn.execute(
            """
            WITH first_success AS (
                SELECT task_id, MIN(attempt_number) AS win
                FROM session_attempts
                WHERE status = ?
                GROUP BY task_id
            )
            SELECT
                SUM(CASE WHEN win = 1 THEN 1 ELSE 0 END) AS first_try,
                SUM(CASE WHEN win > 1 THEN 1 ELSE 0 END) AS after_retry
            FROM first_success
            """,
            (SessionState.SUCCEEDED.value,),
        ).fetchone()
        return (row["first_try"] or 0, row["after_retry"] or 0)

    def aggregate_cost_totals(self) -> tuple[float, int, int, int]:
        """(settled_total, delivered_pr_count, settled_pr_count, pending_cost_count).

        settled_total: SUM of result_cost_units WHERE NOT NULL across terminal
            attempts. SQL SUM ignores NULLs, so pending-settlement sessions
            (result_cost_units = NULL) are naturally excluded. COALESCE handles
            the all-NULL / empty-table case.
        delivered_pr_count: ALL SUCCEEDED attempts with pr_url IS NOT NULL,
            regardless of cost settlement. Dashboard headline "PRs delivered".
            For Devin (cost always pending), non-zero while settled_pr_count is 0.
            Both counts come from one query: COUNT(*) and COUNT(result_cost_units)
            over the same rows — COUNT(col) skips NULLs so no second round-trip.
        settled_pr_count: SUCCEEDED + pr_url IS NOT NULL + result_cost_units IS NOT NULL.
            Denominator for cost_per_pr only; excludes pending sessions so the
            per-PR cost is not silently understated.
        pending_cost_count: terminal attempts whose result_cost_units IS NULL —
            sessions that completed but whose cost is not yet settled (Devin nightly
            billing cycle). Broader than delivered_pr_count: includes TIMED_OUT and
            FAILED sessions without a PR (all need cost backfilling).
        """
        terminal = (
            SessionState.SUCCEEDED.value,
            SessionState.NEEDS_REVIEW.value,
            SessionState.FAILED.value,
            SessionState.TIMED_OUT.value,
        )
        placeholders = ",".join("?" * len(terminal))
        cost_row = self._conn.execute(
            f"SELECT COALESCE(SUM(result_cost_units), 0.0) AS total"
            f" FROM session_attempts WHERE status IN ({placeholders})",
            terminal,
        ).fetchone()
        pr_row = self._conn.execute(
            # COUNT(result_cost_units) skips NULLs → settled count without a second query.
            "SELECT COUNT(*) AS delivered, COUNT(result_cost_units) AS settled"
            " FROM session_attempts WHERE status = ? AND pr_url IS NOT NULL",
            (SessionState.SUCCEEDED.value,),
        ).fetchone()
        pending_row = self._conn.execute(
            f"SELECT COUNT(*) AS cnt FROM session_attempts"
            f" WHERE status IN ({placeholders}) AND result_cost_units IS NULL",
            terminal,
        ).fetchone()
        return cost_row["total"], pr_row["delivered"], pr_row["settled"], pending_row["cnt"]

    def aggregate_terminal_cycle_times(self) -> list[float]:
        """Cycle time in seconds for each terminal task (created_at → updated_at).

        Assumption: updated_at on a terminal task equals completion time because
        terminal tasks (SUCCEEDED/NEEDS_REVIEW/DEAD_LETTER) are never mutated
        again after entering their terminal state.
        """
        terminal = (
            TaskStatus.SUCCEEDED.value,
            TaskStatus.NEEDS_REVIEW.value,
            TaskStatus.DEAD_LETTER.value,
        )
        placeholders = ",".join("?" * len(terminal))
        rows = self._conn.execute(
            f"SELECT created_at, updated_at FROM tasks WHERE status IN ({placeholders})",
            terminal,
        ).fetchall()
        return [
            (_str_to_dt(r["updated_at"]) - _str_to_dt(r["created_at"])).total_seconds()
            for r in rows
        ]
