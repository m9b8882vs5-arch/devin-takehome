"""Synthetic data seeder for the orchestrator dashboard demo.

Usage:
    python tests/seed.py                       # seeds orchestrator.db, seed=42
    python tests/seed.py --db demo.db          # custom DB path
    python tests/seed.py --db demo.db --seed 7 # custom seed
"""
from __future__ import annotations

import argparse
import random
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Allow `python tests/seed.py` to find the src package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agent_orchestrator.domain.types import (
    AgentResult,
    FailureCategory,
    SessionAttempt,
    SessionState,
    Task,
    TaskStatus,
)
from agent_orchestrator.persistence.repository import Repository


def _utcnow_minus(rng: random.Random, max_hours: float = 24.0) -> datetime:
    """Random timestamp in the last max_hours hours."""
    offset_s = rng.uniform(0, max_hours * 3600)
    return datetime.now(timezone.utc) - timedelta(seconds=offset_s)


def _make_task(
    rng: random.Random,
    n: int,
    status: TaskStatus,
    max_attempts: int = 3,
    hours_back: float = 0.75,
) -> Task:
    created = _utcnow_minus(rng, hours_back)
    return Task(
        idempotency_key=f"github:demo/repo:issue:{n}",
        repo="demo/repo",
        issue_id=str(n),
        issue_type=rng.choice(["bug", "lint", "refactor", "test"]),
        title=f"Demo issue #{n}",
        description=f"Synthetic task {n} for dashboard demo",
        status=status,
        created_at=created,
        updated_at=created,
        max_attempts=max_attempts,
    )


def _make_attempt(
    rng: random.Random,
    task: Task,
    attempt_number: int,
    status: SessionState,
    failure_category: FailureCategory | None = None,
    pr_url: str | None = None,
    duration_minutes: float = 5.0,
) -> SessionAttempt:
    started = task.created_at + timedelta(
        minutes=(attempt_number - 1) * (duration_minutes + 2)
    )
    ended = started + timedelta(minutes=duration_minutes)
    cost = round(rng.uniform(10.0, 120.0), 2)

    result = None
    if status in (
        SessionState.SUCCEEDED, SessionState.NEEDS_REVIEW,
        SessionState.FAILED, SessionState.TIMED_OUT,
    ):
        result = AgentResult(
            summary=f"Mock result: {status.value}",
            files_touched=[f"src/file_{rng.randint(1, 30)}.py"],
            cost_units=cost,
            pr_url=pr_url,
            failure_category=failure_category,
        )

    return SessionAttempt(
        task_id=task.id,
        session_id=str(uuid.uuid4()),
        attempt_number=attempt_number,
        status=status,
        started_at=started,
        updated_at=ended if result else started,
        ended_at=ended if result else None,
        result=result,
        cost_units=cost if result else 0.0,
    )


def seed_database_into(repo: Repository, seed: int = 42) -> None:
    """Populate repo with a representative, reproducible mix of tasks and attempts.

    Mix (16 tasks, 21 attempts):
    - 6 SUCCEEDED (4 first-try, 2 after one failed attempt)
    - 2 NEEDS_REVIEW (first-try, no PR URL)
    - 5 DEAD_LETTER (one per FailureCategory: test_failure, dependency_conflict,
                     needs_architectural_decision, merge_conflict, timeout)
    - 2 QUEUED (not yet dispatched)
    - 1 DISPATCHED with 1 RUNNING attempt (in-flight)

    All task created_at timestamps fall within the last 45 minutes so that
    completed tasks appear in the dashboard's default 1-hour throughput window.
    """
    rng = random.Random(seed)
    n = 1

    def next_n() -> int:
        nonlocal n
        v = n
        n += 1
        return v

    # ── 4 first-try SUCCEEDED ────────────────────────────────────────────
    for _ in range(4):
        task = _make_task(rng, next_n(), TaskStatus.SUCCEEDED)
        task.attempt_count = 1
        pr = f"https://github.com/demo/repo/pull/{rng.randint(100, 999)}"
        a = _make_attempt(rng, task, 1, SessionState.SUCCEEDED, pr_url=pr,
                          duration_minutes=rng.uniform(3, 20))
        task.updated_at = a.ended_at
        repo.insert_task(task)
        repo.insert_attempt(a)

    # ── 2 retry-then-SUCCEEDED ───────────────────────────────────────────
    for _ in range(2):
        task = _make_task(rng, next_n(), TaskStatus.SUCCEEDED, max_attempts=3)
        task.attempt_count = 2
        a1 = _make_attempt(rng, task, 1, SessionState.FAILED,
                            failure_category=FailureCategory.TEST_FAILURE,
                            duration_minutes=rng.uniform(5, 15))
        pr = f"https://github.com/demo/repo/pull/{rng.randint(100, 999)}"
        a2 = _make_attempt(rng, task, 2, SessionState.SUCCEEDED, pr_url=pr,
                            duration_minutes=rng.uniform(3, 12))
        task.updated_at = a2.ended_at
        repo.insert_task(task)
        repo.insert_attempt(a1)
        repo.insert_attempt(a2)

    # ── 2 NEEDS_REVIEW ───────────────────────────────────────────────────
    for _ in range(2):
        task = _make_task(rng, next_n(), TaskStatus.NEEDS_REVIEW)
        task.attempt_count = 1
        a = _make_attempt(rng, task, 1, SessionState.NEEDS_REVIEW,
                          duration_minutes=rng.uniform(8, 25))
        task.updated_at = a.ended_at
        repo.insert_task(task)
        repo.insert_attempt(a)

    # ── 5 DEAD_LETTER — one per FailureCategory ──────────────────────────
    failure_configs = [
        (FailureCategory.TEST_FAILURE,                3, SessionState.FAILED),
        (FailureCategory.DEPENDENCY_CONFLICT,         2, SessionState.FAILED),
        (FailureCategory.NEEDS_ARCHITECTURAL_DECISION,2, SessionState.FAILED),
        (FailureCategory.MERGE_CONFLICT,              2, SessionState.FAILED),
        (FailureCategory.TIMED_OUT,                   1, SessionState.TIMED_OUT),
    ]
    for fc, n_attempts, terminal_state in failure_configs:
        max_a = n_attempts
        task = _make_task(rng, next_n(), TaskStatus.DEAD_LETTER, max_attempts=max_a)
        task.attempt_count = n_attempts
        last_ended = task.created_at
        collected_attempts = []
        for i in range(1, n_attempts + 1):
            is_last = i == n_attempts
            state = terminal_state if is_last else SessionState.FAILED
            cat = fc if is_last else FailureCategory.TEST_FAILURE
            a = _make_attempt(rng, task, i, state, failure_category=cat,
                               duration_minutes=rng.uniform(5, 30))
            if a.ended_at and a.ended_at > last_ended:
                last_ended = a.ended_at
            collected_attempts.append(a)
        task.updated_at = last_ended   # set BEFORE insert so it is persisted
        repo.insert_task(task)
        for a in collected_attempts:
            repo.insert_attempt(a)

    # ── 2 QUEUED (not dispatched) ────────────────────────────────────────
    for _ in range(2):
        task = _make_task(rng, next_n(), TaskStatus.QUEUED)
        repo.insert_task(task)

    # ── 1 DISPATCHED with RUNNING attempt ────────────────────────────────
    task = _make_task(rng, next_n(), TaskStatus.DISPATCHED)
    task.attempt_count = 1
    repo.insert_task(task)
    a = _make_attempt(rng, task, 1, SessionState.RUNNING)
    repo.insert_attempt(a)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed the orchestrator DB with demo data")
    parser.add_argument("--db", default="orchestrator.db", help="SQLite DB path")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")
    args = parser.parse_args()

    r = Repository(args.db)
    r.initialize()
    seed_database_into(r, seed=args.seed)
    print(f"Seeded {args.db} with seed={args.seed}")
