from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from agent_orchestrator.domain.types import Task
from agent_orchestrator.persistence.repository import Repository


@dataclass
class EventInjector:
    """Simulates incoming events by inserting Tasks into the repository.

    Idempotent: if the idempotency_key already exists, returns the existing
    task without error. This mirrors real webhook behaviour — the same event
    may be delivered more than once.
    """

    repo: Repository

    def inject(self, task: Task) -> Task:
        """Insert a task. Returns the existing task if idempotency_key already present."""
        try:
            self.repo.insert_task(task)
            return task
        except sqlite3.IntegrityError:
            existing = self.repo.get_task_by_idempotency_key(task.idempotency_key)
            if existing is None:
                raise  # DB is in an unexpected state; re-raise
            return existing
