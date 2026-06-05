from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta


@dataclass
class OrchestratorConfig:
    # Maximum simultaneous DISPATCHED tasks.
    max_concurrency: int = 5
    # How long a RUNNING session may stay running before the poller cancels it.
    session_timeout: timedelta = timedelta(hours=1)
    # How long a BLOCKED session may wait for human input before it is cancelled.
    # Intentionally longer than session_timeout — see poller._is_deadline_exceeded.
    blocked_timeout: timedelta = timedelta(hours=24)
    # Fixed delay added to not_before after a FAILED or TIMED_OUT session.
    # Known simplification: linear (fixed) delay, not exponential backoff.
    retry_delay: timedelta = timedelta(minutes=5)
