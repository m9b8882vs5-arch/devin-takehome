from __future__ import annotations

from abc import ABC, abstractmethod

from agent_orchestrator.domain.types import SessionStatus, Task


class AgentClient(ABC):

    @abstractmethod
    def create_session(self, task: Task) -> str:
        """Start an async agent session. Returns opaque session_id immediately.
        Does NOT block until completion."""

    @abstractmethod
    def get_session(self, session_id: str) -> SessionStatus:
        """Poll session state. Returns a SessionState (not TaskStatus).
        result is populated only when the state is terminal.

        Contract after cancel_session(): SHOULD return a TIMED_OUT status with
        a result whose cost_units reflects however much of the budget was consumed
        before cancellation.  Returning result=None is permitted — the poller will
        synthesize a fallback result from elapsed wall-clock time — but volunteering
        real cost data here produces more accurate unit-economics metrics."""

    @abstractmethod
    def send_message(self, session_id: str, text: str) -> None:
        """Send a message to a BLOCKED session to unblock it."""

    @abstractmethod
    def list_sessions(self) -> list[str]:
        """Return all session IDs known to this client."""

    @abstractmethod
    def cancel_session(self, session_id: str) -> None:
        """Terminate an in-flight session (called by poller on timeout).

        Implementors SHOULD stash prorated cost so that the subsequent
        get_session() call can return it.  The poller will still function
        if cost is not available, but metrics accuracy degrades."""
