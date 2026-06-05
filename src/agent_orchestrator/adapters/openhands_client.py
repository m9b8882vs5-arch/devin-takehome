from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import httpx

from agent_orchestrator.domain.agent_client import AgentClient
from agent_orchestrator.domain.types import (
    AgentResult,
    FailureCategory,
    SessionState,
    SessionStatus,
    Task,
    TERMINAL_SESSION_STATES,
)

_log = logging.getLogger(__name__)

# Explicit execution_status → SessionState mapping.
# Raise ValueError on any unmapped value — never silently default.
_EXECUTION_STATUS_MAP: dict[str, SessionState] = {
    "idle":                     SessionState.RUNNING,
    "running":                  SessionState.RUNNING,
    "paused":                   SessionState.RUNNING,
    "waiting_for_confirmation": SessionState.BLOCKED,
    "finished":                 SessionState.SUCCEEDED,
    "error":                    SessionState.FAILED,
    "stuck":                    SessionState.FAILED,
}

_EXECUTION_STATUS_FAILURE_CATEGORY: dict[str, FailureCategory] = {
    "error": FailureCategory.AGENT_ERROR,
    "stuck": FailureCategory.AGENT_STUCK,
}

_START_TASK_POLL_MAX = 30
_START_TASK_POLL_INTERVAL_S = 1.0
_REQUEST_TIMEOUT_S = 30.0

# Two distinct path prefixes — do not unify:
#   Management: /api/v1/app-conversations
#   Events:     /api/v1/conversation/{id}/events/search  (singular, no "app-")


@dataclass
class OpenHandsAgentClient(AgentClient):
    """Production adapter for a locally-running OpenHands server (v1.7).

    # A deployed or cloud instance would require Bearer auth headers per
    # conversation; this local deployment does not enforce session_api_key.
    """

    base_url: str = "http://127.0.0.1:3000"

    def __post_init__(self) -> None:
        self._http: httpx.Client = httpx.Client(
            base_url=self.base_url, timeout=_REQUEST_TIMEOUT_S
        )
        # session_id → repo string; needed to construct pr_url in get_session
        self._session_repos: dict[str, str] = {}
        # session_id → cost_units stashed before DELETE.
        # Verified: GET /app-conversations/{id} after DELETE returns an empty
        # body (not 404, not the final state), so cost must be captured here.
        self._cancelled_costs: dict[str, float] = {}

    # ------------------------------------------------------------------
    # AgentClient interface
    # ------------------------------------------------------------------

    def create_session(self, task: Task) -> str:
        """Two-phase non-blocking create.

        Phase 1 POSTs to start an async start-task; Phase 2 polls until the
        conversation_id is assigned (container spin-up, ~2-5 s). Returns as
        soon as the conversation_id exists — does NOT wait for agent completion.

        run=true is critical: with run=false (the SendMessageRequest default)
        the agent loop never starts, even though POST returns HTTP 200.
        """
        body: dict = {
            "initial_message": {
                "role": "user",
                "content": [{"type": "text", "text": f"{task.title}\n\n{task.description}"}],
                "run": True,
            },
            "title": task.title,
        }
        if task.repo:
            body["selected_repository"] = task.repo

        resp = self._http.post("/api/v1/app-conversations", json=body)
        resp.raise_for_status()
        start_task_id: str = resp.json()["id"]

        for _ in range(_START_TASK_POLL_MAX):
            resp = self._http.get("/api/v1/app-conversations/start-tasks/search")
            resp.raise_for_status()
            for item in resp.json().get("items", []):
                if item["id"] == start_task_id and item.get("app_conversation_id"):
                    conv_id: str = item["app_conversation_id"]
                    self._session_repos[conv_id] = task.repo or ""
                    return conv_id
            time.sleep(_START_TASK_POLL_INTERVAL_S)

        raise RuntimeError(
            f"start-task {start_task_id!r} did not resolve to conversation_id "
            f"within {_START_TASK_POLL_MAX} s"
        )

    def get_session(self, session_id: str) -> SessionStatus:
        """Poll session state.

        Core tier (reliable): _fetch_conversation_state tries the single-GET
          endpoint first; falls back to /search on empty/non-JSON body.
          - sandbox_status gate takes priority over execution_status
          - cost_units read directly from metrics.accumulated_cost (real dollars)
        Enhancement tier (best-effort): GET /api/v1/conversation/{id}/events/search
          - summary from last agent MessageEvent; falls back to placeholder on error
          - files_touched is always [] — OpenHands' events API exposes no
            first-class file-edit field; documented limitation of this adapter
        """
        if session_id in self._cancelled_costs:
            return SessionStatus(
                status=SessionState.TIMED_OUT,
                result=AgentResult(
                    summary="Session cancelled",
                    files_touched=[],
                    cost_units=self._cancelled_costs[session_id],
                    failure_category=FailureCategory.TIMED_OUT,
                ),
            )

        status_data = self._fetch_conversation_state(session_id)

        if status_data is None:
            return SessionStatus(status=SessionState.RUNNING)

        result = self._build_session_status(status_data, session_id)

        if result.status in TERMINAL_SESSION_STATES and result.result is not None:
            result.result.summary = self._fetch_summary(session_id)

        return result

    def send_message(self, session_id: str, text: str) -> None:
        """Send a message to unblock a BLOCKED session.

        run=true is critical — without it the agent loop does NOT resume.
        """
        body = {
            "role": "user",
            "content": [{"type": "text", "text": text}],
            "run": True,
        }
        resp = self._http.post(
            f"/api/v1/app-conversations/{session_id}/send-message", json=body
        )
        resp.raise_for_status()

    def list_sessions(self) -> list[str]:
        resp = self._http.get("/api/v1/app-conversations/search")
        resp.raise_for_status()
        return [item["id"] for item in resp.json().get("items", [])]

    def cancel_session(self, session_id: str) -> None:
        """Terminate a session. Stashes accumulated cost before DELETE.

        Verified: GET after DELETE returns an empty body, so cost must be
        read and stashed here — it cannot be recovered post-delete.
        """
        try:
            item = self._fetch_conversation_state(session_id)
            cost = float(
                (item.get("metrics") or {}).get("accumulated_cost", 0.0)
            ) if item else 0.0
        except Exception:
            cost = 0.0
        self._cancelled_costs[session_id] = cost

        try:
            resp = self._http.delete(f"/api/v1/app-conversations/{session_id}")
            resp.raise_for_status()
        except Exception:
            _log.warning(
                "DELETE /api/v1/app-conversations/%s failed; cost stash retained",
                session_id,
            )

    # ------------------------------------------------------------------
    # Parsing helpers (extracted for unit-testability — tests feed fixture
    # dicts directly without touching HTTP)
    # ------------------------------------------------------------------

    def _fetch_conversation_state(self, session_id: str) -> Optional[dict]:
        """Return the conversation's status dict, trying single-GET first.

        GET /api/v1/app-conversations/{id} is faster and works when available,
        but intermittently returns HTTP 200 with an empty body — even after the
        conversation is finished (verified).  On empty/non-JSON body, transparently
        fall back to /search and filter by id.  Returns None if neither source has
        the conversation (transient; caller should return RUNNING and retry).
        """
        resp = self._http.get(f"/api/v1/app-conversations/{session_id}")
        resp.raise_for_status()
        data = self._safe_json(resp)
        if data is not None:
            return data

        # Single-GET returned empty/non-JSON — fall back to the search list.
        resp = self._http.get("/api/v1/app-conversations/search")
        resp.raise_for_status()
        search_data = self._safe_json(resp)
        if search_data is None:
            return None
        return next(
            (item for item in search_data.get("items", []) if item["id"] == session_id),
            None,
        )

    @staticmethod
    def _safe_json(resp: httpx.Response) -> Optional[dict]:
        """Return parsed JSON or None if the body is empty or not valid JSON.

        The real OpenHands server returns HTTP 200 with an empty body in two
        cases: immediately after create_session (status record not yet written)
        and after DELETE.  Callers must treat None as a transient condition.
        """
        if not resp.content:
            return None
        try:
            return resp.json()
        except Exception:
            return None

    def _build_session_status(self, data: dict, session_id: str) -> SessionStatus:
        """Parse GET /api/v1/app-conversations/{id} response into SessionStatus.

        Sandbox liveness takes priority over execution_status: a MISSING sandbox
        means the container was evicted; no trustworthy result can be returned.
        summary is left empty ("") for terminal states and filled by get_session
        via _fetch_summary.
        """
        # Sandbox gate — checked before execution_status
        sandbox_status = data.get("sandbox_status") or ""
        if not sandbox_status or sandbox_status == "MISSING":
            return SessionStatus(
                status=SessionState.TIMED_OUT,
                result=AgentResult(
                    summary="Sandbox unavailable",
                    files_touched=[],
                    cost_units=float(
                        (data.get("metrics") or {}).get("accumulated_cost", 0.0)
                    ),
                    failure_category=FailureCategory.TIMED_OUT,
                ),
            )

        raw_status = data["execution_status"]
        if raw_status not in _EXECUTION_STATUS_MAP:
            raise ValueError(f"Unmapped OpenHands execution_status: {raw_status!r}")
        state = _EXECUTION_STATUS_MAP[raw_status]

        cost_units = float(
            (data.get("metrics") or {}).get("accumulated_cost", 0.0)
        )

        if state not in TERMINAL_SESSION_STATES:
            return SessionStatus(status=state)

        pr_numbers: list = data.get("pr_number") or []
        repo = self._session_repos.get(session_id, "")
        pr_url: Optional[str] = (
            f"https://github.com/{repo}/pull/{pr_numbers[0]}"
            if pr_numbers and repo
            else None
        )

        failure_category: Optional[FailureCategory] = None
        if state == SessionState.FAILED:
            failure_category = _EXECUTION_STATUS_FAILURE_CATEGORY.get(raw_status)
        elif state == SessionState.TIMED_OUT:
            failure_category = FailureCategory.TIMED_OUT

        return SessionStatus(
            status=state,
            result=AgentResult(
                summary="",  # filled in by get_session via _fetch_summary
                files_touched=[],
                cost_units=cost_units,
                pr_url=pr_url,
                failure_category=failure_category,
            ),
        )

    def _extract_summary(self, data: dict) -> str:
        """Parse GET /api/v1/conversation/{id}/events/search into a summary string.

        Scans items in reverse; returns llm_message.content[0].text of the last
        agent MessageEvent. Returns a fallback string on any failure.
        """
        try:
            items = data.get("items", [])
            for event in reversed(items):
                if event.get("source") == "agent" and event.get("kind") == "MessageEvent":
                    return event["llm_message"]["content"][0]["text"]
        except Exception:
            pass
        return "No summary available"

    def _fetch_summary(self, session_id: str) -> str:
        """Best-effort HTTP call to fetch events and extract summary."""
        try:
            resp = self._http.get(
                f"/api/v1/conversation/{session_id}/events/search"
            )
            resp.raise_for_status()
            return self._extract_summary(resp.json())
        except Exception:
            return "No summary available"
