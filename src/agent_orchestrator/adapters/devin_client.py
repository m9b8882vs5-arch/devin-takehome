from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import httpx

from agent_orchestrator.domain.agent_client import AgentClient
from agent_orchestrator.domain.types import (
    AgentResult,
    FailureCategory,
    SessionState,
    SessionStatus,
    Task,
)

_log = logging.getLogger(__name__)

_REQUEST_TIMEOUT_S = 30.0


def _build_session_status(data: dict) -> SessionStatus:
    """Pure function: map a Devin session dict → SessionStatus.

    CRITICAL: judge completion by pull_requests FIRST — never by status literal.
    Verified: a session with a merged PR still reports status="running",
    status_detail="waiting_for_user". Devin does NOT self-terminate.

    Observed Devin status values (verified via live probing + live run):
      status ∈ {"claimed", "running", "exit"}
      status_detail ∈ {null, "waiting_for_user"}

    Priority order:
      pull_requests non-empty → SUCCEEDED  (pr_state: merged/open/closed)
      status == "exit"        → TIMED_OUT  (cancelled/terminated, no output)
      status_detail == "waiting_for_user" → BLOCKED  (paused, no output yet)
      status ∈ {"claimed", "running"} → RUNNING
        "claimed" = just-created/pre-running (observed live on first poll after
        create_session); semantically identical to "running" for the poller.
      else                    → raise ValueError  (no silent default)

    Cost is always None at completion — acus_consumed is unreliable (verified:
    reads 0.0 even for ~$2.5 sessions). Settled cost is fetched separately via
    DevinAgentClient.get_settled_cost() after the nightly billing cycle.
    """
    pull_requests = data.get("pull_requests") or []
    status = data["status"]
    status_detail = data.get("status_detail")

    if pull_requests:
        pr = pull_requests[0]
        pr_url = pr.get("pr_url")
        pr_state = pr.get("pr_state", "unknown")
        summary = data.get("structured_output") or f"PR {pr_state}: {pr_url}"
        return SessionStatus(
            status=SessionState.SUCCEEDED,
            result=AgentResult(
                summary=summary,
                files_touched=[],
                cost_units=None,  # pending nightly settlement via get_settled_cost()
                pr_url=pr_url,
            ),
        )

    if status == "exit":
        summary = data.get("structured_output") or "Session ended without producing a PR"
        return SessionStatus(
            status=SessionState.TIMED_OUT,
            result=AgentResult(
                summary=summary,
                files_touched=[],
                cost_units=None,  # pending nightly settlement via get_settled_cost()
                failure_category=FailureCategory.TIMED_OUT,
            ),
        )

    if status_detail == "waiting_for_user":
        return SessionStatus(status=SessionState.BLOCKED)

    if status in ("running", "claimed"):
        return SessionStatus(status=SessionState.RUNNING)

    raise ValueError(f"Unmapped Devin status/detail: {status!r}/{status_detail!r}")


@dataclass
class DevinAgentClient(AgentClient):
    """Production adapter for the Devin API (v3, org-scoped).

    Auth: Authorization: Bearer <api_key> (key has prefix cog_).
    All session endpoints: /v3/organizations/{org_id}/sessions/...

    Credentials default to DEVIN_API_KEY / DEVIN_ORG_ID env vars.
    Pass explicitly in tests: DevinAgentClient(api_key=..., org_id=...).

    Cost design: acus_consumed on the session object is unreliable (verified
    0.0 for a ~$2.5 session). get_session() always returns cost_units=None.
    Call get_settled_cost(session_id) after the nightly PST billing cycle
    (08:00 UTC) to back-fill the actual cost. A future CostBackfiller component
    will do this automatically; it is not part of the core AgentClient interface.
    """

    api_key: str = field(default_factory=lambda: os.environ["DEVIN_API_KEY"])
    org_id: str = field(default_factory=lambda: os.environ["DEVIN_ORG_ID"])
    base_url: str = "https://api.devin.ai"

    def __post_init__(self) -> None:
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=_REQUEST_TIMEOUT_S,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        self._sessions_base = f"/v3/organizations/{self.org_id}/sessions"

    def _sessions_url(self, *parts: str) -> str:
        if parts:
            return self._sessions_base + "/" + "/".join(parts)
        return self._sessions_base

    # ------------------------------------------------------------------
    # AgentClient interface (unchanged from other adapters)
    # ------------------------------------------------------------------

    def create_session(self, task: Task) -> str:
        """POST a new session. Returns session_id (field name is session_id, not id)."""
        resp = self._http.post(
            self._sessions_url(),
            json={"prompt": f"{task.title}\n\n{task.description}"},
        )
        resp.raise_for_status()
        return resp.json()["session_id"]

    def get_session(self, session_id: str) -> SessionStatus:
        resp = self._http.get(self._sessions_url(session_id))
        resp.raise_for_status()
        return _build_session_status(resp.json())

    def send_message(self, session_id: str, text: str) -> None:
        """Send a message to a BLOCKED session. Field name 'message' is verified."""
        resp = self._http.post(
            self._sessions_url(session_id, "messages"),
            json={"message": text},
        )
        resp.raise_for_status()

    def list_sessions(self) -> list[str]:
        resp = self._http.get(self._sessions_url())
        resp.raise_for_status()
        return [item["session_id"] for item in resp.json().get("items", [])]

    def cancel_session(self, session_id: str) -> None:
        """DELETE the session. Devin transitions to status='exit' after this.

        No cost stash needed: GET after DELETE returns the exit state naturally,
        and cost is always None at cancellation time (pending nightly settlement).
        """
        try:
            resp = self._http.delete(self._sessions_url(session_id))
            resp.raise_for_status()
        except Exception:
            _log.warning("DELETE sessions/%s failed; session may still be running", session_id)

    # ------------------------------------------------------------------
    # Devin-specific: settled cost (NOT part of AgentClient interface)
    # ------------------------------------------------------------------

    def get_settled_cost(self, session_id: str) -> Optional[float]:
        """Return settled ACU cost from the daily consumption endpoint.

        Returns None when data is not yet settled (total_acus=0.0 and
        consumption_by_date=[]), to preserve the "missing != zero" invariant.
        A future CostBackfiller will call this after 08:00 UTC to back-fill
        result_cost_units for completed Devin sessions.

        # TODO: consumption data source is under verification — currently
        # returns total_acus=0.0 with empty consumption_by_date under this
        # org plan. Confirmed to be a settlement-delay issue (pending data
        # after the next PST midnight = 08:00 UTC).
        #
        # NOTE: session_id may require a "devin-" prefix alias per Devin docs.
        # The endpoint is tried as-is; if results are consistently empty, try
        # prepending "devin-" to the session_id.
        """
        try:
            resp = self._http.get(
                f"/v3/organizations/{self.org_id}/consumption/daily/sessions/{session_id}"
            )
            resp.raise_for_status()
            data = resp.json()
            total = data.get("total_acus") or 0.0
            by_date = data.get("consumption_by_date") or []
            if total == 0.0 and not by_date:
                return None  # pending settlement — not a true zero
            return float(total)
        except Exception:
            return None
