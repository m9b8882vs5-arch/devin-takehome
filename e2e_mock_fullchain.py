"""
Full event-driven chain on MOCK — zero ACU, zero network.

GitHub issue (fixture) -> GitHubIssuePoller.tick() -> Task injected
  -> Dispatcher.tick() -> MockAgentClient -> Poller.tick() -> terminal
  -> MetricsService / dashboard.

Proves the whole pipeline composes before spending a single Devin ACU.
Run from project root, venv active:  python e2e_mock_fullchain.py
"""
import json
import time
from datetime import datetime, timezone, timedelta

from agent_orchestrator.persistence.repository import Repository
from agent_orchestrator.event_injector import EventInjector
from agent_orchestrator.github_issue_poller import (
    GitHubIssuePoller, GitHubIssuePollerConfig,
)
from agent_orchestrator.adapters.mock_client import MockAgentClient
from agent_orchestrator.orchestrator.config import OrchestratorConfig
from agent_orchestrator.orchestrator.dispatcher import Dispatcher
from agent_orchestrator.orchestrator.poller import Poller
from agent_orchestrator.domain.types import TaskStatus
from agent_orchestrator.metrics.service import MetricsService


# Non-terminal statuses: while any task is in one of these, keep ticking.
# Adjust this tuple if your TaskStatus enum differs.
NON_TERMINAL = (
    TaskStatus.QUEUED,
    TaskStatus.DISPATCHED,
    TaskStatus.BLOCKED,
    TaskStatus.NEEDS_REVIEW,
)


def fixture_fetcher_from(path):
    """Return a PageFetcher serving a fixture on page 1, empty after.
    Must match the real fetcher signature: (page) -> (items, has_next)."""
    with open(path) as f:
        data = json.load(f)
    # labeled_issues.json may be a bare list of issues, or wrapped.
    items = data if isinstance(data, list) else data.get("items", data)

    def _fetch(page):
        if page == 1:
            return items, False
        return [], False

    return _fetch


def all_terminal(repo) -> bool:
    """True when no task remains in any non-terminal status."""
    return len(repo.list_tasks_by_status(*NON_TERMINAL)) == 0


def main():
    db_path = "e2e_mock_fullchain.db"
    repo = Repository(db_path)
    repo.initialize()

    injector = EventInjector(repo=repo)

    # ---- event source: GitHub poller fed by a FIXTURE (no network) ----
    gh_config = GitHubIssuePollerConfig(
        owner="m9b8882vs5-arch",
        repo="superset",
        token="fake-token-unused-with-fixture-fetcher",
    )
    gh_poller = GitHubIssuePoller(
        config=gh_config,
        injector=injector,
        page_fetcher=fixture_fetcher_from(
            "tests/fixtures/github/labeled_issues.json"
        ),
    )

    # ---- orchestrator: same code, MOCK agent ----
    client = MockAgentClient()
    oc = OrchestratorConfig(
        max_concurrency=3,
        session_timeout=timedelta(minutes=5),
        blocked_timeout=timedelta(minutes=5),
        retry_delay=timedelta(seconds=1),
    )
    dispatcher = Dispatcher(agent_client=client, repo=repo, config=oc)
    poller = Poller(agent_client=client, repo=repo, config=oc)

    # ---- step 1: GitHub poller discovers labeled issues, injects Tasks ----
    print("=== step 1: GitHub issue poller (fixture-fed) ===")
    injected = gh_poller.tick()
    print(f"first tick injected  : {injected} task(s)")
    again = gh_poller.tick()
    print(f"second tick injected : {again} (should be 0 — dedup via idempotency)")

    initial = repo.aggregate_task_status_counts()
    print(f"task statuses now    : {initial}")

    if injected == 0:
        print("\n!!! no tasks injected — check the fixture path/shape. Aborting.")
        return

    # ---- step 2+3: drive dispatcher + poller until all tasks terminal ----
    print("\n=== step 2+3: dispatcher + poller loop ===")
    deadline = time.monotonic() + 90
    last = None
    ticks = 0
    while time.monotonic() < deadline:
        now = datetime.now(timezone.utc)
        dispatcher.tick(now)
        poller.tick(now)
        ticks += 1

        counts = repo.aggregate_task_status_counts()
        if counts != last:
            print(f"[tick {ticks:>3}] {counts}")
            last = counts

        if all_terminal(repo):
            print(f"[tick {ticks:>3}] all tasks terminal")
            break
        time.sleep(0.5)
    else:
        print(f"!!! reached time cap after {ticks} ticks; not all tasks terminal")
        print(f"    remaining non-terminal: "
              f"{[ (t.id, t.status.value) for t in repo.list_tasks_by_status(*NON_TERMINAL) ]}")

    # ---- step 4: what the dashboard reads ----
    print("\n=== step 4: metrics (dashboard view) ===")
    svc = MetricsService(repo)

    counts = svc.task_counts_by_status()
    print(f"status counts   : {counts}")

    outcomes = svc.outcome_breakdown()
    print(f"outcomes        : {outcomes}")

    cs = svc.cost_summary()
    print(f"succeeded PRs   : {getattr(cs, 'successful_pr_count', '?')}")
    print(f"settled cost    : {getattr(cs, 'total_cost_units', '?')}")
    print(f"cost per PR     : {getattr(cs, 'cost_per_pr', '?')}")
    print(f"pending settle  : {getattr(cs, 'pending_cost_count', '?')}")

    print(f"\nDB written to {db_path}")
    print("Point the dashboard at it to see the full chain:")
    print(f"  python3 -m agent_orchestrator.dashboard.server --db {db_path}")


if __name__ == "__main__":
    main()
