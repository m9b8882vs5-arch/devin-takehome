"""
Real Devin demo — full event-driven chain driving REAL Devin on live GitHub.

  live GitHub (issues #2, #3 labeled devin-fix)
    -> GitHubIssuePoller (real fetcher) -> inject Tasks
    -> Dispatcher -> DevinAgentClient (REAL Devin, spends ACU)
    -> Poller (tracks sessions, completion judged by pull_requests)
    -> Repository / MetricsService / dashboard

PRs are NOT auto-merged (human-as-arbiter).
Env required: DEVIN_API_KEY, DEVIN_ORG_ID, GITHUB_TOKEN.
Run from project root, venv active:  python3 devin_demo.py
"""
import time
from datetime import datetime, timezone, timedelta

from agent_orchestrator.persistence.repository import Repository
from agent_orchestrator.event_injector import EventInjector
from agent_orchestrator.github_issue_poller import (
    GitHubIssuePoller, GitHubIssuePollerConfig, make_github_page_fetcher,
)
from agent_orchestrator.adapters.devin_client import DevinAgentClient
from agent_orchestrator.orchestrator.config import OrchestratorConfig
from agent_orchestrator.orchestrator.dispatcher import Dispatcher
from agent_orchestrator.orchestrator.poller import Poller
from agent_orchestrator.domain.types import TaskStatus
from agent_orchestrator.metrics.service import MetricsService

NON_TERMINAL = (
    TaskStatus.QUEUED,
    TaskStatus.DISPATCHED,
    TaskStatus.BLOCKED,
    TaskStatus.NEEDS_REVIEW,
)


def main():
    db_path = "devin_demo.db"
    repo = Repository(db_path)
    repo.initialize()
    injector = EventInjector(repo=repo)

    # ---- event source: real GitHub poller ----
    gh_config = GitHubIssuePollerConfig.from_env(
        owner="m9b8882vs5-arch", repo="superset")
    gh_poller = GitHubIssuePoller(
        config=gh_config,
        injector=injector,
        page_fetcher=make_github_page_fetcher(gh_config),
    )

    # ---- orchestrator driving REAL Devin ----
    client = DevinAgentClient()  # reads DEVIN_API_KEY / DEVIN_ORG_ID from env
    oc = OrchestratorConfig(
        max_concurrency=2,
        session_timeout=timedelta(minutes=30),   # real Devin work is slow
        blocked_timeout=timedelta(minutes=30),
        retry_delay=timedelta(seconds=30),
    )
    dispatcher = Dispatcher(agent_client=client, repo=repo, config=oc)
    poller = Poller(agent_client=client, repo=repo, config=oc)

    # ---- step 1: discover labeled issues from live GitHub ----
    print("=== step 1: discover labeled issues (live GitHub) ===")
    injected = gh_poller.tick()
    print(f"injected {injected} task(s)")
    print(f"statuses: {repo.aggregate_task_status_counts()}")
    if injected == 0:
        print("!!! injected 0 — delete devin_demo.db (dedup) or check labels. Aborting.")
        return

    # ---- step 2+3: drive real Devin to completion ----
    print("\n=== step 2+3: driving REAL Devin (this spends ACU) ===")
    print("    (real Devin clones + edits + opens PRs; expect many minutes)")
    deadline = time.monotonic() + 60 * 45   # 45 min cap for 2 real sessions
    last = None
    while time.monotonic() < deadline:
        now = datetime.now(timezone.utc)
        dispatcher.tick(now)
        poller.tick(now)

        counts = repo.aggregate_task_status_counts()
        if counts != last:
            print(f"[{now.strftime('%H:%M:%S')}] {counts}")
            last = counts

        if len(repo.list_tasks_by_status(*NON_TERMINAL)) == 0:
            print("all tasks terminal")
            break
        time.sleep(10)   # poll Devin every 10s — not aggressive
    else:
        remaining = repo.list_tasks_by_status(*NON_TERMINAL)
        print(f"!!! time cap reached; still non-terminal: "
              f"{[(t.issue_id, t.status.value) for t in remaining]}")

    # ---- step 4: final state + metrics ----
    print("\n=== step 4: final state ===")
    terminal_and_active = repo.list_tasks_by_status(
        TaskStatus.SUCCEEDED, TaskStatus.BLOCKED,
        TaskStatus.NEEDS_REVIEW, TaskStatus.DEAD_LETTER,
    )
    for t in terminal_and_active:
        attempts = repo.list_attempts_for_task(t.id)
        for a in attempts:
            pr = a.result.pr_url if a.result else None
            cost = a.result.cost_units if a.result else None
            print(f"issue #{t.issue_id} [{t.issue_type}]: task={t.status.value} "
                  f"attempt={a.status.value} pr={pr} cost={cost}")

    print("\n=== metrics (dashboard view) ===")
    svc = MetricsService(repo)
    cs = svc.cost_summary()
    print(f"succeeded PRs   : {getattr(cs, 'successful_pr_count', '?')}")
    print(f"settled cost    : {getattr(cs, 'total_cost_units', '?')}")
    print(f"cost per PR     : {getattr(cs, 'cost_per_pr', '?')}")
    print(f"pending settle  : {getattr(cs, 'pending_cost_count', '?')}")

    print(f"\nDB: {db_path}")
    print(f"Dashboard: python3 -m agent_orchestrator.dashboard.server --db {db_path}")


if __name__ == "__main__":
    main()
