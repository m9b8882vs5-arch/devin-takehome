"""
End-to-end: the REAL orchestrator (dispatcher + poller) driving REAL OpenHands.
Same orchestrator code as the mock e2e tests — only the AgentClient implementation changes.
Run from project root, venv active, OpenHands server up on :3000.
"""
import time
from datetime import datetime, timezone

from agent_orchestrator.adapters.openhands_client import OpenHandsAgentClient
from agent_orchestrator.persistence.repository import Repository
from agent_orchestrator.orchestrator.config import OrchestratorConfig
from agent_orchestrator.orchestrator.dispatcher import Dispatcher
from agent_orchestrator.orchestrator.poller import Poller
from agent_orchestrator.event_injector import EventInjector
from agent_orchestrator.domain.types import Task, TaskStatus, TERMINAL_TASK_STATUSES
from agent_orchestrator.metrics.service import MetricsService


def main():
    # ---- the ONLY line that differs from a mock run: the client implementation ----
    client = OpenHandsAgentClient()
    # -------------------------------------------------------------------------------

    repo = Repository("e2e_openhands.db")   # a real file so the dashboard can read it after
    repo.initialize()

    # real-agent tasks take minutes; give generous timeouts so the poller doesn't kill them
    config = OrchestratorConfig(
        max_concurrency=2,
        session_timeout=__import__("datetime").timedelta(minutes=10),
        blocked_timeout=__import__("datetime").timedelta(minutes=10),
        retry_delay=__import__("datetime").timedelta(seconds=5),
    )

    dispatcher = Dispatcher(agent_client=client, repo=repo, config=config)
    poller = Poller(agent_client=client, repo=repo, config=config)
    injector = EventInjector(repo=repo)

    # inject one real task
    task = injector.inject(Task(
        idempotency_key=f"e2e:{int(time.time())}",
        repo="",
        issue_id="e2e-1",
        issue_type="smoke",
        title="Create a file called orchestrated.txt",
        description="Create a file named orchestrated.txt in the workspace containing the line: driven by the orchestrator. Then stop.",
    ))
    print(f"injected task {task.id}  status={repo.get_task(task.id).status.value}")

    print("\n=== ticking dispatcher + poller (same loops as the mock tests) ===")
    deadline = time.monotonic() + 600  # 10 min
    last = None
    while time.monotonic() < deadline:
        now = datetime.now(timezone.utc)
        dispatcher.tick(now)
        poller.tick(now)

        t = repo.get_task(task.id)
        attempts = repo.list_attempts_for_task(task.id)
        active = repo.list_active_attempts()
        snapshot = (t.status.value, len(attempts), len(active))
        if snapshot != last:
            ts = now.strftime("%H:%M:%S")
            sid = attempts[0].session_id if attempts else "—"
            print(f"[{ts}] task={t.status.value:<12} attempts={len(attempts)} active={len(active)} session={sid}")
            last = snapshot

        if t.status in TERMINAL_TASK_STATUSES:
            break
        time.sleep(3)

    # ---- prove the result is actually persisted, with real cost ----
    print("\n=== final state from DB ===")
    t = repo.get_task(task.id)
    print(f"task status   : {t.status.value}")
    for a in repo.list_attempts_for_task(task.id):
        print(f"attempt       : status={a.status.value} cost=${a.cost_units:.6f} "
              f"pr={a.result.pr_url if a.result else None}")

    print("\n=== metrics (what the dashboard reads) ===")
    svc = MetricsService(repo)
    cs = svc.cost_summary()
    print(f"total_cost_units : ${cs.total_cost_units:.6f}")
    print(f"successful_prs   : {cs.successful_pr_count}")
    print(f"cost_per_pr      : {cs.cost_per_pr}")
    print("\nDB written to e2e_openhands.db — point the dashboard at it to see this live.")


if __name__ == "__main__":
    main()
