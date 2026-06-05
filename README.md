# Agent Orchestrator

An event-driven automation that remediates GitHub issues using the Devin API. When an issue is labeled `devin-fix`, the system dispatches it to Devin to fix and open a pull request, while providing cross-session observability and cost tracking. Devin is the worker primitive; this system is the control plane that orchestrates it.

## The problem

Every engineering org carries a backlog of small, known-fixable issues — minor bugs, missing type hints, dependency bumps — that quietly consume senior-engineer time. These are exactly the tasks worth handing to an agent. This system turns a labeled GitHub issue into a delivered, human-reviewable PR, and gives an engineering leader visibility into what worked, what's waiting on a human, and what it cost.

## Quick start

### View the dashboard (no credentials needed)

The repo bundles a database from a real run (two issues fixed, two PRs opened). To see it:

```bash
docker compose up dashboard
```

Then open http://localhost:8080

(Host port 8080 is used to avoid the macOS AirPlay Receiver, which occupies port 5000 by default. The dashboard runs on port 5000 inside the container.)

### Run the full pipeline against live Devin (optional, spends ACU)

This discovers labeled issues on GitHub and drives real Devin sessions, which consumes Devin ACU and requires your own credentials.

1. Copy the env template and fill in your values:
```bash
   cp .env.example .env
   # edit .env: DEVIN_API_KEY, DEVIN_ORG_ID, GITHUB_TOKEN
```
2. Run the orchestrator:
```bash
   docker compose run --rm orchestrator
```

### Run locally (without Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
# main entry point (requires the env vars above):
python devin_demo.py
# dashboard:
python -m agent_orchestrator.dashboard.server --db devin_demo.db
```
## Testing

The parsing and orchestration logic is covered by offline unit tests (run with `pytest`), using fixtures captured from real agent API responses — no live agent or ACU needed for the test suite. Live Devin is exercised only for final end-to-end verification.

```bash
pip install -e ".[dev]"
pytest
```