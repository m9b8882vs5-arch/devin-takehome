"""Flask test-client tests for the dashboard server."""
from __future__ import annotations

import pytest

from agent_orchestrator.dashboard.server import create_app
from agent_orchestrator.persistence.repository import Repository

# seed.py is in tests/ and on pythonpath via pyproject.toml
from seed import seed_database_into


@pytest.fixture
def app():
    repo = Repository(":memory:")
    repo.initialize()
    seed_database_into(repo, seed=42)
    return create_app(repo)


@pytest.fixture
def client(app):
    return app.test_client()


def test_index_returns_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Orchestrator Dashboard" in resp.data
    assert b"text/html" in resp.content_type.encode()


def test_metrics_endpoint_returns_200_json(client):
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    assert resp.content_type == "application/json"


def test_metrics_json_contains_all_groups(client):
    data = client.get("/api/metrics").get_json()
    assert "task_counts" in data
    assert "in_flight_count" in data
    assert "throughput" in data
    assert "outcome_breakdown" in data
    assert "failure_taxonomy" in data
    assert "retry_effectiveness" in data
    assert "cost_summary" in data
    assert "cycle_time" in data
    assert "human_hours_saved" in data
    assert "computed_at" in data


def test_metrics_task_counts_has_all_statuses(client):
    tc = client.get("/api/metrics").get_json()["task_counts"]
    for key in ("queued", "dispatched", "blocked", "needs_review", "succeeded", "dead_letter"):
        assert key in tc, f"missing key: {key}"


def test_metrics_outcome_breakdown_nonzero(client):
    ob = client.get("/api/metrics").get_json()["outcome_breakdown"]
    assert ob["succeeded"] > 0
    assert ob["needs_review"] > 0
    assert ob["dead_letter"] > 0


def test_metrics_window_seconds_param(client):
    """window_seconds query param is accepted and changes throughput window."""
    resp = client.get("/api/metrics?window_seconds=7200")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["throughput"]["window_seconds"] == 7200.0


def test_metrics_failure_taxonomy_is_list(client):
    tax = client.get("/api/metrics").get_json()["failure_taxonomy"]
    assert isinstance(tax, list)
    assert len(tax) > 0
    assert all("category" in item and "count" in item for item in tax)
