"""Tests for the synthetic data seeder."""
from __future__ import annotations

import pytest

from agent_orchestrator.domain.types import FailureCategory
from agent_orchestrator.metrics.service import MetricsService
from agent_orchestrator.persistence.repository import Repository

# Import will fail until seed.py exists — that's expected.
from seed import seed_database_into


@pytest.fixture
def seeded_repo() -> Repository:
    repo = Repository(":memory:")
    repo.initialize()
    seed_database_into(repo, seed=42)
    return repo


def test_seeder_populates_all_three_outcome_buckets(seeded_repo):
    svc = MetricsService(seeded_repo)
    ob = svc.outcome_breakdown()
    assert ob.succeeded > 0,    "seeder must produce SUCCEEDED tasks"
    assert ob.needs_review > 0, "seeder must produce NEEDS_REVIEW tasks"
    assert ob.dead_letter > 0,  "seeder must produce DEAD_LETTER tasks"


def test_seeder_populates_all_five_failure_categories(seeded_repo):
    svc = MetricsService(seeded_repo)
    categories = {f.category for f in svc.failure_taxonomy()}
    # Seeder uses MockAgentClient which emits these five categories only;
    # AGENT_STUCK and AGENT_ERROR are OpenHands-adapter-specific.
    mock_categories = {
        FailureCategory.TEST_FAILURE.value,
        FailureCategory.DEPENDENCY_CONFLICT.value,
        FailureCategory.NEEDS_ARCHITECTURAL_DECISION.value,
        FailureCategory.MERGE_CONFLICT.value,
        FailureCategory.TIMED_OUT.value,
    }
    for expected_cat in mock_categories:
        assert expected_cat in categories, f"seeder must produce at least one {expected_cat} failure"


def test_seeder_produces_retry_successes(seeded_repo):
    svc = MetricsService(seeded_repo)
    rm = svc.retry_effectiveness()
    assert rm.retry_successes > 0, "seeder must include at least one task that succeeded after retry"


def test_seeder_produces_nonzero_cost(seeded_repo):
    svc = MetricsService(seeded_repo)
    cs = svc.cost_summary()
    assert cs.total_cost_units > 0
    assert cs.settled_pr_count > 0
    assert cs.cost_per_pr is not None


def test_seeder_produces_measurable_cycle_time(seeded_repo):
    svc = MetricsService(seeded_repo)
    ct = svc.cycle_time()
    assert ct.sample_count > 0
    assert ct.median_seconds is not None and ct.median_seconds > 0


def test_seeder_produces_in_flight_work(seeded_repo):
    svc = MetricsService(seeded_repo)
    assert svc.in_flight_count() > 0, "seeder must include at least one active attempt"


def test_seeder_is_reproducible(seeded_repo):
    """Same seed must produce identical MetricsService output."""
    repo2 = Repository(":memory:")
    repo2.initialize()
    seed_database_into(repo2, seed=42)
    svc1 = MetricsService(seeded_repo)
    svc2 = MetricsService(repo2)
    assert svc1.outcome_breakdown() == svc2.outcome_breakdown()
    assert svc1.cost_summary().total_cost_units == svc2.cost_summary().total_cost_units
