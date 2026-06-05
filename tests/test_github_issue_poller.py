from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_orchestrator.event_injector import EventInjector
from agent_orchestrator.github_issue_poller import (
    GitHubIssuePoller,
    GitHubIssuePollerConfig,
)
from agent_orchestrator.persistence.repository import Repository

FIXTURES = Path(__file__).parent / "fixtures" / "github"


def _load(name: str) -> list[dict]:
    return json.loads((FIXTURES / name).read_text())


def _single_page_fetcher(items: list[dict]):
    """PageFetcher that serves all items on page 1, empty on subsequent pages."""
    def fetch(page: int) -> tuple[list[dict], bool]:
        return (items, False) if page == 1 else ([], False)
    return fetch


def _make_poller(
    fixture_name: str, **config_kwargs
) -> tuple[GitHubIssuePoller, Repository]:
    repo = Repository()
    repo.initialize()
    config = GitHubIssuePollerConfig(
        owner="owner", repo="testrepo", token="tok_test", **config_kwargs
    )
    return (
        GitHubIssuePoller(
            config=config,
            injector=EventInjector(repo),
            page_fetcher=_single_page_fetcher(_load(fixture_name)),
        ),
        repo,
    )


# ── tick() ────────────────────────────────────────────────────────────────────

class TestTick:
    def test_new_issues_are_injected(self):
        poller, repo = _make_poller("labeled_issues.json")
        count = poller.tick()
        assert count == 2
        assert repo.get_task_by_idempotency_key("github:owner/testrepo#42") is not None
        assert repo.get_task_by_idempotency_key("github:owner/testrepo#43") is not None

    def test_idempotency_second_tick_returns_zero(self):
        poller, _ = _make_poller("labeled_issues.json")
        assert poller.tick() == 2
        assert poller.tick() == 0  # all already known

    def test_empty_response_is_noop(self):
        poller, _ = _make_poller("empty_response.json")
        assert poller.tick() == 0

    def test_pr_entries_are_filtered(self):
        poller, repo = _make_poller("mixed_with_pr.json")
        count = poller.tick()
        assert count == 1
        assert repo.get_task_by_idempotency_key("github:owner/testrepo#10") is not None
        assert repo.get_task_by_idempotency_key("github:owner/testrepo#11") is None


# ── issue → Task mapping ──────────────────────────────────────────────────────

class TestIssueToTaskMapping:
    _BASE_ISSUE: dict = {
        "number": 42,
        "title": "Fix memory leak",
        "body": "Detailed description.",
        "html_url": "https://github.com/owner/testrepo/issues/42",
        "state": "open",
        "labels": [{"name": "devin-fix"}],
    }

    def _poller(self, **config_kwargs) -> GitHubIssuePoller:
        repo = Repository()
        repo.initialize()
        config = GitHubIssuePollerConfig(
            owner="owner", repo="testrepo", token="tok", **config_kwargs
        )
        return GitHubIssuePoller(
            config=config,
            injector=EventInjector(repo),
            page_fetcher=lambda p: ([], False),
        )

    def _issue(self, **overrides) -> dict:
        return {**self._BASE_ISSUE, **overrides}

    def test_idempotency_key_format(self):
        task = self._poller()._issue_to_task(self._issue())
        assert task.idempotency_key == "github:owner/testrepo#42"

    def test_repo_field(self):
        task = self._poller()._issue_to_task(self._issue())
        assert task.repo == "owner/testrepo"

    def test_issue_id_is_string(self):
        task = self._poller()._issue_to_task(self._issue())
        assert task.issue_id == "42"

    def test_title_preserved(self):
        task = self._poller()._issue_to_task(self._issue())
        assert task.title == "Fix memory leak"

    def test_description_contains_body_and_url(self):
        task = self._poller()._issue_to_task(self._issue())
        assert "Detailed description." in task.description
        assert "https://github.com/owner/testrepo/issues/42" in task.description

    def test_default_issue_type_is_bug(self):
        task = self._poller()._issue_to_task(self._issue())
        assert task.issue_type == "bug"

    def test_devin_deps_label_maps_to_dependency(self):
        issue = self._issue(labels=[{"name": "devin-fix"}, {"name": "devin-deps"}])
        task = self._poller()._issue_to_task(issue)
        assert task.issue_type == "dependency"

    def test_devin_quality_label_maps_to_code_quality(self):
        issue = self._issue(labels=[{"name": "devin-fix"}, {"name": "devin-quality"}])
        task = self._poller()._issue_to_task(issue)
        assert task.issue_type == "code_quality"

    def test_null_body_does_not_crash(self):
        task = self._poller()._issue_to_task(self._issue(body=None))
        assert "Issue body:" in task.description

    def test_custom_default_issue_type(self):
        poller = self._poller(default_issue_type="security")
        task = poller._issue_to_task(self._issue())
        assert task.issue_type == "security"


# ── config ────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_from_env_reads_token(self, monkeypatch):
        monkeypatch.setenv("GITHUB_TOKEN", "tok_env_123")
        config = GitHubIssuePollerConfig.from_env("owner", "repo")
        assert config.token == "tok_env_123"

    def test_from_env_raises_when_token_missing(self, monkeypatch):
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        with pytest.raises(KeyError):
            GitHubIssuePollerConfig.from_env("owner", "repo")


# ── pagination ────────────────────────────────────────────────────────────────

class TestPagination:
    def _make_poller_with_fetcher(self, fetcher, **config_kwargs) -> tuple[GitHubIssuePoller, Repository]:
        repo = Repository()
        repo.initialize()
        config = GitHubIssuePollerConfig(owner="o", repo="r", token="tok", **config_kwargs)
        return (
            GitHubIssuePoller(config=config, injector=EventInjector(repo), page_fetcher=fetcher),
            repo,
        )

    def test_stops_when_has_next_is_false(self):
        call_log: list[int] = []

        def fetcher(page: int) -> tuple[list[dict], bool]:
            call_log.append(page)
            return [], False

        poller, _ = self._make_poller_with_fetcher(fetcher)
        poller.tick()
        assert call_log == [1]

    def test_follows_next_page(self):
        page1 = [{
            "number": 1, "title": "A", "body": "", "state": "open",
            "html_url": "https://github.com/o/r/issues/1",
            "labels": [{"name": "devin-fix"}],
        }]
        page2 = [{
            "number": 2, "title": "B", "body": "", "state": "open",
            "html_url": "https://github.com/o/r/issues/2",
            "labels": [{"name": "devin-fix"}],
        }]

        def fetcher(page: int) -> tuple[list[dict], bool]:
            return (page1, True) if page == 1 else (page2, False)

        poller, repo = self._make_poller_with_fetcher(fetcher)
        count = poller.tick()
        assert count == 2
        assert repo.get_task_by_idempotency_key("github:o/r#1") is not None
        assert repo.get_task_by_idempotency_key("github:o/r#2") is not None

    def test_respects_max_pages(self):
        """Poller stops after config.max_pages even when fetcher claims has_next=True."""
        call_log: list[int] = []

        def fetcher(page: int) -> tuple[list[dict], bool]:
            call_log.append(page)
            return [], True  # always claims more pages

        poller, _ = self._make_poller_with_fetcher(fetcher, max_pages=3)
        poller.tick()
        assert call_log == [1, 2, 3]
