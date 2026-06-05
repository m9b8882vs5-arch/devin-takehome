from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable

import httpx

from agent_orchestrator.domain.types import Task
from agent_orchestrator.event_injector import EventInjector

_log = logging.getLogger(__name__)

_GITHUB_API = "https://api.github.com"

# (page_number) -> (issues, has_next_page)
PageFetcher = Callable[[int], tuple[list[dict], bool]]


@dataclass
class GitHubIssuePollerConfig:
    owner: str
    repo:  str
    token: str
    label: str = "devin-fix"
    default_issue_type: str = "bug"
    max_pages: int = 10
    # Secondary label → issue_type; first match wins.
    # Keeps the dashboard's issue-type breakdown meaningful across label classes.
    issue_type_labels: dict[str, str] = field(default_factory=lambda: {
        "devin-deps":    "dependency",
        "devin-quality": "code_quality",
    })

    @classmethod
    def from_env(cls, owner: str, repo: str, **kwargs) -> GitHubIssuePollerConfig:
        """Build config from environment. Raises KeyError if GITHUB_TOKEN is unset."""
        return cls(owner=owner, repo=repo, token=os.environ["GITHUB_TOKEN"], **kwargs)


def make_github_page_fetcher(config: GitHubIssuePollerConfig) -> PageFetcher:
    """Production page fetcher: calls the GitHub REST API via httpx.

    Inject the result into GitHubIssuePoller; tests inject a fixture fetcher instead.
    """
    url = f"{_GITHUB_API}/repos/{config.owner}/{config.repo}/issues"
    headers = {
        "Authorization": f"Bearer {config.token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    def fetch(page: int) -> tuple[list[dict], bool]:
        resp = httpx.get(
            url,
            params={"labels": config.label, "state": "open", "per_page": 100, "page": page},
            headers=headers,
            timeout=15.0,
        )
        resp.raise_for_status()

        remaining = int(resp.headers.get("X-RateLimit-Remaining", 1000))
        if remaining < 10:
            # Rate-limit cutoff is SAFE: open issues with the label remain visible
            # on the next tick; idempotency_key dedup means already-processed
            # issues are no-ops. No issue is permanently skipped.
            _log.warning(
                "GitHub rate limit nearly exhausted (remaining=%d); "
                "stopping page fetch — remaining issues will be picked up next tick",
                remaining,
            )
            return resp.json(), False

        has_next = 'rel="next"' in resp.headers.get("Link", "")
        return resp.json(), has_next

    return fetch


@dataclass
class GitHubIssuePoller:
    """Polls a GitHub repo for labeled issues and injects them as Tasks.

    Deduplication is handled entirely by EventInjector's idempotency_key path:
    re-seeing a labeled issue on subsequent ticks hits sqlite3.IntegrityError,
    which EventInjector catches and resolves to the existing task — no parallel
    seen-set needed.

    page_fetcher is injectable so all tests run offline with fixture data.
    Use make_github_page_fetcher(config) for production.
    """

    config:       GitHubIssuePollerConfig
    injector:     EventInjector
    page_fetcher: PageFetcher

    def tick(self) -> int:
        """Fetch open labeled issues and inject any new ones as Tasks.

        Returns the count of newly created Tasks (0 when all were already known).
        Bounded to config.max_pages (default 10); for small repos a single page
        of 100 issues is sufficient in practice. Stops early when has_next=False.
        """
        injected = 0
        for page in range(1, self.config.max_pages + 1):
            items, has_next = self.page_fetcher(page)
            for item in items:
                # GitHub's issues endpoint returns PRs alongside real issues.
                # Items with a "pull_request" key are PRs — skip them.
                if "pull_request" in item:
                    continue
                task = self._issue_to_task(item)
                result = self.injector.inject(task)
                if result.id == task.id:
                    injected += 1
                    _log.info(
                        "Injected task for %s/%s#%s: %s",
                        self.config.owner, self.config.repo,
                        item["number"], item["title"],
                    )
            if not has_next:
                break
        return injected

    def run(self, tick_interval_s: float = 60.0) -> None:
        """Block forever, ticking on the given interval. Call from a thread.

        Failing ticks are logged and swallowed so transient network errors or
        GitHub outages do not kill the poller permanently.
        """
        while True:
            try:
                count = self.tick()
                if count:
                    _log.info("GitHubIssuePoller: %d new task(s) injected this tick", count)
            except Exception:
                _log.exception("Error in GitHubIssuePoller tick; will retry next interval")
            time.sleep(tick_interval_s)

    def _issue_to_task(self, issue: dict) -> Task:
        number   = issue["number"]
        title    = issue["title"]
        body     = issue.get("body") or ""
        html_url = issue["html_url"]
        owner    = self.config.owner
        repo     = self.config.repo

        return Task(
            idempotency_key = f"github:{owner}/{repo}#{number}",
            repo            = f"{owner}/{repo}",
            issue_id        = str(number),
            issue_type      = self._resolve_issue_type(issue),
            title           = title,
            description     = (
                f"Fix the following GitHub issue in {owner}/{repo}.\n\n"
                f"Title: {title}\n\n"
                f"Issue body:\n{body}\n\n"
                f"Issue URL: {html_url}"
            ),
        )

    def _resolve_issue_type(self, issue: dict) -> str:
        """Map secondary labels to issue_type; fall back to config.default_issue_type.

        First label name matching config.issue_type_labels wins, allowing
        e.g. devin-deps→dependency and devin-quality→code_quality to coexist.
        """
        for label in issue.get("labels", []):
            name = label["name"] if isinstance(label, dict) else str(label)
            if name in self.config.issue_type_labels:
                return self.config.issue_type_labels[name]
        return self.config.default_issue_type
