"""Keep one issue open while the main workflows are failing."""

import json
import os
from collections.abc import Iterator
from html import escape
from http.client import HTTPResponse
from pathlib import Path
from typing import TypedDict, cast
from urllib.parse import urlencode
from urllib.request import Request, urlopen

WORKFLOWS = {"ci.yml": "CI", "nightly.yml": "Nightly"}
FAILURES = {"failure", "timed_out", "startup_failure", "action_required"}
MARKER = "<!-- quoridor-main-failure -->"
BOT = "github-actions[bot]"


class Run(TypedDict):
    """Fields used from a workflow run."""

    id: int
    run_number: int
    run_attempt: int
    head_sha: str
    path: str
    conclusion: str | None


class Job(TypedDict):
    name: str
    conclusion: str | None


class MarkedBody(TypedDict):
    user: dict[str, str]
    body: str | None


class Issue(MarkedBody):
    number: int


class GitHub:
    """Call the repository's GitHub REST API."""

    def __init__(
        self, api_url: str, server_url: str, repository: str, token: str
    ) -> None:
        self.api_url: str = f"{api_url}/repos/{repository}"
        self.repo_url: str = f"{server_url}/{repository}"
        self.token: str = token

    def request(
        self, method: str, path: str, data: dict[str, str] | None = None
    ) -> object:
        """Send an API request and read its JSON response."""
        request = Request(
            f"{self.api_url}/{path}",
            data=None if data is None else json.dumps(data).encode(),
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            method=method,
        )
        with cast(HTTPResponse, urlopen(request, timeout=30)) as response:
            return cast(object, json.load(response))

    def pages(
        self, path: str, *, key: str | None = None, **query: str
    ) -> Iterator[object]:
        """Yield all entries from a paginated API list."""
        page = 1
        while True:
            params = urlencode({"per_page": 100, "page": page} | query)
            response = self.request("GET", f"{path}?{params}")
            entries = (
                cast(list[object], response)
                if key is None
                else cast(dict[str, list[object]], response)[key]
            )
            yield from entries
            if len(entries) < 100:
                return
            page += 1


def _run_order(run: Run) -> tuple[int, int]:
    return run["run_number"], run["run_attempt"]


def _workflow_file(run: Run) -> str:
    return run["path"].partition("@")[0].rsplit("/", 1)[-1]


def _latest_runs(api: GitHub, event_run: Run) -> dict[str, Run | None]:
    latest: dict[str, Run | None] = {}
    for workflow in WORKFLOWS:
        query = {"branch": "main", "per_page": 1}
        if workflow == "ci.yml":
            query["event"] = "push"
        path = f"actions/workflows/{workflow}/runs?{urlencode(query)}"
        result = cast(dict[str, list[Run]], api.request("GET", path))
        run = next(iter(result["workflow_runs"]), None)
        # The event can arrive before the list shows the completed attempt.
        if _workflow_file(event_run) == workflow and (
            run is None or _run_order(event_run) >= _run_order(run)
        ):
            run = event_run
        latest[workflow] = run
    return latest


def _has_marker(entry: MarkedBody, marker: str) -> bool:
    return (
        entry["user"]["login"] == BOT
        and marker in (entry["body"] or "").splitlines()
    )


def _attempt(run: Run) -> str:
    return f"{run['id']}/{run['run_attempt']}"


def _failure_text(api: GitHub, workflow: str, run: Run) -> str:
    attempt = _attempt(run)
    path = f"actions/runs/{run['id']}/attempts/{run['run_attempt']}"
    jobs = cast(Iterator[Job], api.pages(f"{path}/jobs", key="jobs"))
    names = [
        f"<code>{escape(job['name'])}</code>"
        for job in jobs
        if job["conclusion"] in FAILURES
    ]
    job_names = ", ".join(names) or "No failing job was reported."
    return (
        f"{WORKFLOWS[workflow]} failed on commit `{run['head_sha']}`.\n\n"
        f"Jobs: {job_names}\n\n"
        f"[Workflow run]({api.repo_url}/{path})\n\n"
        f"<!-- quoridor-failure {attempt} -->"
    )


def _report_failures(
    api: GitHub, issue: Issue | None, failures: dict[str, Run]
) -> None:
    if issue is None:
        reports = [
            _failure_text(api, name, run) for name, run in failures.items()
        ]
        _ = api.request(
            "POST",
            "issues",
            {
                "title": "A workflow failed on main",
                "body": "\n\n".join([MARKER, *reports]),
            },
        )
        return

    path = f"issues/{issue['number']}/comments"
    entries = [issue, *cast(Iterator[MarkedBody], api.pages(path))]
    for name, run in failures.items():
        marker = f"<!-- quoridor-failure {_attempt(run)} -->"
        if not any(_has_marker(entry, marker) for entry in entries):
            _ = api.request(
                "POST", path, {"body": _failure_text(api, name, run)}
            )


def _report_recovery(api: GitHub, issue: Issue, runs: list[Run]) -> None:
    path = f"issues/{issue['number']}"
    attempts = " ".join(_attempt(run) for run in runs)
    marker = f"<!-- quoridor-recovery {attempts} -->"
    comments = cast(Iterator[MarkedBody], api.pages(f"{path}/comments"))
    if not any(_has_marker(entry, marker) for entry in comments):
        _ = api.request(
            "POST",
            f"{path}/comments",
            {"body": f"CI and Nightly are green on main.\n\n{marker}"},
        )
    _ = api.request(
        "PATCH", path, {"state": "closed", "state_reason": "completed"}
    )


def reconcile(api: GitHub, event_run: Run) -> None:
    """Report failed attempts or close the issue after both workflows pass."""
    latest = _latest_runs(api, event_run)
    failures = {
        name: run
        for name, run in latest.items()
        if run is not None and run["conclusion"] in FAILURES
    }
    event_name = _workflow_file(event_run)
    event_latest = latest[event_name]
    if (
        event_run["conclusion"] in FAILURES
        and event_latest is not None
        and event_latest["conclusion"] != "success"
    ):
        _ = failures.setdefault(event_name, event_run)

    green = [
        run
        for run in latest.values()
        if run is not None and run["conclusion"] == "success"
    ]
    if not failures and len(green) != len(WORKFLOWS):
        return

    open_issues = cast(Iterator[Issue], api.pages("issues", state="open"))
    issue = next(
        (
            entry
            for entry in open_issues
            if "pull_request" not in entry and _has_marker(entry, MARKER)
        ),
        None,
    )
    if failures:
        _report_failures(api, issue, failures)
    elif issue is not None:
        _report_recovery(api, issue, green)


def main() -> None:
    payload = Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8")
    event = cast(dict[str, Run], json.loads(payload))
    api = GitHub(
        os.environ["GITHUB_API_URL"],
        os.environ["GITHUB_SERVER_URL"],
        os.environ["GITHUB_REPOSITORY"],
        os.environ["GITHUB_TOKEN"],
    )
    reconcile(api, event["workflow_run"])


if __name__ == "__main__":
    main()
