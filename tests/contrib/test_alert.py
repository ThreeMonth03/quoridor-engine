"""Exercise the main failure alert without GitHub."""

import unittest
from typing import NotRequired, TypedDict, final, override
from urllib.parse import parse_qs, urlsplit

from contrib.ci import alert


def run(
    workflow: str, number: int, conclusion: str | None, *, attempt: int = 1
) -> alert.Run:
    return {
        "id": number * 10 + (1 if workflow == "ci" else 2),
        "run_number": number,
        "run_attempt": attempt,
        "head_sha": f"{number:040x}",
        "path": f".github/workflows/{workflow}.yml",
        "conclusion": conclusion,
    }


class StoredComment(TypedDict):
    body: str
    user: dict[str, str]


class StoredIssue(StoredComment):
    number: int
    state: str
    state_reason: NotRequired[str]


@final
class FakeGitHub(alert.GitHub):
    """Store workflow results, issues and comments in memory."""

    def __init__(self) -> None:
        super().__init__(
            "https://api.example.test",
            "https://example.test",
            "owner/engine",
            "test-token",
        )
        self.runs: dict[str, alert.Run] = {
            "ci.yml": run("ci", 1, "success"),
            "nightly.yml": run("nightly", 1, "success"),
        }
        self.issues: list[StoredIssue] = []
        self.comments: list[StoredComment] = []

    def complete(self, result: alert.Run) -> None:
        self.runs[result["path"].rsplit("/", 1)[-1]] = result
        alert.reconcile(self, result)

    @override
    def request(
        self, method: str, path: str, data: dict[str, str] | None = None
    ) -> object:
        if method == "GET":
            return self._get(path)
        assert data is not None
        if method == "POST" and path == "issues":
            self.issues.append(
                {
                    "body": data["body"],
                    "number": len(self.issues) + 1,
                    "user": {"login": alert.BOT},
                    "state": "open",
                }
            )
        elif method == "POST" and path.endswith("/comments"):
            self.comments.append(
                {"body": data["body"], "user": {"login": alert.BOT}}
            )
        elif method == "PATCH" and path.startswith("issues/"):
            number = int(path.split("/")[1])
            self.issues[number - 1]["state"] = data["state"]
            self.issues[number - 1]["state_reason"] = data["state_reason"]
        else:
            raise AssertionError((method, path))
        return None

    def _get(self, path: str) -> object:
        url = urlsplit(path)
        parts = url.path.split("/")
        query = parse_qs(url.query)
        if parts[:2] == ["actions", "workflows"]:
            assert query["branch"] == ["main"]
            if parts[2] == "ci.yml":
                assert query["event"] == ["push"]
            result = self.runs.get(parts[2])
            return {"workflow_runs": [] if result is None else [result]}
        if parts[:2] == ["actions", "runs"] and parts[-1] == "jobs":
            return {
                "jobs": [
                    {"name": "Setup", "conclusion": "success"},
                    {"name": "Build & test", "conclusion": "failure"},
                    {"name": "Skipped job", "conclusion": "skipped"},
                ]
            }
        if parts[-1] == "comments":
            return self.comments
        if parts == ["issues"]:
            assert query["state"] == ["open"]
            issues = [
                issue for issue in self.issues if issue["state"] == "open"
            ]
            start = (int(query["page"][0]) - 1) * 100
            return issues[start : start + 100]
        raise AssertionError(path)


class AlertTests(unittest.TestCase):
    def test_failure_opens_issue_and_includes_run_details(self) -> None:
        api = FakeGitHub()
        failure = run("ci", 2, "failure")

        api.complete(failure)

        (issue,) = api.issues
        body = issue["body"]
        self.assertEqual(issue["state"], "open")
        self.assertIn(alert.MARKER, body.splitlines())
        self.assertIn("CI failed", body)
        self.assertIn("Build &amp; test", body)
        self.assertIn(failure["head_sha"], body)
        self.assertIn("/actions/runs/21/attempts/1", body)
        self.assertNotIn("Setup", body)
        self.assertNotIn("Skipped job", body)

    def test_later_failures_comment_once_per_attempt_on_same_issue(
        self,
    ) -> None:
        api = FakeGitHub()
        failure = run("ci", 2, "failure")
        api.complete(failure)
        api.complete(failure)
        retry = run("ci", 2, "failure", attempt=2)
        api.complete(retry)
        api.complete(retry)
        api.complete(run("nightly", 2, "timed_out"))

        self.assertEqual(len(api.issues), 1)
        first, second = api.comments
        self.assertIn("/actions/runs/21/attempts/2", first["body"])
        self.assertIn("Nightly failed", second["body"])

    def test_closes_only_after_both_latest_runs_succeed(self) -> None:
        api = FakeGitHub()
        api.complete(run("ci", 2, "failure"))
        api.complete(run("nightly", 2, "failure"))
        api.complete(run("ci", 3, "success"))
        self.assertEqual(api.issues[0]["state"], "open")

        recovery = run("nightly", 3, "success")
        api.complete(recovery)
        api.complete(recovery)

        self.assertEqual(api.issues[0]["state"], "closed")
        self.assertEqual(api.issues[0].get("state_reason"), "completed")
        self.assertEqual(len(api.comments), 2)
        self.assertIn("CI and Nightly are green", api.comments[-1]["body"])

    def test_cancelled_skipped_and_running_are_not_failures_or_green(
        self,
    ) -> None:
        for conclusion in ("cancelled", "skipped", None):
            with self.subTest(conclusion=conclusion):
                api = FakeGitHub()
                api.complete(run("nightly", 2, conclusion))
                self.assertEqual(api.issues, [])
                api.complete(run("ci", 2, "failure"))
                api.complete(run("ci", 3, "success"))
                self.assertEqual(api.issues[0]["state"], "open")
                self.assertEqual(api.comments, [])

    def test_stale_failure_cannot_reopen_after_a_newer_success(self) -> None:
        api = FakeGitHub()
        api.complete(run("ci", 3, "success"))
        alert.reconcile(api, run("ci", 2, "failure"))

        self.assertEqual(api.issues, [])

    def test_completed_event_can_arrive_before_the_api_list_updates(
        self,
    ) -> None:
        api = FakeGitHub()
        alert.reconcile(api, run("ci", 2, "failure"))

        self.assertEqual(len(api.issues), 1)

    def test_finds_bot_issue_on_later_page(self) -> None:
        api = FakeGitHub()
        ignored: StoredIssue = {
            "body": alert.MARKER,
            "number": 1,
            "state": "open",
            "user": {"login": "another-user"},
        }
        api.issues = [ignored] * 100
        api.complete(run("ci", 2, "failure"))
        api.complete(run("nightly", 2, "failure"))

        self.assertEqual(len(api.issues), 101)
        self.assertIn("Nightly failed", api.comments[0]["body"])
