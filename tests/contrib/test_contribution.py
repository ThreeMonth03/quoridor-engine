"""Exercise contribution validation with GitHub descriptions and events."""

import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contrib.ci import contribution

ROOT = Path(__file__).resolve().parents[2]
PR_CONTENT = {
    "Issue": "Closes #5\nRelated to #1",
    "Motivation": "Catch incomplete work descriptions early.",
    "Method": "```text\nRead and validate event metadata.\n```",
    "Results": "The unit tests pass.",
}
ISSUE_CONTENT = {
    "Work type": "Sub-issue",
    "Parent issue": "#1",
    "Motivation": "Catch incomplete work descriptions early.",
    "Example / bug reproduction": "```text\nA check is missing.\n```",
    "Expected outcome": "```text\nAn incomplete PR fails CI.\n```",
    "Scope and coordination": "Owner: workflow\nWrites: description checker",
    "Acceptance criteria": "- [ ] AC-1: A filled description passes.",
}


def _body(prefix: str, fields: dict[str, str | None]) -> str:
    return "\n\n".join(
        f"{prefix} {name}\n{value}"
        for name, value in fields.items()
        if value is not None
    )


class PullRequestTests(unittest.TestCase):
    def test_all_four_sections_are_required_and_filled(self):
        self.assertEqual(contribution.validate_pr(_body("##", PR_CONTENT)), [])
        for section in PR_CONTENT:
            for text in (None, "", "**TODO**", "- [ ] TBD.", "<!-- notes -->"):
                with self.subTest(section=section, text=text):
                    body = _body("##", PR_CONTENT | {section: text})
                    error = (
                        "missing" if text is None else "empty or placeholder"
                    )
                    self.assertEqual(
                        contribution.validate_pr(body),
                        [f"{error} section: {section}"],
                    )

    def test_unfilled_repository_template_fails_all_four_sections(self):
        template = ROOT / ".github/pull_request_template.md"
        self.assertEqual(
            contribution.validate_pr(template.read_text(encoding="utf-8")),
            [f"empty or placeholder section: {name}" for name in PR_CONTENT],
        )

    def test_comments_and_fences_hide_headings_and_closures(self):
        method = (
            "<!--\n## Results\nCloses #10\n-->\n"
            "````markdown\n## Results\n```\nCloses #11\n````\n"
            "~~~text\n## Results\nResolves #12\n~~~\n"
            "Inline examples include `Closes #13`."
        )
        body = _body("##", PR_CONTENT | {"Method": method, "Results": None})
        self.assertEqual(
            contribution.validate_pr(body), ["missing section: Results"]
        )

    def test_fence_comments_are_literal_and_prose_resumes_after_fence(self):
        body = _body(
            "##", PR_CONTENT | {"Method": "```html\n<!-- sample\n```"}
        )
        self.assertEqual(contribution.validate_pr(body), [])

    def test_inline_code_cannot_open_an_html_comment(self):
        body = _body(
            "##", PR_CONTENT | {"Results": "The marker is `<!--`.\nCloses #9"}
        )
        self.assertEqual(
            contribution.validate_pr(body),
            ["closing directive outside the Issue section: line 15"],
        )

    def test_text_after_a_malformed_comment_end_is_checked(self):
        # GitHub shows the text after "--!>" to readers.
        body = _body("##", PR_CONTENT) + "\n<!-- note --!> Closes #9"
        self.assertEqual(
            contribution.validate_pr(body),
            ["closing directive outside the Issue section: line 15"],
        )

    def test_one_positive_directive_per_line_in_issue_section(self):
        keywords = (
            "Close",
            "Closes",
            "Closed",
            "Fix",
            "Fixes",
            "Fixed",
            "Resolve",
            "Resolves",
            "Resolved",
        )
        directives = [
            f"{word.upper()}: #{index}."
            for index, word in enumerate(keywords, start=1)
        ]
        directives += [
            "Resolves ThreeMonth03/quoridor-engine#10",
            "Closes https://github.com/ThreeMonth03/quoridor-engine/issues/11",
            "Related to #12",
        ]
        body = _body("##", PR_CONTENT | {"Issue": "\n".join(directives)})
        self.assertEqual(contribution.validate_pr(body), [])

    def test_issue_directives_must_be_standalone_and_positive(self):
        for text in (
            "Closes #5, fixes #6",
            "Closes #5, #6",
            "This does not close #3",
            "This does not\nclose #3",
            "Closes #5 if the tests pass.",
            "- Closes #5",
            "Closes\n#5",
        ):
            with self.subTest(text=text):
                body = _body("##", PR_CONTENT | {"Issue": text})
                self.assertEqual(
                    len(errors := contribution.validate_pr(body)), 1
                )
                self.assertIn("must be positive and alone", errors[0])

    def test_outside_directives_report_original_line_numbers(self):
        body = _body(
            "##",
            PR_CONTENT
            | {
                "Method": "<!-- Closes #2\nFixes #4 -->\n"
                "```text\nThis does not close #3\n```\n"
                "This does not close #3\n"
                "Fixed [issue](https://github.com/example/project/issues/9).",
            },
        )
        self.assertEqual(
            contribution.validate_pr(body),
            [
                "closing directive outside the Issue section: line 14",
                "closing directive outside the Issue section: line 15",
            ],
        )

    def test_other_headings_end_the_issue_section(self):
        for heading in ("## Details", "# Details"):
            with self.subTest(heading=heading):
                body = _body(
                    "##",
                    PR_CONTENT | {"Issue": f"Closes #5\n{heading}\nFixes #6"},
                )
                self.assertEqual(
                    contribution.validate_pr(body),
                    ["closing directive outside the Issue section: line 4"],
                )


class IssueTests(unittest.TestCase):
    def test_subissue_and_top_level_issues_pass(self):
        self.assertEqual(
            contribution.validate_issue(_body("###", ISSUE_CONTENT)), []
        )
        for work_type in ("Bug", "Change"):
            with self.subTest(work_type=work_type):
                fields = ISSUE_CONTENT | {
                    "Work type": work_type,
                    "Parent issue": "None",
                }
                self.assertEqual(
                    contribution.validate_issue(_body("###", fields)), []
                )

    def test_all_seven_form_fields_are_required_and_filled(self):
        for name in ISSUE_CONTENT:
            for value in (None, "<!-- add later -->", "_No response_"):
                with self.subTest(name=name, value=value):
                    issue = _body("###", ISSUE_CONTENT | {name: value})
                    error = (
                        "missing" if value is None else "empty or placeholder"
                    )
                    self.assertIn(
                        f"{error} section: {name}",
                        contribution.validate_issue(issue),
                    )

    def test_copied_form_placeholders_are_rejected(self):
        fields = ISSUE_CONTENT | {
            "Motivation": (
                "One or two sentences explaining the problem or benefit."
            ),
            "Example / bug reproduction": (
                "Position or steps \u2192 actual behavior."
            ),
            "Expected outcome": (
                "A move list, protocol transcript, diff or diagram makes the "
                "target concrete."
            ),
            "Scope and coordination": (
                "Owner:\nWrites:\nInterface:\nDepends on:\n"
                "Resources: CPU / GPU lease"
            ),
            "Acceptance criteria": (
                "- [ ] AC-1: ...\n- [ ] AC-2: ...\nOut of scope: ..."
            ),
        }
        self.assertEqual(
            contribution.validate_issue(_body("###", fields)),
            [
                f"empty or placeholder section: {name}"
                for name in list(fields)[2:]
            ],
        )

    def test_subissue_parent_is_one_unformatted_issue_number(self):
        for value in (
            "None",
            "#123 or None",
            "#0",
            "#2 and #3",
            "#1\n#2",
            "`#1`",
            "```\n#1\n```",
            "https://github.com/example/project/issues/1",
        ):
            with self.subTest(value=value):
                body = _body("###", ISSUE_CONTENT | {"Parent issue": value})
                self.assertIn(
                    "Parent issue must be #<number> for a Sub-issue",
                    contribution.validate_issue(body),
                )


class EventTests(unittest.TestCase):
    def _run_cli(self, event: str, *args: str, from_environment: bool = False):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "event.json"
            path.write_text(event, encoding="utf-8")
            env = os.environ.copy()
            if from_environment:
                env["GITHUB_EVENT_PATH"] = str(path)
            else:
                args += ("--input", str(path))
            return subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    str(ROOT / "contrib/ci/contribution.py"),
                    *args,
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )

    def test_pr_cli_uses_explicit_kind_and_input(self):
        fields = PR_CONTENT | {"Results": None}
        event = json.dumps({"pull_request": {"body": _body("##", fields)}})
        result = self._run_cli(event, "--kind", "pr")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(result.stderr, "error: missing section: Results\n")

    def test_dependabot_author_can_use_its_generated_description(self):
        event = json.dumps(
            {
                "pull_request": {
                    "user": {"login": "dependabot[bot]", "type": "Bot"},
                    "body": "Bumps pytest from 8.4.2 to 9.0.3.",
                },
                "sender": {"login": "reviewer", "type": "User"},
            }
        )
        result = self._run_cli(event, from_environment=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_only_the_dependabot_author_exempts_a_pr(self):
        bot = {"login": "dependabot[bot]", "type": "Bot"}
        authors = (
            (bot, 0),
            (None, 1),
            (bot | {"type": "User"}, 1),
            (bot | {"login": "other[bot]"}, 1),
        )
        for author, expected in authors:
            with (
                self.subTest(author=author),
                TemporaryDirectory(dir=Path(__file__).parent) as temp,
            ):
                event = json.dumps(
                    {
                        "pull_request": {
                            "user": author,
                            "title": "Bump pytest from 8.4.2 to 9.0.3",
                            "body": "Generated by dependabot[bot].",
                        },
                        "sender": bot,
                    }
                )
                path = Path(temp) / "event.json"
                path.write_text(event, encoding="utf-8")
                argv = ["contribution.py", "--input", str(path)]
                with (
                    patch.object(sys, "argv", argv),
                    redirect_stderr(StringIO()) as stderr,
                ):
                    self.assertEqual(contribution.main(), expected)
                if expected:
                    self.assertIn(
                        "error: missing section: Issue", stderr.getvalue()
                    )

    def test_both_kinds_are_inferred_from_github_event_path(self):
        events = {
            "pull_request": _body("##", PR_CONTENT),
            "issue": _body("###", ISSUE_CONTENT),
        }
        for key, body in events.items():
            with self.subTest(event=key):
                event = json.dumps({key: {"body": body}})
                result = self._run_cli(event, from_environment=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_null_body_is_empty_and_malformed_events_are_input_errors(self):
        result = self._run_cli('{"pull_request": {"body": null}}')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("error: missing section: Issue", result.stderr)
        for event in ("{", "[]", "{}", '{"issue": {"body": []}}'):
            with self.subTest(event=event):
                result = self._run_cli(event)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertTrue(result.stderr.startswith("error: "))
