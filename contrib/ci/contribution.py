"""Validate PR and Issue descriptions from a local GitHub event file."""

import argparse
import json
import os
import re
import sys
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path

PR_SECTIONS = ("Issue", "Motivation", "Method", "Results")
ISSUE_FIELDS = (
    "Work type",
    "Parent issue",
    "Motivation",
    "Example / bug reproduction",
    "Expected outcome",
    "Scope and coordination",
    "Acceptance criteria",
)
PLACEHOLDERS = {
    "",
    "todo",
    "tbd",
    "n/a",
    "na",
    "none",
    "no response",
    "\u2026",
}
FORM_PLACEHOLDERS = {
    "Parent issue": {"#123 or none"},
    "Motivation": {"one or two sentences explaining the problem or benefit"},
    "Example / bug reproduction": {"position or steps \u2192 actual behavior"},
    "Expected outcome": {
        "a move list, protocol transcript, diff or diagram makes the target "
        "concrete"
    },
    "Scope and coordination": {"cpu / gpu lease"},
}
FORM_LABELS = {
    "Scope and coordination": re.compile(
        r"^(?:owner|writes|interface|depends on|resources)(?::\s*|$)"
    ),
    "Acceptance criteria": re.compile(
        r"^(?:ac-[0-9]+|out of scope)(?::\s*|$)"
    ),
}
EVENT_KEYS = {"pr": "pull_request", "issue": "issue"}

FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
HEADING = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*))?")
LIST_MARKER = re.compile(r"^\s*(?:(?:[-*+]|[0-9]+[.)])\s+)?(?:\[[ xX]\]\s*)?")
MARKUP = re.compile(r"<!--|--!?>|`+")
ISSUE_NUMBER = r"#[1-9][0-9]*(?!\w)"
REPOSITORY = r"[\w.-]+/[\w.-]+"
ISSUE_URL = rf"https?://github\.com/{REPOSITORY}/issues/[1-9][0-9]*(?!\w)"
ISSUE_TARGET = (
    rf"(?:(?:{REPOSITORY})?{ISSUE_NUMBER}|{ISSUE_URL}|<{ISSUE_URL}>)"
)
MARKDOWN_LINK = r"\[[^\[\]\n]*\]\([^()\n]*\)"
CLOSING_KEYWORD = r"(?:close[sd]?|fix(?:es|ed)?|resolve[sd]?)"
CLOSING_MENTION = re.compile(
    rf"\b{CLOSING_KEYWORD}\b:?\s*(?P<target>{ISSUE_TARGET}|{MARKDOWN_LINK})",
    re.IGNORECASE,
)
CLOSING_LINE = re.compile(
    rf" {{0,3}}{CLOSING_KEYWORD}:?[ \t]+{ISSUE_TARGET}\.?[ \t]*",
    re.IGNORECASE,
)
ISSUE_REFERENCE = re.compile(ISSUE_TARGET, re.IGNORECASE)
NEGATION = re.compile(r"(?:\bnot|\bnever|n['\u2019]t)[ \t]*$", re.IGNORECASE)


def _inline_code_ends(line: str) -> dict[int, int]:
    next_end = {}
    closing_ends = {}
    for run in reversed(list(re.finditer(r"`+", line))):
        width = len(run[0])
        if width in next_end:
            closing_ends[run.start()] = next_end[width]
        next_end[width] = run.end()
    return closing_ends


def _is_escaped(line: str, start: int) -> bool:
    before = start
    while before > 0 and line[before - 1] == "\\":
        before -= 1
    return (start - before) % 2 != 0


def _without_comments(line: str, in_comment: bool) -> tuple[str, bool]:
    if not in_comment and "<!--" not in line:
        return line, False

    code_ends = _inline_code_ends(line)
    visible = []
    position = 0
    for marker in MARKUP.finditer(line):
        start = marker.start()
        if start < position:
            continue
        if in_comment:
            if marker[0] in {"-->", "--!>"}:
                position, in_comment = marker.end(), False
        elif marker[0] == "<!--" and not _is_escaped(line, start):
            visible.append(line[position:start])
            in_comment = True
        elif start in code_ends and not _is_escaped(line, start):
            end = code_ends[start]
            visible.append(line[position:end])
            position = end
    if not in_comment:
        visible.append(line[position:])
    return "".join(visible), in_comment


def _markdown_lines(body: str):
    """Yield line numbers, content and whether the content is fenced code."""
    fence = ""
    in_comment = False
    for number, raw in enumerate(body.splitlines(), start=1):
        marker = FENCE.fullmatch(raw)
        if fence:
            if (
                marker
                and marker[1].startswith(fence)
                and not marker[2].strip()
            ):
                fence = ""
            else:
                yield number, raw, True
        elif (
            marker
            and not in_comment
            and (marker[1][0] == "~" or "`" not in marker[2])
        ):
            fence = marker[1]
        else:
            visible, in_comment = _without_comments(raw, in_comment)
            yield number, visible, False


def _sections(body: str, level: int):
    sections: dict[str, list[str]] = {}
    prose: list[tuple[int, str | None, str]] = []
    current = None
    for number, line, fenced in _markdown_lines(body):
        heading = None if fenced else HEADING.fullmatch(line)
        if heading and len(heading[1]) <= level:
            prose.append((number, None, line))
            current = None
            if len(heading[1]) == level:
                title = re.sub(r"[ \t]+#+[ \t]*$", "", heading[2] or "")
                current = title.strip().casefold()
                sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
        if not fenced:
            prose.append((number, current, line))
    return sections, prose


def _placeholder_text(line: str) -> str:
    return LIST_MARKER.sub("", line, count=1).strip(" \t*_`.-:!?").casefold()


def _filled(lines: list[str], field: str, *, issue: bool) -> bool:
    placeholders = PLACEHOLDERS
    if issue:
        placeholders = placeholders | FORM_PLACEHOLDERS.get(field, set())
        if field == "Parent issue":
            placeholders = placeholders - {"none"}
    for line in lines:
        text = _placeholder_text(line)
        if issue and field in FORM_LABELS:
            text = _placeholder_text(FORM_LABELS[field].sub("", text, count=1))
        if text not in placeholders:
            return True
    return False


def _section_errors(sections, required, *, issue: bool = False) -> list[str]:
    errors = []
    for name in required:
        key = name.casefold()
        if key not in sections:
            errors.append(f"missing section: {name}")
        elif not _filled(sections[key], name, issue=issue):
            errors.append(f"empty or placeholder section: {name}")
    return errors


def _without_inline_code(line: str) -> str:
    parts = []
    position = 0
    for start, end in reversed(_inline_code_ends(line).items()):
        if start >= position and not _is_escaped(line, start):
            parts.extend((line[position:start], " " * (end - start)))
            position = end
    parts.append(line[position:])
    return "".join(parts)


def _closing_errors(prose: list[tuple[int, str | None, str]]) -> list[str]:
    lines = [_without_inline_code(line) for _, _, line in prose]
    offsets = [0, *accumulate(len(line) + 1 for line in lines)]
    errors = {}
    for match in CLOSING_MENTION.finditer("\n".join(lines)):
        if not ISSUE_REFERENCE.search(match["target"]):
            continue
        row = bisect_right(offsets, match.start()) - 1
        number, section, line = prose[row]
        if section != "issue":
            errors[number] = (
                f"closing directive outside the Issue section: line {number}"
            )
        elif not CLOSING_LINE.fullmatch(line) or _follows_negation(prose, row):
            errors[number] = (
                "closing directive must be positive and alone on its line: "
                f"line {number}"
            )
    return list(errors.values())


def _follows_negation(
    prose: list[tuple[int, str | None, str]], row: int
) -> bool:
    if row == 0:
        return False
    number, section, _ = prose[row]
    previous, previous_section, line = prose[row - 1]
    return (
        previous == number - 1
        and previous_section == section
        and NEGATION.search(line) is not None
    )


def validate_pr(body: str) -> list[str]:
    """Return description errors for a pull request."""
    sections, prose = _sections(body, level=2)
    return _section_errors(sections, PR_SECTIONS) + _closing_errors(prose)


def validate_issue(body: str) -> list[str]:
    """Return form errors for an Issue, including its parent reference."""
    sections, prose = _sections(body, level=3)
    errors = _section_errors(sections, ISSUE_FIELDS, issue=True)
    values = {
        name: "\n".join(
            line for _, field, line in prose if field == name
        ).strip()
        for name in ("work type", "parent issue")
    }
    work_type = values["work type"].casefold()
    if "work type" in sections and work_type not in {
        "bug",
        "change",
        "sub-issue",
    }:
        errors.append("Work type must be Bug, Change or Sub-issue")
    if work_type == "sub-issue" and not re.fullmatch(
        ISSUE_NUMBER, values["parent issue"]
    ):
        errors.append("Parent issue must be #<number> for a Sub-issue")
    return errors


def _read_event(path: Path, kind: str | None) -> tuple[str, str, bool]:
    event = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(event, dict):
        raise TypeError("event must be a JSON object")
    if kind is None:
        kinds = [name for name, key in EVENT_KEYS.items() if key in event]
        if len(kinds) != 1:
            raise ValueError("event must contain one pull_request or issue")
        kind = kinds[0]
    payload = event.get(EVENT_KEYS[kind])
    if not isinstance(payload, dict) or "body" not in payload:
        raise ValueError("event is missing the requested description body")
    body = payload["body"]
    if body is None:
        body = ""
    if not isinstance(body, str):
        raise TypeError("description body must be a string or null")
    author = payload.get("user")
    dependabot = (
        kind == "pr"
        and isinstance(author, dict)
        and author.get("type") == "Bot"
        and author.get("login") == "dependabot[bot]"
    )
    return kind, body, dependabot


def main() -> int:
    """Run the local contribution check and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=EVENT_KEYS)
    parser.add_argument("--input", type=Path, help="path to the GitHub event")
    args = parser.parse_args()
    path = args.input or os.environ.get("GITHUB_EVENT_PATH")
    if not path:
        parser.error("provide --input or set GITHUB_EVENT_PATH")
    try:
        kind, body, dependabot = _read_event(Path(path), args.kind)
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
        print("error: could not read a valid JSON event", file=sys.stderr)
        return 2
    except (TypeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if dependabot:
        return 0

    errors = validate_pr(body) if kind == "pr" else validate_issue(body)
    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
