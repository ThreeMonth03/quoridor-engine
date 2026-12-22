"""Check source limits, coverage and suppressions, and run lint tools."""

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_BOT = Path("contrib/great_escape/bot.cpp")
_CPP_UNITS = {".C", ".c", ".cc", ".cpp", ".cxx"}
_CPP_HEADERS = {".h", ".hh", ".hpp", ".hxx", ".inl", ".ipp", ".tpp"}
_JS = {".js", ".cjs", ".mjs"}
_SOURCE_SUFFIXES = _CPP_UNITS | _CPP_HEADERS | _JS | {".py", ".pyi"}
_LINE_LIMIT_SUFFIXES = _SOURCE_SUFFIXES | {
    ".bash",
    ".cmake",
    ".css",
    ".html",
    ".sh",
    ".yaml",
    ".yml",
}
_BUILD_SOURCES = {"CMakeLists.txt", "Makefile"}
_MAX_SOURCE_LINES = 1000
_LINT_DIR = Path("contrib/lint")
_WORKFLOWS = Path(".github/workflows")
_MAIN_ALERT = _WORKFLOWS / "main-alert.yml"
# Split directive names so the checker can scan its own source.
_SUPPRESSIONS = re.compile(
    r"""\b(?:
        (?:(?:ruff|flake8):\s*)?no[q]a
        | (?:type|pyright|basedpyright):\s*igno[r]e
        | NOL[I]NT(?:NEXTLINE|BEGIN|END)?
        | eslint-disabl[e](?:-next-line|-line)?
        | prettier-ignor[e]
        | clang-format\s+of[f]
        | (?P<coverage>pragma:\s*no\s+cove[r])
    )\b""",
    re.VERBOSE | re.IGNORECASE,
)


def git_files(*options: str) -> set[Path]:
    """Read Git paths without splitting names on whitespace."""
    paths = subprocess.check_output(["git", "ls-files", "-z", *options])
    return {Path(os.fsdecode(path)) for path in paths.split(b"\0") if path}


def cpp_files(paths: set[Path]) -> set[Path]:
    """Select native sources and the standalone bot."""
    return {_BOT} | {
        path
        for path in paths
        if path.parts[0] in {"cpp", "gtests"}
        and path.suffix in _CPP_UNITS | _CPP_HEADERS
    }


def js_files(paths: set[Path]) -> set[Path]:
    """Select JavaScript outside installed dependencies."""
    return {
        path
        for path in paths
        if path.suffix in _JS and "node_modules" not in path.parts[:-1]
    }


def check_missing(paths: set[Path], message: str) -> int:
    """Name each missing file and fail when the set is nonempty."""
    for path in sorted(paths):
        print(f"{path}: {message}", file=sys.stderr)
    return int(bool(paths))


def tracked_source_files() -> set[Path]:
    """Select the tracked C++, Python, and JavaScript sources."""
    return {
        path
        for path in git_files("--cached")
        if path.suffix in _SOURCE_SUFFIXES
    }


def check_suppressions() -> int:
    """Report suppressed checks in tracked source files."""
    failed = 0
    for path in sorted(tracked_source_files()):
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                for match in _SUPPRESSIONS.finditer(line):
                    fix = (
                        "test the uncovered code"
                        if match["coverage"]
                        else "fix the issue reported by the tool"
                    )
                    print(
                        f"{path}:{number}: remove {match[0]!r} and {fix}",
                        file=sys.stderr,
                    )
                    failed = 1
    return failed


def check_length() -> int:
    """Report tracked source files over the line limit."""
    failed = 0
    for path in sorted(git_files("--cached")):
        is_source = (
            path.suffix in _LINE_LIMIT_SUFFIXES or path.name in _BUILD_SOURCES
        )
        if not is_source:
            continue
        with path.open(encoding="utf-8") as source:
            count = sum(1 for _ in source)
        if count > _MAX_SOURCE_LINES:
            print(
                f"{path}: {count} lines (limit {_MAX_SOURCE_LINES})",
                file=sys.stderr,
            )
            failed = 1
    return failed


def audit_workflows(paths: set[Path]) -> int:
    """Audit all workflows and actions, with one file-specific config."""
    inputs = {
        path
        for path in paths
        if (path.parent == _WORKFLOWS and path.suffix in {".yml", ".yaml"})
        or path.name in {"action.yml", "action.yaml"}
    }
    command = ["zizmor", "--offline", "--strict-collection"]
    failed = 0
    other = sorted(inputs - {_MAIN_ALERT})
    if other:
        failed = subprocess.run(
            [*command, "--no-config", "--no-ignores", "--", *other],
            check=False,
        ).returncode
    if _MAIN_ALERT in inputs:
        alert = subprocess.run(
            [*command, "--config", _LINT_DIR / "zizmor.yml", _MAIN_ALERT],
            check=False,
        )
        return failed or alert.returncode
    return failed


def check_coverage(paths: set[Path], ruff: str) -> int:
    """Compare the tracked source files with the lint inputs."""
    output = subprocess.check_output(
        [ruff, "check", "--show-files"], text=True
    )
    python = {
        Path(path).absolute().relative_to(Path.cwd())
        for path in output.splitlines()
    }
    covered = cpp_files(paths) | js_files(paths) | python
    return check_missing(
        tracked_source_files() - covered, "no linter covers this file"
    )


def check_format(
    paths: set[Path], clang_format: str, node: str, *, write: bool
) -> None:
    """Run the formatters and ESLint on the selected files."""
    clang_flags = ["-i"] if write else ["--dry-run", "-Werror"]
    subprocess.run(
        [clang_format, *clang_flags, *sorted(cpp_files(paths))], check=True
    )
    javascript = sorted(js_files(paths))
    if not javascript:
        return
    if not write:
        subprocess.run(
            [
                node,
                _LINT_DIR / "node_modules/eslint/bin/eslint.js",
                "--config",
                _LINT_DIR / "eslint.config.mjs",
                "--max-warnings",
                "0",
                "--",
                *javascript,
            ],
            check=True,
        )
    subprocess.run(
        [
            node,
            _LINT_DIR / "node_modules/prettier/bin/prettier.cjs",
            "--config",
            _LINT_DIR / "prettier.config.mjs",
            "--ignore-path",
            os.devnull,
            "--write" if write else "--check",
            "--",
            *javascript,
        ],
        check=True,
    )


def _capture(command: list[str | Path]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False)


def tidy(paths: set[Path], clang_tidy: str, database: Path) -> int:
    """Check the build's translation units and the standalone C++17 bot."""
    sources = {
        path for path in cpp_files(paths) - {_BOT} if path.suffix in _CPP_UNITS
    }
    entries = json.loads(
        (database / "compile_commands.json").read_text(encoding="utf-8")
    )
    compiled = {
        (Path(entry["directory"]) / entry["file"]).resolve()
        for entry in entries
    }
    missing = {path for path in sources if path.resolve() not in compiled}
    if check_missing(missing, "missing from clang-tidy's compile database"):
        return 1
    commands = [[clang_tidy, "-p", database, path] for path in sorted(sources)]
    commands.append([clang_tidy, _BOT, "--", "-std=c++17"])
    failed = 0
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for result in pool.map(_capture, commands):
            print(result.stdout, end="", flush=True)
            if result.returncode:
                print(result.stderr, end="", file=sys.stderr)
                failed = 1
    return failed


def main() -> int:
    """Run a source check from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "coverage",
            "suppressions",
            "length",
            "unused",
            "workflows",
            "lint",
            "format",
            "tidy",
        ],
    )
    parser.add_argument("--ruff", default="ruff")
    parser.add_argument("--clang-format", default="clang-format")
    parser.add_argument("--clang-tidy", default="clang-tidy")
    parser.add_argument("--node", default="node")
    args = parser.parse_args()

    if args.action == "suppressions":
        return check_suppressions()
    if args.action == "length":
        return check_length()
    paths = git_files("--cached", "--others", "--exclude-standard")
    if args.action == "workflows":
        return audit_workflows(paths)
    if args.action == "unused":
        python = sorted(path for path in paths if path.suffix == ".py")
        vulture = [sys.executable, "-m", "vulture", "--min-confidence", "80"]
        subprocess.run([*vulture, *python], check=True)
        return 0
    if args.action == "coverage":
        return check_coverage(paths, args.ruff)
    if args.action == "tidy":
        return tidy(paths, args.clang_tidy, Path("build/release"))
    check_format(
        paths, args.clang_format, args.node, write=args.action == "format"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
