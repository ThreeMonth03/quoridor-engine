"""Check suppression diagnostics for tracked source files."""

import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contrib.lint import check_sources


class CheckSuppressionsTests(unittest.TestCase):
    def _check(self, tracked: set[Path]) -> tuple[int, str]:
        output = StringIO()
        with (
            patch.object(
                check_sources, "git_files", return_value=tracked
            ) as git_files,
            redirect_stderr(output),
        ):
            result = check_sources.check_suppressions()
        git_files.assert_called_once_with("--cached")
        return result, output.getvalue()

    def test_each_directive_reports_a_location_and_fix(self):
        directives = {
            "sample file.py": (
                ("# ", "no" + "qa", ": F401"),
                ("# ", "ruff: no" + "qa", ""),
                ("import torch  # ", "type:  " + "ignore", "[import]"),
                ("# ", "pyright:\t" + "ignore", "[reportArgumentType]"),
                ("# ", "basedpyright: " + "ignore", ""),
                ("def work():  # ", "pragma: " + "no cover", ""),
            ),
            "header.hpp": (
                ("int count; // ", "NO" + "LINT", "(check)"),
                ("// ", "NO" + "LINTNEXTLINE", ""),
                ("// ", "NO" + "LINTBEGIN", ""),
                ("// ", "NO" + "LINTEND", ""),
                ("/* ", "clang-format " + "off", " */"),
            ),
            "sample.mjs": (
                ("/* ", "eslint-" + "disable", " no-alert */"),
                ("// ", "eslint-" + "disable-next-line", " no-alert"),
                ("alert(); // ", "eslint-" + "disable-line", " no-alert"),
                ("// ", "prettier-" + "ignore", ""),
            ),
        }
        with TemporaryDirectory() as directory:
            tracked = set()
            expected = []
            for name, rows in directives.items():
                path = Path(directory) / name
                tracked.add(path)
                path.write_text(
                    "\n".join("".join(row) for row in rows), encoding="utf-8"
                )
                for number, (_, marker, _) in enumerate(rows, 1):
                    fix = (
                        "test the uncovered code"
                        if marker.startswith("pragma:")
                        else "fix the issue reported by the tool"
                    )
                    expected.append(
                        f"{path}:{number}: remove {marker!r} and {fix}"
                    )
            result, output = self._check(tracked)

        self.assertEqual(result, 1)
        self.assertCountEqual(output.splitlines(), expected)

    def test_clean_sources_pass_and_non_sources_are_ignored(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tracked = {
                Path(__file__),
                Path(check_sources.__file__),
                root / "notes.txt",
                root / "clean.pyi",
            }
            (root / "clean.pyi").write_text(
                "noqa_count: int\n", encoding="utf-8"
            )
            for path in (root / "notes.txt", root / "untracked.py"):
                path.write_text("# no" + "qa\n", encoding="utf-8")

            self.assertEqual(self._check(tracked), (0, ""))
