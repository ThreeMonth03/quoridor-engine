"""Check the source limits and the selection of lint inputs."""

import subprocess
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contrib.lint import check_sources


def _main(*arguments: str) -> int:
    with patch("sys.argv", ["check_sources.py", *arguments]):
        return check_sources.main()


class CheckLengthTests(unittest.TestCase):
    def _check(self, files: dict[str, int]) -> tuple[int, str]:
        """Run the command on files with the given numbers of lines."""
        output = StringIO()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, lines in files.items():
                (root / name).write_text("x\n" * lines, encoding="utf-8")
            with (
                patch.object(
                    check_sources,
                    "git_files",
                    return_value={root / name for name in files},
                ),
                redirect_stderr(output),
            ):
                result = _main("length")
        return result, output.getvalue().replace(f"{directory}/", "")

    def test_the_limit_itself_passes(self):
        self.assertEqual(
            self._check({"a.py": 1000, "b.cpp": 1000, "Makefile": 1000}),
            (0, ""),
        )

    def test_each_longer_source_is_reported(self):
        self.assertEqual(
            self._check({"b.ipp": 1200, "a.yml": 1001, "Makefile": 1001}),
            (
                1,
                "Makefile: 1001 lines (limit 1000)\n"
                "a.yml: 1001 lines (limit 1000)\n"
                "b.ipp: 1200 lines (limit 1000)\n",
            ),
        )

    def test_documents_and_data_have_no_limit(self):
        self.assertEqual(
            self._check({"notes.md": 1001, "package-lock.json": 1001}), (0, "")
        )


class AuditWorkflowsTests(unittest.TestCase):
    ALERT = Path(".github/workflows/main-alert.yml")
    CI = Path(".github/workflows/ci.yml")
    ACTION = Path("tools/setup/action.yaml")

    def _audit(
        self, paths: set[Path], *codes: int
    ) -> tuple[int, list[list[str]]]:
        """Return the exit code and the commands for the given tool results."""
        results = [subprocess.CompletedProcess([], code) for code in codes]
        with (
            patch.object(check_sources, "git_files", return_value=paths),
            patch.object(
                check_sources.subprocess, "run", side_effect=results
            ) as run,
        ):
            code = _main("workflows")
        return code, [list(map(str, call.args[0])) for call in run.mock_calls]

    def test_only_the_alert_workflow_uses_the_exception(self):
        code, commands = self._audit(
            {self.ALERT, self.CI, self.ACTION, Path("docs/ci.yml")}, 0, 0
        )

        self.assertEqual(code, 0)
        general, alert = commands
        self.assertIn("--no-config", general)
        self.assertEqual(
            general[general.index("--") + 1 :],
            [str(self.CI), str(self.ACTION)],
        )
        self.assertIn("contrib/lint/zizmor.yml", alert)
        self.assertEqual(alert[-1], str(self.ALERT))

    def test_a_finding_in_either_run_fails(self):
        paths = {self.ALERT, self.CI}
        for codes in ((14, 0), (0, 14)):
            with self.subTest(codes=codes):
                self.assertEqual(self._audit(paths, *codes)[0], 14)

    def test_missing_groups_are_not_run(self):
        self.assertEqual(self._audit(set()), (0, []))
        self.assertEqual(len(self._audit({self.CI}, 0)[1]), 1)
        self.assertEqual(len(self._audit({self.ALERT}, 0)[1]), 1)


class CheckCoverageTests(unittest.TestCase):
    def test_a_source_without_a_linter_is_named(self):
        tracked = {
            Path("cpp/a.cpp"),
            Path("page/app.js"),
            Path("tool.py"),
            Path("examples/lost.cpp"),
            Path("README.md"),
        }
        output = StringIO()
        with (
            patch.object(check_sources, "git_files", return_value=tracked),
            patch.object(
                check_sources.subprocess,
                "check_output",
                return_value=f"{Path.cwd() / 'tool.py'}\n",
            ),
            redirect_stderr(output),
        ):
            result = _main("coverage")

        self.assertEqual(result, 1)
        self.assertEqual(
            output.getvalue(),
            "examples/lost.cpp: no linter covers this file\n",
        )
