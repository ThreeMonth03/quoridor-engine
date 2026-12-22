"""Verify the CI skip policy in isolated pytest runs."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = "tests/test_sample.py::test_allowed"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    tests = tmp_path / "tests"
    tests.mkdir()
    _ = shutil.copyfile(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    policy = (ROOT / "tests/conftest.py").read_text(encoding="utf-8")
    _ = (tests / "conftest.py").write_text(
        policy + f"\nALLOWED_SKIPS = {{{ALLOWED!r}: 'Reviewed skip'}}\n",
        encoding="utf-8",
    )
    return tmp_path


def run_pytest(
    project: Path, source: str, *args: str, mode: str = "1"
) -> subprocess.CompletedProcess[str]:
    _ = (project / "tests/test_sample.py").write_text(source, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *args],
        cwd=project,
        env=os.environ | {"CI": "true", "QUORIDOR_STRICT_SKIPS": mode},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


@pytest.mark.parametrize("skip", [False, True], ids=["runs", "skips"])
def test_reviewed_case_passes(project: Path, skip: bool) -> None:
    body = "pytest.skip('Reviewed skip')" if skip else "pass"
    result = run_pytest(
        project,
        f"import pytest\ndef test_allowed(): {body}\n",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert ("1 skipped" if skip else "1 passed") in result.stdout


def test_reviewed_test_with_different_skip_reason_fails(project: Path) -> None:
    source = "import pytest\ndef test_allowed():\n"
    source += "    pytest.skip('QUORIDOR_ENGINE is unset')\n"
    result = run_pytest(project, source)
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"Unexpected skip in {ALLOWED}" in result.stdout
    assert "Set QUORIDOR_ENGINE=build/release/bin/quoridor_engine" in (
        result.stdout
    )


@pytest.mark.parametrize(
    "body", ["pytest.skip('Reviewed skip')", "pytest.xfail('Known failure')"]
)
def test_no_skips_mode_rejects_skipped_reports(
    project: Path, body: str
) -> None:
    result = run_pytest(
        project, f"import pytest\ndef test_allowed(): {body}\n", mode="all"
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"Unexpected skip in {ALLOWED}" in result.stdout


def test_no_skips_mode_passes_without_reviewed_cases(project: Path) -> None:
    result = run_pytest(project, "def test_sample(): pass\n", mode="all")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout


@pytest.mark.parametrize(
    "mode", ["0", "1", "all"], ids=["local", "ci", "nightly"]
)
def test_missing_import_at_collection(project: Path, mode: str) -> None:
    source = "import pytest\npytest.importorskip('unavailable_for_ci_test')\n"
    _ = (project / "tests/test_other.py").write_text(
        "def test_other(): pass\n", encoding="utf-8"
    )
    result = run_pytest(project, source, mode=mode)
    strict = mode != "0"
    assert result.returncode == (2 if strict else 0), (
        result.stdout + result.stderr
    )
    if strict:
        assert "Unexpected skip in tests/test_sample.py" in result.stdout
        assert "unavailable_for_ci_test" in result.stdout
        assert "Fix the skip condition so the test runs in CI" in result.stdout
    else:
        assert "1 passed, 1 skipped" in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("tests",),
        ("tests/test_sample.py",),
        ("-k", "test_other"),
        ("--collect-only",),
    ],
    ids=["default", "tests-dir", "one-file", "filtered", "collect-only"],
)
def test_stale_entry_fails_only_in_full_run(
    project: Path, args: tuple[str, ...]
) -> None:
    result = run_pytest(
        project, "def test_sample(): pass\ndef test_other(): pass\n", *args
    )
    if args in ((), ("tests",)):
        assert result.returncode == 1, result.stdout + result.stderr
        assert f"Stale skip allowlist entry for {ALLOWED}" in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr


def test_empty_run_fails(project: Path) -> None:
    result = run_pytest(project, "")
    assert result.returncode == 5, result.stdout + result.stderr
    assert "no tests ran" in result.stdout
