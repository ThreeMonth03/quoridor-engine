"""Enforce the reviewed skip list in CI."""

import os
import sys
from collections.abc import Generator
from pathlib import Path
from typing import cast

import pytest

CUDA_EVALUATOR_TEST = "test_cuda_evaluator_reuses_bucket_and_refreshes_weights"

# Match the reason as well as the test ID so a new skip cannot reuse an entry.
ALLOWED_SKIPS = {
    f"tests/{module}.py::{case}": reason
    for module, reason, cases in (
        # CI does not install the third-party engine checkout.
        (
            "external/test_gorisanson",
            "requires Node and QUORIDOR_GORISANSON_DIR",
            (
                "test_legal_at_every_ply[5-0]",
                "test_legal_at_every_ply[17-1]",
                "test_legal_at_every_ply[23-10]",
                "test_legal_at_every_ply[37-20]",
                "test_legal_jump_positions[straight-jump]",
                "test_legal_jump_positions[wall-diagonal]",
                "test_legal_jump_positions[edge-diagonal]",
                "test_every_opening_action_replays",
                "test_wall_that_would_cut_a_path",
                "test_rejected_position_and_config_preserve_state",
                "test_win_takes_precedence_over_ply_limit",
                "test_search_limits_and_seed",
                "test_stop_and_movetime",
                "test_quit_during_search_with_stdin_open",
            ),
        ),
        # CI does not install the external TorchScript weights.
        (
            "external/test_claustrophobia",
            "set QUORIDOR_CLAUSTROPHOBIA_WEIGHTS to champion.pt",
            (
                "test_real_policy_mass_and_values",
                "test_passes_shared_qtp_conformance",
                "test_qtp_supported_games",
                "test_qtp_search_limits_and_stop",
            ),
        ),
        # CI uses CPU runners.
        (
            "nn/test_engine",
            "CUDA unavailable",
            ("test_nn_engine_plays_a_legal_game_over_qtp[cuda]",),
        ),
        (
            "nn/test_inference",
            "CUDA unavailable",
            (
                f"{CUDA_EVALUATOR_TEST}[eager]",
                f"{CUDA_EVALUATOR_TEST}[compiled]",
            ),
        ),
        # The Python depth-three comparison is slow.
        (
            "differential/test_bindings",
            "set QUORIDOR_SLOW_TESTS=1 to run the 9x9 depth-three comparison",
            ("test_standard_start_perft_depth_three",),
        ),
    )
    for case in cases
}


def pytest_configure(config: pytest.Config) -> None:
    mode = os.environ.get("QUORIDOR_STRICT_SKIPS")
    if mode in ("1", "all"):
        _ = config.pluginmanager.register(
            StrictSkips(allow_reviewed=mode == "1"), "quoridor-strict-skips"
        )


def skip_fix(reason: str) -> str:
    if reason == "QUORIDOR_ENGINE is unset":
        return "Set QUORIDOR_ENGINE=build/release/bin/quoridor_engine."
    if "make build" in reason:
        return "Run make build with the Python used by pytest."
    if any(name in reason for name in ("NumPy", "'numpy'", "'torch'")):
        return (
            "Run python -m pip install --require-hashes "
            "-r contrib/ci/requirements.txt."
        )
    if reason == "g++ is unavailable":
        return "Install g++ and put it on PATH."
    return "Fix the skip condition so the test runs in CI."


def check_skip(
    report: pytest.CollectReport | pytest.TestReport, *, allow_reviewed: bool
) -> None:
    if not report.skipped:
        return
    xfail = cast(str | None, getattr(report, "wasxfail", None))
    if xfail is not None:
        if allow_reviewed:
            return
        # Pytest excludes reports with this marker from its failure count.
        delattr(report, "wasxfail")
    reason = xfail or (
        report.longrepr[2]
        if isinstance(report.longrepr, tuple)
        else report.longreprtext
    )
    reason = reason.removeprefix("Skipped: ")
    if (
        allow_reviewed
        and isinstance(report, pytest.TestReport)
        and ALLOWED_SKIPS.get(report.nodeid) == reason
    ):
        return
    report.outcome = "failed"
    name = report.nodeid or "test collection"
    report.longrepr = (
        f"Unexpected skip in {name} ({reason}).\n{skip_fix(reason)}"
    )


class StrictSkips:
    """Turn unexpected skips into normal pytest failures."""

    def __init__(self, *, allow_reviewed: bool) -> None:
        self.allow_reviewed: bool = allow_reviewed
        self.deselected: bool = False

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_make_collect_report(
        self,
    ) -> Generator[None, pytest.CollectReport, pytest.CollectReport]:
        report = yield
        check_skip(report, allow_reviewed=self.allow_reviewed)
        return report

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_makereport(
        self,
    ) -> Generator[None, pytest.TestReport, pytest.TestReport]:
        report = yield
        check_skip(report, allow_reviewed=self.allow_reviewed)
        return report

    def pytest_deselected(self, items: list[pytest.Item]) -> None:
        self.deselected |= bool(items)

    def pytest_sessionfinish(
        self, session: pytest.Session, exitstatus: pytest.ExitCode
    ) -> None:
        if (
            not self.allow_reviewed
            or exitstatus != pytest.ExitCode.OK
            or self.deselected
        ):
            return
        config = session.config
        if any(
            config.getoption(option)
            for option in ("collectonly", "ignore", "ignore_glob")
        ):
            return
        targets = {
            Path(config.invocation_params.dir, arg).resolve()
            for arg in config.args
        }
        if not targets & {config.rootpath, config.rootpath / "tests"}:
            return
        missing = ALLOWED_SKIPS.keys() - {
            item.nodeid for item in session.items
        }
        if missing:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
            print(file=sys.stderr)
            for nodeid in sorted(missing):
                print(
                    f"Stale skip allowlist entry for {nodeid}.",
                    "Remove it or update its test ID in tests/conftest.py.",
                    file=sys.stderr,
                )
