"""Verify the C++ include checker with isolated source trees."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

_CHECKER = Path(__file__).resolve().parents[2] / "contrib/lint/check_layers.py"


class CheckLayersTests(unittest.TestCase):
    def _run_checker(self, files):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, text in files.items():
                source = root / name
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text(text, encoding="ascii")
            return subprocess.run(
                [sys.executable, str(_CHECKER), str(root)],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_same_layer_and_downward_includes_pass(self):
        result = self._run_checker(
            {
                "cpp/quoridor/rules/state.hpp": "#include <array>\n",
                "cpp/quoridor/rules/state.cpp": '#include "state.hpp"\n',
                "cpp/quoridor/search/search.hpp": "#pragma once\n",
                "cpp/quoridor/search/search.cpp": (
                    "#include <quoridor/rules/state.hpp>\n"
                ),
                "cpp/quoridor/qtp/session.cpp": (
                    '#include "quoridor/search/search.hpp"\n'
                ),
            }
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_upward_and_sideways_includes_fail_with_locations(self):
        result = self._run_checker(
            {
                "cpp/quoridor/rules/state.cpp": (
                    "#include <array>\n"
                    "#include <quoridor/search/search.hpp>\n"
                    '# include "../qtp/session.hpp"\n'
                ),
                "cpp/quoridor/search/search.hpp": "#pragma once\n",
                "cpp/quoridor/qtp/session.hpp": "#pragma once\n",
                "cpp/quoridor/python/wrap_state.cpp": (
                    '#include "quoridor/qtp/session.hpp"\n'
                ),
            }
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        locations = [
            line.split(": ", 1)[0] for line in result.stderr.splitlines()
        ]
        self.assertCountEqual(
            locations,
            [
                "cpp/quoridor/rules/state.cpp:2",
                "cpp/quoridor/rules/state.cpp:3",
                "cpp/quoridor/python/wrap_state.cpp:1",
            ],
        )
