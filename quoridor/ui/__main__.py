"""Start the local Quoridor web server."""

import argparse
import shlex
import sys
from pathlib import Path

from quoridor.ui.probability import (
    DEFAULT_ANALYSIS_THREADS,
    DEFAULT_ANALYSIS_TIME_MS,
)
from quoridor.ui.server import GameServer

_DEFAULT_ENGINE = (
    Path(__file__).resolve().parents[2] / "build/release/bin/quoridor_engine"
)
_DEFAULT_HOST = "127.0.0.1"


def main() -> None:
    """Parse the CLI and serve the browser until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", help="QTP command with optional arguments")
    parser.add_argument("--host", default=_DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--analysis-time-ms",
        type=int,
        default=DEFAULT_ANALYSIS_TIME_MS,
        help="analysis ms per position (default: %(default)s, 0 disables)",
    )
    parser.add_argument(
        "--analysis-threads",
        type=int,
        default=DEFAULT_ANALYSIS_THREADS,
        help="search threads for analysis (default: %(default)s)",
    )
    args = parser.parse_args()
    if not 0 <= args.analysis_time_ms <= 60_000:
        parser.error("--analysis-time-ms must be between 0 and 60000")
    if not 1 <= args.analysis_threads <= 64:
        parser.error("--analysis-threads must be between 1 and 64")
    if args.engine is not None:
        try:
            command = shlex.split(args.engine)
        except ValueError as error:
            parser.error(str(error))
        if not command:
            parser.error("--engine must contain a command")
    elif _DEFAULT_ENGINE.is_file():
        command = [str(_DEFAULT_ENGINE)]
    else:
        print("C++ engine not found. Using the Python reference engine.")
        command = [sys.executable, "-m", "quoridor.reference.engine"]

    with GameServer(
        (args.host, args.port),
        command,
        analysis_time_ms=args.analysis_time_ms,
        analysis_threads=args.analysis_threads,
    ) as server:
        print(
            f"Serving on http://{args.host}:{server.server_port}", flush=True
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
