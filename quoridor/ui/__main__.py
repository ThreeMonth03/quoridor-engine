"""Start the local Quoridor web server."""

import argparse
import shlex
import sys
from pathlib import Path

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
    args = parser.parse_args()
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

    with GameServer((args.host, args.port), command) as server:
        print(
            f"Serving on http://{args.host}:{server.server_port}", flush=True
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
