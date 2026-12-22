"""Start the local Quoridor web server."""

import argparse
import shlex
import sys
from contextlib import suppress
from pathlib import Path
from pickle import UnpicklingError

from quoridor.ui.probability import (
    DEFAULT_ANALYSIS_THREADS,
    DEFAULT_ANALYSIS_TIME_MS,
)
from quoridor.ui.server import GameServer

_DEFAULT_ENGINE = (
    Path(__file__).resolve().parents[2] / "build/release/bin/quoridor_engine"
)
_DEFAULT_HOST = "127.0.0.1"


def _network_command(
    path: Path, requested_device: str, *, compile_network: bool = False
) -> list[str]:
    try:
        if not path.is_file():
            raise FileNotFoundError("expected a checkpoint file")

        import torch

        from quoridor.nn.inference import Evaluator, resolve_device

        try:
            checkpoint = torch.load(
                path, map_location="cpu", weights_only=True
            )
        except (EOFError, OSError, RuntimeError, UnpicklingError, ValueError):
            # torch's message suggests unsafe loading; do not repeat it.
            raise ValueError("not a training checkpoint") from None
        Evaluator.from_checkpoint(checkpoint, torch.device("cpu"))
        device = resolve_device(requested_device)
    except (
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        message = " ".join(str(error).splitlines())
        raise SystemExit(
            f"Could not load network checkpoint {str(path)!r}: {message}"
        ) from None

    return [
        sys.executable,
        "-m",
        "quoridor.nn.engine",
        "--checkpoint",
        str(path),
        "--device",
        device.type,
        *(["--compile"] if compile_network else []),
    ]


def main() -> None:
    """Parse the CLI and serve the browser until interrupted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", help="QTP command with optional arguments")
    parser.add_argument("--network", type=Path, help="Network checkpoint file")
    parser.add_argument(
        "--network-device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device for network seats (default: %(default)s)",
    )
    parser.add_argument(
        "--network-compile",
        action="store_true",
        help="Compile CUDA inference for network seats",
    )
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
    network_command = (
        _network_command(
            args.network,
            args.network_device,
            compile_network=args.network_compile,
        )
        if args.network is not None
        else None
    )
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
        network_command=network_command,
        analysis_time_ms=args.analysis_time_ms,
        analysis_threads=args.analysis_threads,
    ) as server:
        print(
            f"Serving on http://{args.host}:{server.server_port}", flush=True
        )
        with suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    main()
