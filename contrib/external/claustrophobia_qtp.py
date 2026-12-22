"""Serve the Claustrophobia v1.3.1 network with native QTP search.

Claustrophobia is MIT-licensed. The 20-plane format comes from its
``src/encode.rs`` specification.
"""

import argparse
import hashlib
import os
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from contrib.external.claustrophobia_encoding import encode
from quoridor.nn.engine import serve
from quoridor.nn.inference import Evaluation, resolve_device

WEIGHTS_ENV = "QUORIDOR_CLAUSTROPHOBIA_WEIGHTS"
WEIGHTS_SHA256 = (
    "821bd10f2736fc433c82de4dfc090ab95fc81b524f04fa09e68c4a26e30b496c"
)
SLOTS = np.arange(81).reshape(9, 9)[:8, :8]
POLICY_INDEX = np.concatenate(
    (np.arange(81), 81 + SLOTS.ravel(), 162 + SLOTS.ravel())
)


def _load_weights(path: Path, device: torch.device) -> torch.jit.ScriptModule:
    # TorchScript can run code. Load the same bytes that passed verification.
    archive = path.read_bytes()
    digest = hashlib.sha256(archive).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}: got {digest}")
    with warnings.catch_warnings():
        # The published archive is fixed in the TorchScript format.
        warnings.filterwarnings(
            "ignore",
            message=r"`torch\.jit\.load` is deprecated",
            category=FutureWarning,
            module=r"torch\.jit\._serialization",
        )
        return torch.jit.load(BytesIO(archive), map_location=device).eval()


class Evaluator:
    """Map the pinned network's policy and value to native search outputs."""

    def __init__(self, weights: Path, device: torch.device) -> None:
        self.device = device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = _load_weights(weights, device).to(dtype=self.dtype)
        self.policy_index = torch.from_numpy(POLICY_INDEX).to(device)

    @torch.inference_mode()
    def __call__(
        self, features: NDArray[np.float32], legal_mask: NDArray[np.uint8]
    ) -> Evaluation:
        # Search applies the legal mask after the evaluator returns logits.
        del legal_mask
        inputs = torch.from_numpy(encode(features)).to(
            device=self.device, dtype=self.dtype
        )
        policy: Tensor
        value: Tensor
        policy, value, *_ = self.model(inputs)
        logits = policy.new_full((len(inputs), 244), -1e4, dtype=torch.float)
        logits[:, self.policy_index] = policy.float()
        mover_value = value.float().reshape(-1).clamp(-1, 1)
        probabilities = logits.new_zeros((len(inputs), 5))
        probabilities[:, 0] = (1 + mover_value) * 0.5
        probabilities[:, 1] = (1 - mover_value) * 0.5
        return logits.cpu().numpy(), probabilities.cpu().numpy()


def _validate_game(size: int, players: int) -> None:
    if (size, players) != (9, 2):
        raise ValueError("Claustrophobia requires a 9x9 two-player game")


def main() -> None:
    """Load the pinned network and serve QTP on standard input and output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    path = os.environ.get(WEIGHTS_ENV)
    if not path:
        parser.error(f"set {WEIGHTS_ENV} to the path to champion.pt")
    try:
        evaluate = Evaluator(Path(path), resolve_device(args.device))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    serve(evaluate, name="claustrophobia", validate_game=_validate_game)


if __name__ == "__main__":
    main()
