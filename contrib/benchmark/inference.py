"""Compare autocast and folded evaluators at a fixed board and batch size.

Run from the repository root after `make build`:
`PYTHONPATH=. python contrib/benchmark/inference.py --device cuda`.
"""

import argparse
from time import perf_counter

import numpy as np
import torch

from quoridor.nn.config import InferenceConfig
from quoridor.nn.inference import (
    Evaluate,
    Evaluation,
    Evaluator,
    feature_tensor,
    resolve_device,
)
from quoridor.nn.model import Network, masked_log_softmax


class AutocastEvaluator:
    """Run the original evaluation path with the unfused training model."""

    def __init__(self, model: Network, device: torch.device) -> None:
        layout = (
            torch.channels_last
            if device.type == "cuda"
            else torch.contiguous_format
        )
        self.model = model.eval().to(device=device).to(memory_format=layout)
        self.device = device

    @torch.inference_mode()
    def __call__(
        self, features: np.ndarray, legal_mask: np.ndarray
    ) -> Evaluation:
        del legal_mask
        inputs = feature_tensor(features, self.device)
        with torch.autocast(
            self.device.type,
            dtype=torch.float16,
            enabled=self.device.type == "cuda",
        ):
            policy, value = self.model(inputs)
        return (
            policy.float().contiguous().cpu().numpy(),
            value.float().softmax(dim=1).contiguous().cpu().numpy(),
        )


def _time_calls(
    evaluate: Evaluate,
    features: np.ndarray,
    mask: np.ndarray,
    calls: int,
) -> float:
    started = perf_counter()
    for _ in range(calls):
        evaluate(features, mask)
    return (perf_counter() - started) / calls


def _check_agreement(
    expected: Evaluation,
    actual: Evaluation,
    mask: np.ndarray,
    tolerance: float,
) -> None:
    legal = torch.from_numpy(mask)
    old_logs = masked_log_softmax(torch.from_numpy(expected[0]), legal)
    new_logs = masked_log_softmax(torch.from_numpy(actual[0]), legal)
    torch.testing.assert_close(new_logs, old_logs, rtol=0, atol=tolerance)
    np.testing.assert_allclose(actual[1], expected[1], rtol=0, atol=tolerance)
    print(f"output agreement passed (absolute tolerance={tolerance:g})")


def main() -> None:
    """Check output agreement and time the host-to-host evaluator calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=range(3, 10), default=9)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--batch-buckets", type=int, nargs="+")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--calls", type=int, default=20)
    args = parser.parse_args()
    if min(args.blocks, args.channels, args.batch, args.cpu_threads) < 1:
        parser.error(
            "blocks, channels, batch, and cpu-threads must be positive"
        )
    if args.calls < 1 or args.warmup < 3:
        parser.error("use at least one timed call and three warmup calls")
    try:
        device = resolve_device(args.device)
        buckets = tuple(args.batch_buckets or (args.batch,))
        config = InferenceConfig(args.compile, buckets)
    except ValueError as error:
        parser.error(str(error))
    if args.batch > buckets[-1]:
        parser.error("batch exceeds the largest batch bucket")

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(55)
    model = Network(args.blocks, args.channels)
    folded = Evaluator(model, device, config)
    baseline = AutocastEvaluator(model, device)
    rng = np.random.default_rng(55)
    features = rng.integers(
        0, 2, (args.batch, 16, args.size, args.size), dtype=np.uint8
    ).astype(np.float32)
    mask = rng.integers(
        0, 2, (args.batch, 3 * args.size**2 + 1), dtype=np.uint8
    )
    tolerance = 5e-3 if device.type == "cuda" else 1e-4
    _check_agreement(
        baseline(features, mask), folded(features, mask), mask, tolerance
    )

    print(
        f"{device} {args.size}x{args.size} {args.blocks}x{args.channels} "
        f"batch={args.batch} buckets={config.batch_buckets} "
        f"compiled={folded.compiled}"
    )
    for evaluate in (baseline, folded):
        _time_calls(evaluate, features, mask, args.warmup)
    times = []
    for name, evaluate in (("old", baseline), ("new", folded)):
        seconds = _time_calls(evaluate, features, mask, args.calls)
        times.append(seconds)
        print(
            f"{name}: {seconds * 1000:.3f} ms/call  "
            f"{args.batch / seconds:,.0f} leaves/s"
        )
    print(f"speedup: {times[0] / times[1]:.3f}x")


if __name__ == "__main__":
    main()
