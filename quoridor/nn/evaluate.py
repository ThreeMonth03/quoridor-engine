"""Play paired games between a checkpoint and uniform-prior MCTS."""

import argparse
from pathlib import Path

import numpy as np
import torch

from quoridor import _core
from quoridor.nn.config import SelfPlayConfig
from quoridor.nn.inference import (
    SEARCH_BATCH_SIZE,
    SEARCH_INFERENCE,
    Evaluation,
    Evaluator,
    resolve_device,
)


def _uniform(features: np.ndarray, legal_mask: np.ndarray) -> Evaluation:
    policy = np.zeros_like(legal_mask, dtype=np.float32)
    value = np.zeros((len(features), 5), dtype=np.float32)
    value[:, :2] = 0.5
    return policy, value


def _opening(
    config: SelfPlayConfig, rng: np.random.Generator
) -> _core.GameState:
    size, max_plies = config.size, config.max_plies
    walls = 10 if config.walls is None else config.walls
    assert size is not None
    assert isinstance(walls, int) and isinstance(max_plies, int)
    board = _core.GameState(size, 2, walls, max_plies)
    for _ in range(min(2, max_plies - 1)):
        moves = board.legal_actions()
        child = board.copy()
        child.apply(moves[rng.integers(len(moves))])
        if child.is_terminal:
            break
        board = child
    return board


def _match(
    evaluate: Evaluator,
    config: SelfPlayConfig,
    games: int,
    visits: int,
    rng: np.random.Generator,
) -> tuple[int, int, int]:
    wins = losses = draws = 0
    for _ in range(games // 2):
        opening = _opening(config, rng)
        for network_seat in (0, 1):
            board = opening.copy()
            while not board.is_terminal:
                callback = (
                    evaluate
                    if board.current_player == network_seat
                    else _uniform
                )
                action, _, _, _ = _core.search(
                    board,
                    callback,
                    simulations=visits,
                    batch_size=SEARCH_BATCH_SIZE,
                    c_puct=config.c_puct,
                    fpu_reduction=config.fpu_reduction,
                )
                assert action is not None
                board.apply(action)
            wins += board.winner == network_seat
            draws += board.winner is None
            losses += board.winner == 1 - network_seat
    return wins, losses, draws


def main() -> None:
    """Load the checkpoint and compare equal search budgets on its board."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--visits", type=int)
    parser.add_argument("--seed", type=int, default=270)
    args = parser.parse_args()
    if args.games < 2 or args.games % 2:
        parser.error("games must be a positive even count")
    if args.seed < 0:
        parser.error("seed must be nonnegative")

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    settings = checkpoint["config"]
    config = SelfPlayConfig(**settings["self_play"])
    if config.sizes is not None:
        parser.error("the comparison needs a single board size")
    if config.players != 2 or config.max_plies == 0:
        parser.error("the comparison needs two players and a finite ply limit")
    visits = config.full_visits if args.visits is None else args.visits
    if visits <= 0:
        parser.error("visits must be positive")
    try:
        device = resolve_device(args.device)
    except ValueError as error:
        parser.error(str(error))
    wins, losses, draws = _match(
        Evaluator.from_checkpoint(checkpoint, device, SEARCH_INFERENCE),
        config,
        args.games,
        visits,
        np.random.default_rng(args.seed),
    )
    score = (wins + draws / 2) / args.games
    print(
        f"visits={visits} wins={wins} losses={losses} "
        f"draws={draws} score={score:.3f}"
    )


if __name__ == "__main__":
    main()
