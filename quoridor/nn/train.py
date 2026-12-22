"""Train a Quoridor network from batched Monte Carlo self-play."""

import argparse
import csv
import fcntl
import os
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import asdict, replace
from itertools import chain, islice
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from quoridor.nn.config import (
    ModelConfig,
    RunConfig,
    SelfPlayConfig,
    TrainingConfig,
    load_config,
)
from quoridor.nn.inference import (
    Evaluator,
    feature_tensor,
    resolve_device,
)
from quoridor.nn.model import (
    Losses,
    Network,
    moves_left_loss,
    opponent_policy_loss,
    training_loss,
)
from quoridor.nn.replay import ReplayBuffer
from quoridor.nn.selfplay import self_play

CHECKPOINT_VERSION = 1
LOSS_FIELDS = (
    "loss",
    "policy_loss",
    "value_loss",
    "policy_entropy",
    "value_accuracy",
)
CSV_FIELDS = (
    "generation",
    "step",
    "samples",
    "replay_cursor",
    *LOSS_FIELDS,
    "self_play_seconds",
    "evaluator_seconds",
    "pool_wait_seconds",
    "positions_per_second",
    "leaves_per_second",
    "mean_eval_batch",
    "games_per_second",
    "average_game_length",
    "draw_rate",
)
SIZE_FIELDS = ("games", "average_game_length", "positions_per_second")
RESULT_LOSS_FIELD = "value_result_loss"


def _size_fields(size: int) -> tuple[str, ...]:
    return tuple(f"{name}_{size}x{size}" for name in SIZE_FIELDS)


@contextmanager
def _lock_run(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"run is already in use: {directory}") from None
        yield
    finally:
        os.close(descriptor)


def _read_history(path: Path, generation: int) -> list[dict]:
    if generation == 0:
        return []
    with path.open(newline="") as source:
        history = list(islice(csv.DictReader(source), generation))
    if [row["generation"] for row in history] != list(
        map(str, range(1, generation + 1))
    ):
        raise ValueError(
            "metrics.csv does not cover the committed generations"
        )
    return history


def _write_history(
    path: Path, history: list[dict], fields: tuple[str, ...]
) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def _initialize_model(model: Network, weights: dict) -> None:
    state = copy(weights)
    for name, module in model.named_modules():
        if name.endswith(".global_pool"):
            pooling = {
                f"{name}.{key}": value
                for key, value in module.state_dict().items()
            }
            if pooling.keys().isdisjoint(state):
                state.update(pooling)
    # Batch norm can fill in a missing counter when loading old state dicts.
    missing = model.state_dict().keys() - state.keys()
    if missing:
        names = ", ".join(f'"{name}"' for name in sorted(missing))
        raise ValueError(
            "--init model does not match: "
            f"Missing key(s) in state_dict: {names}."
        )
    try:
        model.load_state_dict(state)
    except RuntimeError as error:
        raise ValueError(f"--init model does not match: {error}") from error


@torch.no_grad()
def _update_average(average: Network, model: Network, decay: float) -> None:
    target = chain(average.parameters(), average.buffers())
    source = chain(model.parameters(), model.buffers())
    for mean, current in zip(target, source, strict=True):
        if mean.is_floating_point():
            mean.lerp_(current, 1 - decay)
        else:
            mean.copy_(current)


class Trainer:
    """Manage model updates, replay, and committed generation boundaries."""

    def __init__(
        self,
        config: RunConfig,
        directory: Path,
        checkpoint: dict | None,
        *,
        initial_model: dict | None = None,
    ) -> None:
        self.config = config
        self.directory = directory
        # Set before any CUDA linear algebra for reproducible continuation.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        self.device = resolve_device(config.device)
        self.use_amp = self.device.type == "cuda"
        torch.set_num_threads(config.cpu_threads)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)
        self.identity = asdict(config)
        del self.identity["generations"]
        self.identity["device"] = self.device.type
        if config.self_play.sizes is None:
            # Keep the identity of existing single-size checkpoints.
            del self.identity["self_play"]["sizes"]
            del self.identity["self_play"]["size_weights"]
        self.model = Network(**config.model.network_options()).to(self.device)
        self.evaluator: Evaluator | None = None
        if self.use_amp:
            self.model.to(memory_format=torch.channels_last)
        if initial_model is not None:
            _initialize_model(self.model, initial_model)
        settings = config.training
        self.average = (
            deepcopy(self.model).eval().requires_grad_(False)
            if settings.ema_decay
            else None
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=settings.rate_at_step(1),
            weight_decay=settings.weight_decay,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.generation = self.step = 0
        self.training_credit = 0.0
        cursor = 0
        if checkpoint is not None:
            self._restore(checkpoint)
            cursor = checkpoint["replay_cursor"]
        self.metrics = directory / "metrics.csv"
        self.loss_fields = LOSS_FIELDS
        self.metric_fields = CSV_FIELDS + tuple(
            name
            for size in config.self_play.board_sizes
            for name in _size_fields(size)
        )
        if settings.value_mix:
            self.loss_fields += (RESULT_LOSS_FIELD,)
            self.metric_fields += (RESULT_LOSS_FIELD,)
        self.history = _read_history(self.metrics, self.generation)
        self.replay = ReplayBuffer(
            directory / "replay",
            settings.replay_samples,
            settings.shard_size,
            cursor,
        )
        _write_history(self.metrics, self.history, self.metric_fields)
        if checkpoint is None:
            self._save()

    def _restore(self, checkpoint: dict) -> None:
        if checkpoint["version"] != CHECKPOINT_VERSION:
            raise ValueError("unsupported training checkpoint version")
        identity = dict(checkpoint["config"])
        identity["model"] = asdict(ModelConfig(**identity["model"]))
        identity["training"] = asdict(TrainingConfig(**identity["training"]))
        identity["self_play"] = {
            "root": SelfPlayConfig.root,
            "gumbel_actions": SelfPlayConfig.gumbel_actions,
            "solve_races": SelfPlayConfig.solve_races,
            "opening_plies": SelfPlayConfig.opening_plies,
            **identity["self_play"],
        }
        # Older checkpoints predate inference settings.
        identity.setdefault("inference", self.identity["inference"])
        if identity != self.identity:
            raise ValueError("run settings differ from the checkpoint")
        if self.average is None:
            self.model.load_state_dict(checkpoint["model"])
        else:
            if "optimizer_model" not in checkpoint:
                raise ValueError("EMA checkpoint is missing optimizer_model")
            self.model.load_state_dict(checkpoint["optimizer_model"])
            self.average.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        self.generation = checkpoint["generation"]
        self.step = checkpoint["step"]
        self.training_credit = checkpoint["training_credit"]
        self.rng.bit_generator.state = checkpoint["numpy_rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if self.use_amp:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], self.device)

    @property
    def _playing_model(self) -> Network:
        return self.model if self.average is None else self.average

    def _save(self) -> None:
        checkpoint = {
            "version": CHECKPOINT_VERSION,
            "config": self.identity,
            "model": self._playing_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "generation": self.generation,
            "step": self.step,
            "replay_cursor": self.replay.cursor,
            "training_credit": self.training_credit,
            "numpy_rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state(self.device) if self.use_amp else None
            ),
        }
        if self.average is not None:
            checkpoint["optimizer_model"] = self.model.state_dict()
        path = self.directory / f"ckpt-{self.generation:04d}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    def _train(self, new_samples: int) -> dict[str, float]:
        settings = self.config.training
        batch_size = settings.batch_size
        self.training_credit += new_samples * settings.train_to_sample
        steps = int(self.training_credit // batch_size)
        self.training_credit -= steps * batch_size
        if not steps:
            return {}
        self.model.train()
        totals = torch.zeros(len(self.loss_fields), device=self.device)
        for _ in range(steps):
            batch = self.replay.sample(batch_size, self.rng)
            self.optimizer.zero_grad(set_to_none=True)
            total, losses = self._batch_losses(batch)
            self._optimizer_step(total)
            metrics = (
                total.detach(),
                losses.policy.detach(),
                losses.value.detach(),
                losses.policy_entropy,
                losses.value_accuracy,
            )
            if settings.value_mix:
                metrics += (losses.value_result,)
            totals += torch.stack(metrics)
        return dict(
            zip(self.loss_fields, (totals / steps).tolist(), strict=True)
        )

    def _batch_losses(
        self, batch: dict[str, np.ndarray]
    ) -> tuple[Tensor, Losses]:
        model = self.config.model
        value_mix = self.config.training.value_mix
        root_value = batch["root_value"]
        features = feature_tensor(batch["features"], self.device)
        with torch.autocast(
            self.device.type, dtype=torch.float16, enabled=self.use_amp
        ):
            policy, value, opponent, moves_left = self.model(
                features, auxiliary=True
            )
        losses = training_loss(
            policy,
            value,
            torch.from_numpy(batch["legal_mask"]).to(self.device),
            torch.from_numpy(batch["policy"]).to(self.device),
            torch.from_numpy(batch["value_category"]).to(self.device),
            root_value=(
                torch.from_numpy(root_value).to(self.device)
                if value_mix and root_value.any()
                else None
            ),
            value_mix=value_mix,
        )
        total = losses.total
        if opponent is not None:
            reply_loss = opponent_policy_loss(
                opponent,
                torch.from_numpy(batch["opponent_legal_mask"]).to(self.device),
                torch.from_numpy(batch["opponent_policy"]).to(self.device),
            )
            total = total + model.aux_opponent_policy_weight * reply_loss
        if moves_left is not None:
            plies_loss = moves_left_loss(
                moves_left,
                torch.from_numpy(batch["moves_left"]).to(self.device),
            )
            total = total + model.aux_moves_left_weight * plies_loss
        return total, losses

    def _optimizer_step(self, loss: Tensor) -> None:
        settings = self.config.training
        self.scaler.scale(loss).backward()
        if settings.gradient_clip:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), settings.gradient_clip
            )
        if settings.learning_rate_schedule == "cosine":
            rate = settings.rate_at_step(self.step + 1)
            for group in self.optimizer.param_groups:
                group["lr"] = rate
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.average is not None:
            decay = min(settings.ema_decay, (1 + self.step) / (10 + self.step))
            _update_average(self.average, self.model, decay)
        self.step += 1

    def generation_step(self) -> dict:
        """Generate games, update the model, and commit the results."""
        settings = self.config.self_play
        if self.evaluator is None:
            self.evaluator = Evaluator(
                self._playing_model, self.device, self.config.inference
            )
        else:
            self.evaluator.refresh(self._playing_model)
        result = self_play(settings, self.evaluator, self.rng)
        self.replay.append(result.samples)
        count = len(result.samples)
        losses = self._train(count)
        self.generation += 1
        row = {
            "generation": self.generation,
            "step": self.step,
            "samples": count,
            "replay_cursor": self.replay.cursor,
            "self_play_seconds": result.elapsed,
            "evaluator_seconds": result.evaluator_seconds,
            "pool_wait_seconds": result.pool_wait_seconds,
            "positions_per_second": count / result.elapsed,
            "leaves_per_second": result.leaves / result.elapsed,
            "mean_eval_batch": result.leaves / result.batches,
            "games_per_second": result.games / result.elapsed,
            "average_game_length": result.plies / result.games,
            "draw_rate": result.draws / result.games,
            **losses,
        }
        for size, stats in result.by_size.items():
            values = (
                stats.games,
                stats.plies / stats.games if stats.games else 0.0,
                stats.positions / result.elapsed,
            )
            row.update(zip(_size_fields(size), values, strict=True))
        self.history.append(row)
        _write_history(self.metrics, self.history, self.metric_fields)
        self._save()
        self.replay.prune()
        return row


def _latest_checkpoint(directory: Path) -> dict:
    paths = directory.glob("ckpt-*.pt")
    latest = max(paths, key=lambda path: int(path.stem[5:]), default=None)
    if latest is None:
        raise ValueError(f"no checkpoint in {directory}")
    return torch.load(latest, map_location="cpu", weights_only=True)


def run(
    config: RunConfig,
    directory: Path,
    *,
    resume: bool = False,
    init: Path | None = None,
) -> None:
    """Run self-play and training in the given directory."""
    if resume and init is not None:
        raise ValueError("--resume and --init are mutually exclusive")
    with _lock_run(directory):
        if not resume and any(directory.iterdir()):
            raise ValueError(f"run directory is not empty: {directory}")
        checkpoint = _latest_checkpoint(directory) if resume else None
        initial_model = None
        if init is not None:
            source = torch.load(init, map_location="cpu", weights_only=True)
            if not isinstance(source, dict) or not isinstance(
                source.get("model"), dict
            ):
                raise ValueError("--init checkpoint has no model state")
            initial_model = source["model"]
        trainer = Trainer(
            config, directory, checkpoint, initial_model=initial_model
        )
        while trainer.generation < config.generations:
            row = trainer.generation_step()
            loss = f"{row['loss']:.4f}" if "loss" in row else "n/a"
            print(
                f"generation={row['generation']} step={row['step']} "
                f"samples={row['samples']} loss={loss} "
                f"positions/s={row['positions_per_second']:.1f}",
                flush=True,
            )


def main() -> None:
    """Read command-line settings and start or resume one training run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--generations", type=int)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true")
    start.add_argument("--init", type=Path, metavar="CHECKPOINT")
    args = parser.parse_args()
    overrides = {
        name: getattr(args, name)
        for name in ("device", "generations")
        if getattr(args, name) is not None
    }
    try:
        config = replace(load_config(args.config), **overrides)
        run(config, args.run, resume=args.resume, init=args.init)
    except (TypeError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
