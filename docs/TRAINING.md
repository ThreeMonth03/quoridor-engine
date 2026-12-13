# Train a Quoridor network

Build the native `_core` module with the Python interpreter you will train
with. The trainer uses NumPy and PyTorch. Use a CUDA-enabled PyTorch build for
GPU training. Set `GTEST_SOURCE_DIR` for `make build` if building offline with
a local googletest checkout.

```sh
make build PYTHON=python
python -m quoridor.nn.train --config quoridor/nn/configs/tiny.toml \
    --run runs/tiny-cpu --device cpu
```

## Run and resume

Use a new run directory for each independent run. A generation plays the
configured number of games with the current checkpoint, writes their full
search samples, then updates the model from the replay window. Use the shared
GPU lease for CUDA runs and keep one training or evaluation process on the
device at a time. Within the process, native pools can prepare batches while
the main thread evaluates another pool. `--device auto` chooses CUDA when
available and CPU otherwise.

```sh
python -m quoridor.nn.train --config quoridor/nn/configs/tiny.toml \
    --run runs/tiny-gpu --device cuda
```

The run directory contains `replay/` shards in `.npz` files, `metrics.csv`,
and `ckpt-NNNN.pt` checkpoints numbered by generation. Generation zero is
the initialized model. `--resume` starts at the latest committed checkpoint.
If a process was interrupted during a generation, resume discards its replay
and CSV tail and regenerates that generation. Checkpoints store model,
optimizer, AMP scaler, step, outstanding training credit, replay cursor and
NumPy and Torch RNG state. Keep the replay directory and CSV with the
checkpoints when resuming. Use the same device and software environment for
deterministic continuation.

```sh
python -m quoridor.nn.train --config quoridor/nn/configs/tiny.toml \
    --run runs/tiny-gpu --device cuda --resume --generations 12
```

`--generations` sets the total generation count. When resuming, the trainer
checks the remaining run settings against the checkpoint. Checkpoints
record which auxiliary heads are enabled and their loss weights. Older
checkpoints without these settings load with both heads disabled.

Use `--init` to start in a new directory with the model weights from a
checkpoint. Match the source model's `blocks`, `channels` and auxiliary
head switches. The destination
can use different board sizes, training settings and seed. It starts at
generation zero with an empty replay buffer and fresh optimizer, AMP scaler
and RNG state. Choose either `--init` or `--resume`.

```sh
python -m quoridor.nn.train --config runs/9x9.toml \
    --run runs/9x9 --init runs/5x5/ckpt-0300.pt
```

## Mix board sizes

Use `size` with scalar `walls` and `max_plies` for a single board size. To mix
sizes, use `sizes` in the `[self_play]` table. List distinct sizes from 3 to 9
and give each size a finite, positive game weight. Weights are relative and
default to equal shares.

```toml
[self_play]
sizes = [5, 7, 9]
size_weights = [0.2, 0.3, 0.5]
walls = [4, 8, 10]
max_plies = [96, 112, 144]
```

The optional `walls` and `max_plies` lists follow the order of `sizes`. For
each size, the wall default is `max(1, round(standard_walls * size / 9))`,
where `standard_walls` is 10 per player in two-player games and 5 per player
in four-player games. The default ply limit is `16 * size`. Set a ply limit
to zero to allow an unlimited game.

`games` is the generation total. Each size gets its share rounded down,
then spare games go to the largest fractional shares in listed order for
ties. A size can receive zero games when the generation is small. Each
active size uses up to `pools` native pools, capped by its assigned games.
Each pool supplies one board size per evaluator call.

Use the small `curriculum-smoke.toml` config to check 5x5, 7x7 and 9x9 on a
CUDA training host with the shared GPU lease.

```sh
python -m quoridor.nn.train --run runs/curriculum-smoke --device cuda \
    --config quoridor/nn/configs/curriculum-smoke.toml
python -m quoridor.nn.train --run runs/curriculum-smoke --device cuda \
    --config quoridor/nn/configs/curriculum-smoke.toml --resume --generations 4
```

## Model and budgets

The model follows [the NN encoding](NN.md). A residual trunk feeds three
spatial policy planes and one pooled pass logit. The value head uses global
mean and max pooling and predicts five outcome logits. Training uses masked
policy cross-entropy, outcome cross-entropy and AdamW weight decay. CUDA
uses channels-last convolutions, FP16 autocast and gradient scaling. The
trainer computes the loss and the evaluator returns probabilities in FP32.

Enable auxiliary heads individually in the `[model]` table. Both default
to disabled.

```toml
[model]
aux_opponent_policy = true
aux_opponent_policy_weight = 0.15
aux_moves_left = true
aux_moves_left_weight = 0.05
```

The opponent head predicts the immediate next full-search policy in the
current mover's canonical frame. Its cross-entropy uses the transformed
reply legal mask and averages over rows with a reply target. Replay mirrors
the reply and its legal mask on two-player boards. On mirrored four-player
rows it masks the reply loss because reflection exchanges the next and
previous seats. The moves-left head predicts normalized remaining plies
with a sigmoid and mean squared error. For an unlimited game the
normalization by `16 * size` can produce a target above 1. The heads share
the trunk and search evaluates the policy and value heads.

`training.replay_samples` sets a single sliding window in positions across
all sizes. For each batch the sampler chooses a size with probability equal
to its fraction of positions in the active window. It draws uniformly with
replacement within that size and independently reflects each row with
probability one half using the canonical left-right transformation.
`training.train_to_sample` is the number of replay examples consumed per new
position, counting repeated draws. The trainer carries any fraction of a
batch across generations.

Each replay shard contains consecutive samples of one board size. An
all-zero reply mask marks an absent reply target. Shards written before
the auxiliary targets were added load with both targets masked. The
filenames are `<start>-<stop>-s<size>.npz`, where
`start` and `stop` are zero-padded offsets for the half-open range in the
global replay stream. A change of size starts a new shard. Existing
`<start>-<stop>.npz` shards remain readable when resuming older runs.

- `tiny.toml` uses a 3x3 board, one wall per player, 2 blocks and 32 channels.
  Two pools play 32 games per generation with 16 visits per move. Every move
  contributes a sample, making this a short check of the entire pipeline.
- `5x5.toml` uses four walls per player, 6 blocks and 64 channels. The two
  pools play 1,024 games per generation with 96 visits on one quarter of
  moves and 24 visits on the rest. Evaluation batches hold up to 2,048
  leaves; training batches hold 256 examples. The replay window of 40,000
  examples uses host memory and disk. These settings target the 6 GB GPU
  and a run of a few hours.
  On the RTX 2060, per-batch overhead dominates small batches: with 128
  games and 256-leaf batches the evaluator averaged 148 leaves per call and
  44,000 leaves/s at 19% GPU utilisation, while 1,024 games and 2,048-leaf
  batches averaged 1,083 leaves per call and 191,000 leaves/s at 35%, using
  about 300 MiB of GPU memory. Evaluation still takes 98% of self-play
  time, so host-side inference overhead, not GPU compute, is the
  bottleneck to attack next.

Set `self_play.root` to `"puct"` (the default) or `"gumbel"`. With
Gumbel, `self_play.gumbel_actions` defaults to 16 and caps the number of
legal root candidates, also limited by the visit budget for that move.
Gumbel uses sequential halving for both budgets, with PUCT below the root.
It selects the move by the final Gumbel score and uses the completed-Q
improved policy as the training target. `temperature_plies` applies to
PUCT. Fast searches contribute no training samples with either root rule.

`ab-5x5-gumbel.toml` and `ab-5x5-puct.toml` compare the root rules over
40 generations with the same seed and 16 full / 4 fast visits. Start
each in its own run directory.

On the RTX 2060 the Gumbel run's final network beat the PUCT run's final
network 167-33 in 200 games with paired openings at 200 ms per move for
both (+282 +/- 65 Elo). With so few visits, visit counts are a poor policy
target, while the completed-Q target still improves on the prior.

## Compare auxiliary heads on 5x5

`ab-5x5-aux-base.toml`, `ab-5x5-aux-opp.toml` and `ab-5x5-aux-mlh.toml`
differ only in `aux_opponent_policy` and `aux_moves_left`. All three use
seed 28, 40 generations, and the Gumbel root with 16 full and 4 fast
visits. Train each in its own run directory, then rate each head's final
checkpoint directly against the base checkpoint with an arena config like
`nn-5x5.toml` that seats two NN engines (`--checkpoint runs/aux-base/ckpt-0040.pt`
and the variant's checkpoint, both `--device cuda`), `go = { movetime = 200 }`,
200 games, seed 270, 4 opening plies and `anchor = "base"`.

```sh
for variant in base opp mlh; do
    python -m quoridor.nn.train --device cuda \
        --config "quoridor/nn/configs/ab-5x5-aux-${variant}.toml" \
        --run "runs/aux-${variant}"
done
```

The 2026-12-13 run on the RTX 2060 (one training run per variant):

| Head | Games | Score vs base (W-D-L) | Elo versus base | 9x9 setting |
| --- | ---: | ---: | ---: | --- |
| Opponent policy | 200 | 88-0-112 | -42 +/- 49 | Off |
| Moves left | 200 | 76-0-124 | -85 +/- 50 | Off |

Neither head helped at this scale, so both stay off: a head is enabled
only for a positive point estimate. Both runs had lower training policy
loss than the base, so the heads do shape the trunk; with one seed per
variant and 40 short generations the result may not carry over to 9x9.

## Check learning and throughput

Compare the first and last generations in `metrics.csv` for an initial
learning check. `loss` is the mean total training loss over the steps in
that generation, including any enabled weighted auxiliary losses. The CSV
also reports policy and value cross-entropy,
policy entropy, value accuracy, full-search positions and completed games
per second, and the number of evaluated leaves per second. Average game
length counts all plies in completed games. Draw rate is the fraction of
completed games that ended in a draw. Both include fast-search moves and
games that contribute no training samples. For each configured size, the
CSV appends `games_5x5`, `average_game_length_5x5` and
`positions_per_second_5x5` for a 5x5 board, with the corresponding suffix for
other sizes. Per-size positions per second divides the number of full-search
positions from that size by the entire generation's self-play time.
Resuming preserves prior rows, which may have blank metrics in newly added
columns.

Sample GPU utilization and memory use during training from a second terminal.

```sh
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
    --format=csv -lms 200
```

Compare utilization with `evaluator_seconds`, `pool_wait_seconds` and
`mean_eval_batch`. Evaluator time includes inference and transfers. Pool
wait measures time the evaluation thread spent waiting for the next native
batch. Both can be compared with the generation's `self_play_seconds`.

After training, compare a single-size checkpoint with uniform-prior MCTS.
Each opening is played twice with the network taking each seat once.
Both sides use the same visit budget and the uniform side uses a neutral
value. The score awards half a point per draw. For a curriculum checkpoint,
use the QTP engine and select the board size in the arena configuration.

```sh
python -m quoridor.nn.evaluate --checkpoint runs/tiny-gpu/ckpt-0008.pt \
    --device cuda --games 40 --visits 16 --seed 270
```

## Rate a 5x5 checkpoint

From the repository root, start the trained network as a
[QTP engine](PROTOCOL.md) with its checkpoint path.

```sh
python -m quoridor.nn.engine --checkpoint runs/5x5/ckpt-0012.pt --device cpu
```

`go` accepts `movetime`, `nodes`, and `depth` together. A limit-free `go`
uses 800 simulations by default. Change that budget with
`setoption simulations=<count>`. The progress score scales the root value
for the seat to move by 100. Four-player scores first subtract the neutral
share of 0.25.

To rate a checkpoint against the C++ alpha-beta engine, build the C++
engine and copy `quoridor/arena/configs/nn-5x5.toml`. Replace
`CHECKPOINT.pt` in the copy with the checkpoint path. The config gives
both engines 200 ms per move and rates the network relative to C++ search.
Keep `--jobs 1` and hold the shared GPU lease if you change the NN engine
to `--device cuda`.

```sh
python -m quoridor.arena --config /path/to/nn-5x5.toml --jobs 1 \
    --out runs/arena/ckpt-0012 --json
```

## 5x5 results

The first full run used `quoridor/nn/configs/5x5.toml` unchanged on the
RTX 2060: 150 generations took 11 minutes, and `--resume --generations 300`
took another 11. Each generation played 1,024 games; self-play produced a
median of 1,700 training positions/s and 246,000 evaluated leaves/s with a
median of 800 leaves per evaluator call.

| Generation | Loss | Value accuracy | Mean game length | Draw rate |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.05 | 0.53 | 32.0 | 0.07 |
| 30 | 1.61 | 0.76 | 26.3 | 0.02 |
| 90 | 1.40 | 0.78 | 20.2 | 0.00 |
| 150 | 1.26 | 0.80 | 20.8 | 0.00 |
| 300 | 1.22 | 0.80 | 21.1 | 0.00 |

Ratings against the C++ alpha-beta engine at 200 ms per move for both
engines, with the network on the GPU and paired openings:

| Checkpoint | Alpha-beta build | Games | Score (W-D-L) | Elo of the network |
| --- | --- | ---: | ---: | ---: |
| 30 (CPU inference) | before #20, 1 thread | 40 | 10-0-30 | -191 +/- 124 |
| 90 | before #20, 1 thread | 40 | 17-0-23 | - |
| 150 | before #20, 1 thread | 200 | 119-0-81 | +67 +/- 49 |
| 300 | before #20, 1 thread | 200 | 112-0-88 | +42 +/- 49 |
| 300 | tuned (#20), 1 thread | 200 | 124-6-70 | +96 +/- 50 |
| 300 | tuned (#20), 8 threads | 200 | 122-0-78 | +78 +/- 49 |

Strength rose quickly until about generation 150 and then levelled off;
generations 150 and 300 are within each other's error bars. Evaluation
took 98% of self-play time at 35% GPU utilisation, so the next gains for
larger boards come from cheaper inference calls (fewer host-device copies,
CUDA graphs or a C++ inference path) and from more visits or a larger
network once the GPU is busy.

The 5x5 game with 4 walls each is solved as a second-player win
([grantslatton/quoridor-solving](https://github.com/grantslatton/quoridor-solving),
results table, row 5x5). With 4,000 simulations the generation-300 search
rates the start position -0.29 for the first player, in line with the
solution, while the raw value head alone gives the first player 0.59.
Search corrects a value head that is still wrong at the very first move.

The shipped `nn-5x5.toml` pins the alpha-beta engine to one thread so that
several games can run in parallel without oversubscribing the CPU. Give
the network engine `"--device", "cuda"` for GPU inference and allow its
startup in `timeout` (30 s), since loading PyTorch and CUDA takes several
seconds.
