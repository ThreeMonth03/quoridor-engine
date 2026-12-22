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
Older checkpoints also use the default training options and pooling
interval.
Checkpoints written before the `[inference]` table was introduced use the
current run's inference settings on their first resume.

Use `--init` to start in a new directory with the playing weights from
a checkpoint. Match the source model's `blocks`, `channels` and auxiliary
head switches. The destination can add pooling branches. Each new branch
starts at zero, so the network starts with the source predictions.
The new run can use different board sizes, training settings and seed.
It starts at generation zero with an empty replay buffer and fresh
optimizer, AMP scaler and RNG state. Choose either `--init` or `--resume`.

```sh
python -m quoridor.nn.train --config quoridor/nn/configs/9x9.toml \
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
training uses channels-last convolutions, FP16 autocast and gradient
scaling. The trainer computes the loss in FP32.

Self-play uses an evaluation snapshot that folds batch normalization into
the trunk convolutions. It runs the network in FP32 on CPU and in FP16 with
channels-last convolutions on CUDA. Search receives FP32 policy logits and
value probabilities. Opt in to `torch.compile` with CUDA graphs using the
`[inference]` table. CPU evaluation runs eagerly even when `compile` is set.

```toml
[inference]
compile = true
batch_buckets = [64, 256, 1024, 2048]
```

Each call pads to the smallest bucket that fits and returns only the real
leaves. List positive buckets in increasing order and set the last one to
`self_play.batch_size`. The defaults use the widths 1, 8, 32 and 64, then
every multiple of 128 below that limit, plus the limit itself. Coarser
buckets waste work: self-play batches on 9x9 averaged about 700 leaves, so
a 1,024-leaf bucket padded away most of the compiled speedup. CUDA compilation is off by
default. It takes time to warm up on each board and bucket shape. Subsequent
generations refresh the weights without replacing their storage.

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
  With the original evaluator on the RTX 2060, 128 games with 256-leaf
  batches averaged 148 leaves per call and 44,000 leaves/s at 19% GPU
  utilization. With 1,024 games and 2,048-leaf batches, the corresponding
  figures were 1,083 leaves per call and 191,000 leaves/s at 35%, using
  about 300 MiB of GPU memory. Evaluation took 98% of self-play time in
  the larger run.

Set `self_play.root` to `"puct"` (the default) or `"gumbel"`. With
Gumbel, `self_play.gumbel_actions` defaults to 16 and caps the number of
legal root candidates, also limited by the visit budget for that move.
Gumbel uses sequential halving for both budgets, with PUCT below the root.
It selects the move by the final Gumbel score and uses the completed-Q
improved policy as the training target. `temperature_plies` applies to
PUCT. Fast searches contribute no training samples with either root rule.

Set `self_play.solve_races = true` to solve two-player positions after
both players run out of walls. Search uses the exact outcome for those
leaves. Self-play ends when it reaches a solved race and counts the plies
to the outcome under best play, including the ply limit for a draw. An
unlimited draw ends at the current ply. Race solving defaults to off in
self-play and is always on in the neural engine.

Set `self_play.opening_plies = N` to draw an opening length uniformly
from zero to `N` in each game. Each opening move is uniform among the
legal moves that keep the game unfinished and, with race solving on,
unsolved. The opening stops early if no such move is available. Opening
plies count toward game length and the ply limit. Recording and search
start after the opening. The default is zero.

Every recorded sample includes `root_value`, five probabilities in
`value_category` order. For two players, the search value `v` from the
seat to move gives `((1+v)/2, (1-v)/2, 0, 0, 0)`. For four players, the
four relative shares are followed by zero.

`ab-5x5-gumbel.toml` and `ab-5x5-puct.toml` compare the root rules over
40 generations with the same seed and 16 full / 4 fast visits. Start
each in its own run directory.

On the RTX 2060 the Gumbel run's final network beat the PUCT run's final
network 167-33 in 200 games with paired openings at 200 ms per move for
both (+282 +/- 65 Elo). With so few visits, visit counts are a poor policy
target, while the completed-Q target still improves on the prior.

## Compare training settings

Use the same fixed replay data to compare one setting at a time against
the defaults. Keep the data split, seed, and update budget fixed.

| Setting | Effect | Default |
| --- | --- | --- |
| `training.learning_rate_schedule` | Set to `"cosine"` for linear warm-up followed by cosine decay. | `"constant"` |
| `training.warmup_steps` | Number of updates in the warm-up. Zero starts at the peak rate. | `0` |
| `training.decay_steps` | Absolute update step at which the rate reaches its floor. | `0` (constant schedule) |
| `training.final_learning_rate` | Rate used from the end of cosine decay onward. | `0.0` |
| `training.ema_decay` | Decay for the exponential moving average of weights and floating-point batch norm buffers. | `0.0` (off) |
| `training.value_mix` | Share of the root search probabilities in the value target. | `0.0` (off) |
| `training.gradient_clip` | Maximum total L2 norm of the unscaled gradients. | `0.0` (off) |
| `model.global_pooling` | Interval between residual blocks that add a learned bias from global mean and max features. For example, `2` adds pooling to blocks 2, 4, and 6. | `0` (off) |

In a cosine schedule, the rate reaches `learning_rate` at the last
warm-up step, or at step one if warm-up is disabled. Set `decay_steps`
above both one and `warmup_steps`, and set the final rate at or below
`learning_rate`. The schedule follows the saved step count across
generations and resumes.

Set `ema_decay` below one. Early updates use a lower decay that rises
with the step count. Self-play, evaluation, and the engine use the
averaged weights in the checkpoint's `model` entry. The trainer resumes
updates from `optimizer_model`.

Set `value_mix` between zero and one. Each replay row can store five
`root_value` probabilities in outcome category order. Four-player
reflection swaps relative seats 1 and 3 in those probabilities. Rows
without search probabilities use the final result alone, including
rows from older shards.

### Results on one 9x9 data set

Each row trains a new network for 2,000 updates of 2,048 examples on the
same 750,000 positions, with one random seed. The positions come from games
that `ckpt-2000` played against itself with 200 simulations per recorded
move. The losses are measured on 37,500 held-out positions, and the value
loss against game results. Every row except the fifth clips gradients at 2.0.

| Network | Settings | Policy loss | Value loss |
| --- | --- | ---: | ---: |
| 6x64 | constant rate 0.001 | 1.169 | 0.450 |
| 6x64 | constant rate, averaged weights | 1.115 | 0.414 |
| 6x64 | cosine, averaged weights | 1.107 | 0.407 |
| 6x64, global pooling | cosine, averaged weights | 1.087 | 0.398 |
| 6x64, global pooling | the same without gradient clipping | 1.096 | 0.402 |
| 6x64, global pooling | the same with `value_mix = 0.25` | 1.080 | 0.410 |
| 6x96, global pooling | cosine, averaged weights | 1.039 | 0.384 |
| 10x96, global pooling | cosine, averaged weights | 1.018 | 0.375 |
| 10x128, global pooling | cosine, averaged weights | 0.999 | 0.372 |

The cosine schedule starts at 0.002 after a warm-up, the averages use
`ema_decay = 0.999`, and global pooling means `global_pooling = 3`.

A lower loss does not prove better play, and a larger network finishes fewer
simulations in the same time. The next table lets the networks play. Each
side gets the simulations it completes at the same time per move on the
RTX 2060, measured without compilation. All networks use global pooling.

| Match | Simulations | Score (W-D-L) | Elo of the first |
| --- | --- | ---: | ---: |
| 10x128 against 6x64 | 591 and 1,200 | 111-3-86 | +44 [+1, +88] |
| 10x96 against 6x64 | 725 and 1,200 | 101-1-98 | +5 [-34, +45] |
| `value_mix = 0.25` against 0, both 6x64 | 400 each | 199-1-200 | -1 [-32, +31] |

Use these settings for a new 9x9 run on this GPU:

- a cosine schedule that ends near the last update, with a few hundred
  warm-up steps;
- `ema_decay` between 0.998 and 0.999;
- `global_pooling = 3`, which adds about 18% to the inference time of 6x64
  in batches of 1,024;
- 10 blocks with 128 channels if the run can last a day or more, because
  self-play is then about six times slower than with 6x64;
- `gradient_clip = 2.0`, which gave slightly lower losses than training without it.

Leave `value_mix` at zero. It improved the policy loss slightly but did not
change the playing strength.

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
per second, and the number of evaluated leaves per second. With value
mixing, `value_loss` uses the mixed target. `value_result_loss` and
`value_accuracy` use the final result. Average game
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

GPU forward compute dominates the evaluator on 9x9. The isolated forward
times below were measured on an RTX 2060 at batch 1024. Model sizes are
given as residual blocks by channels.

| Model | Autocast | Pure FP16 | Max autotune without CUDA graphs | Max autotune with CUDA graphs |
| --- | ---: | ---: | ---: | ---: |
| 6x64 | 8.95 ms | 7.60 ms | 5.59 ms | 5.37 ms |
| 10x128 | 42.8 ms | 41.6 ms | 35.8 ms | 35.7 ms |

To measure evaluator throughput including host-device transfers, run the
comparison once you have the GPU lease. It checks that the outputs agree
and reports time per call and leaves per second after warmup.

```sh
PYTHONPATH=. python contrib/benchmark/inference.py --device cuda \
    --size 9 --blocks 6 --channels 64 --batch 1024
```

On the RTX 2060 the benchmark gives, at batch 1024 (800 for 5x5):

| Board, model | Previous evaluator | Folded, FP16, compiled | Speedup |
| --- | ---: | ---: | ---: |
| 5x5, 6x64 | 268,800 leaves/s | 369,900 leaves/s | 1.38x |
| 9x9, 6x64 | 128,700 leaves/s | 173,900 leaves/s | 1.35x |
| 9x9, 8x96 | 41,700 leaves/s | 49,900 leaves/s | 1.20x |
| 9x9, 10x128 | 26,600 leaves/s | 31,200 leaves/s | 1.18x |

Larger networks gain less because they already keep the GPU busier.
In 9x9 self-play (6x64 warm-started from the 5x5 network, Gumbel 32/8
visits, 1,024 games and 2,048-leaf batches per generation) the evaluator
took over 99% of self-play time. The previous evaluator reached 108,000
and 111,000 leaves/s in two generations. With `compile = true` and the
default buckets, later generations reached 152,000 to 153,000 leaves/s
(1.38x); the first generation is slower while the shapes compile.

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
share of 0.25. The batch limit is one attempt per 32 completed visits,
rounded down and kept between 8 and 64. Waiting visits count in full for
exploration and as 0.3 of a loss for value. The search finishes the batch
as soon as more than eight descents reach a waiting leaf.

Inference uses buckets of 1, 2, 4, 8, 16, 32 and 64 leaves. Add
`--device cuda --compile` to compile the network. Eager inference is the
default because compilation can delay the first move.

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
generations 150 and 300 are within each other's error bars.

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

## 9x9 results

`quoridor/nn/configs/9x9.toml` trains the 6x64 network on 5x5, 7x7 and 9x9
boards, weighted 0.1, 0.2 and 0.7, with the Gumbel root, 64 or 16
simulations per move and compiled FP16 inference. Start it from the 5x5
generation-300 network with `--init`, as shown in "Run and resume"; resume
it with `--resume` on the same device.

On the RTX 2060, 2,000 generations took 6.95 hours. Each generation played
1,024 games; self-play produced a median of 1,470 training positions/s and
165,000 evaluated leaves/s with a mean of 626 leaves per evaluator call.

| Generation | Loss | Value accuracy | Mean 9x9 game length | Draw rate |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.89 | 0.66 | 68.9 | 0.042 |
| 50 | 1.49 | 0.75 | 80.5 | 0.006 |
| 100 | 1.36 | 0.75 | 71.4 | 0.000 |
| 250 | 1.17 | 0.77 | 72.2 | 0.011 |
| 500 | 1.18 | 0.80 | 63.5 | 0.002 |
| 1000 | 1.15 | 0.80 | 59.0 | 0.005 |
| 1500 | 1.13 | 0.81 | 57.2 | 0.000 |
| 2000 | 1.13 | 0.80 | 63.0 | 0.001 |

To rate a checkpoint, copy `quoridor/arena/configs/nn-9x9.toml` and replace
`CHECKPOINT.pt` with its path. Both engines get 1000 ms per move; the
network uses CUDA and the alpha-beta engine one thread. Four games at a time
fit on a 24-thread machine without either side running short of CPU.

```sh
python -m quoridor.arena --config /path/to/nn-9x9.toml --jobs 4 \
    --out runs/arena/9x9-2000 --json
```

Ratings against the tuned alpha-beta engine on 9x9 with 10 walls each:

| Generation | Games | Score (W-D-L) | Elo of the network |
| ---: | ---: | ---: | ---: |
| 250 | 40 | 27-2-11 | +147 +/- 117 |
| 500 | 40 | 28-1-11 | +158 +/- 119 |
| 1000 | 40 | 35-0-5 | +338 +/- 163 |
| 1500 | 40 | 39-0-1 | +636 +/- 345 |
| 2000 | 200 | 190-1-9 | +521 +/- 113 |

Draws are games that reached the 200-ply limit. The network already beat
alpha-beta after 250 generations and kept improving until about generation
1500; generations 1500 and 2000 are within each other's error bars. The
200-game result for generation 2000 had no crashes, timeouts or illegal
moves.
