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
checks the remaining run settings against the checkpoint.

## Model and budgets

The model follows [the NN encoding](NN.md). A residual trunk feeds three
spatial policy planes and one pooled pass logit. The value head uses global
mean and max pooling and predicts five outcome logits. Training uses masked
policy cross-entropy, outcome cross-entropy and AdamW weight decay. CUDA
uses channels-last convolutions, FP16 autocast and gradient scaling. The
trainer computes the loss and the evaluator returns probabilities in FP32.

`training.replay_samples` sets the sliding window in positions. The sampler
draws uniformly with replacement and independently reflects half the rows
using the canonical left-right transformation. `training.train_to_sample`
is the number of replay examples consumed per new position, counting
repeated draws. The trainer carries any fraction of a batch across
generations.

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

## Check learning and throughput

Compare the first and last generations in `metrics.csv` for an initial
learning check. `loss` is the mean sum of policy and value cross-entropy over
training steps in that generation. The CSV also reports both components,
policy entropy, value accuracy, full-search positions and completed games
per second, and the number of evaluated leaves per second. Average game
length counts all plies in completed games. Draw rate is the fraction of
completed games that ended in a draw. Both include fast-search moves and
games that contribute no training samples. Resuming preserves prior rows,
which may have blank game metrics.

Sample GPU utilization and memory use during training from a second terminal.

```sh
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
    --format=csv -lms 200
```

Compare utilization with `evaluator_seconds`, `pool_wait_seconds` and
`mean_eval_batch`. Evaluator time includes inference and transfers. Pool
wait measures time the evaluation thread spent waiting for the next native
batch. Both can be compared with the generation's `self_play_seconds`.

After training finishes, compare the tiny checkpoint with uniform-prior
MCTS. Each opening is played twice with the network taking each seat once.
Both sides use the same visit budget and the uniform side uses a neutral
value. The score awards half a point per draw.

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

The shipped `nn-5x5.toml` pins the alpha-beta engine to one thread so that
several games can run in parallel without oversubscribing the CPU. Give
the network engine `"--device", "cuda"` for GPU inference and allow its
startup in `timeout` (30 s), since loading PyTorch and CUDA takes several
seconds.
