# Local web UI

![A 9x9 game against the search engine in the web UI](images/ui.png)

From the repository checkout, start the server and open
[http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser. When
running from WSL2, open the same address in your Windows browser.

```sh
python -m quoridor.ui
```

The server uses `build/release/bin/quoridor_engine` when that binary exists.
Run `make build` to build it. Without that binary, the server starts the
Python reference engine. The UI needs no browser build step or Python
packages beyond the standard library for the built-in players.

Use `--engine` to pass a different QTP command, including any arguments.
Use `--host` or `--port` to change the listening address. Press Ctrl+C in
the terminal to shut down the server and its engine processes.

```sh
python -m quoridor.ui --engine "python -m quoridor.reference.engine" --port 8000
```

A separate QTP process uses the `search` player to analyse positions.
Use `--analysis-time-ms` to set its time per position (default 500 ms,
0 disables analysis), and `--analysis-threads` to set its search threads
(default 2). The analyser uses a 64 MB hash and asks for three lines when
the engine supports those options. Engine seats use one line and have
priority. The analyser works through missed positions when those seats
are idle, including after the game ends.
Engines that omit QTP scores can still supply hints. The Python reference
engine is one example.

With **Best move** enabled, **Recommended moves** lists up to three moves
on a human turn. Hover, focus, or tap a row to outline its move and expected
reply. In review, a played move in the list is compared with the first
recommendation in percentage points. Engines that lack the option provide
one move. To use a checkpoint for analysis, pass the network QTP command
to `--engine`.

### Strength at 500 ms

Three lines scored 104 wins and 96 losses against one line in the
alpha-beta arena (+14 Elo, 95% CI -34 to +62). The interval includes
zero. All 200 games ended at the goal.

To repeat the match, use the same engine binary for both sides. Set
`multipv` to 1 and 3, `threads` to 2, `hash` to 64 MB, and `movetime` to
500 ms. Use 100 seat-swapped opening pairs on 9x9 with 10 walls per
player, a 160-ply cap, four opening plies, seed 73, and three concurrent
games. See the [arena configuration](ARENA.md).

## Play against a checkpoint

Build the native Python extension with `make build`, then start the UI
in the Python environment with PyTorch installed.

```sh
python -m quoridor.ui --network runs/9x9/ckpt-NNNN.pt
```

In **New game**, choose a 9 by 9 board with two players. Leave one seat
set to **Human** and set the other to **Engine** with **Network** as its
player. The seat's time per move is the network's MCTS time limit.
Use `--network-device cpu` or `--network-device cuda` to select a device.
The default, `auto`, uses CUDA when PyTorch reports it is available.
Add `--network-compile` to compile CUDA inference. Compilation can delay
the first move.

The server loads the checkpoint on CPU before listening and exits if loading
fails. Starting a network game can take several seconds while the engine
loads. If the engine rejects the selected game settings, the setup dialog
shows the reason. The chart and best-move hint still use the separate
search analyser.

## Play

- Select **New game** or press **N** to choose the board size, player
  count, and walls per player. Set each seat to human or engine. Engine
  seats have a player option and a time limit per move in milliseconds.
  Starting a game replaces the server's current game.
- The page follows your system's light or dark appearance. Pawns show
  seat initials, and each goal edge uses that seat's line pattern. On a
  [narrow screen](images/ui-phone.png) the turn and the win probability
  follow the board.
- Select a highlighted square to move your pawn toward your goal edge.
  Hover over a groove to preview a wall at the nearest
  junction along that groove. Near the junction, aim to the left or right
  for a horizontal wall, or above or below for a vertical wall. A tie
  previews a horizontal wall. On a touchscreen, tap the groove to preview
  a wall and tap the same spot again to place it. The hint below the board
  says whether the wall is available. With the keyboard, Tab to a legal
  square or wall and press Enter or Space to play it.
- A ring marks the square the last pawn move came from. If the most recent
  action was a wall placement, that wall is thicker until the next action.
- **Win probability** shows the chances at the displayed position and the
  change since the last move in percentage points. The chart starts at
  ply 0. Two-player games plot South with a 50% reference line.
  Four-player games use a different line pattern and an end label for
  each seat. The bar beside the board shows the chances for all seats.
- Select a move in the list or tap, click, or drag across the chart to
  review a position. Left and Right step through the game. Home goes to
  the start. End, Escape, and **Back to live** return to the current
  position. You can only play moves at the live position.
  ![Reviewing a mistake in the light appearance](images/ui-review.png)

- The list and chart mark losses in the mover's win probability of at least
  10, 20, and 30 percentage points with `?!`, `?`, and `??`. The symbols
  appear on the line at the move. Select a ply to see its mark when
  several marks are close together. The mark
  shows the recommended move and the mover's chance before the move.
  A mark requires probabilities on both sides of the move and is skipped
  if the mover followed the recommendation.
- Turn on **Best move** to see the recommendation and a fainter outline
  for the expected reply. During review, a dotted outline shows what was
  actually played next, even with **Best move** off. A recommended pass
  highlights **Pass turn** in live play. Passes in review appear as text
  below the board.
- The **Engine analysis** panel shows depth, evaluation, and principal
  variation from the engine seat's search when it supplies them. The
  evaluation names that seat and gives mate distances in plies.
- Select **Undo** or press **U** to rewind to before the most recent
  human action. This returns you to live play and removes the later moves
  and chart points.
- When the game ends, the board overlay and turn panel show the winner or
  draw. Select **New game** on the board to open setup. See
  [Rules and notation](RULES.md) for the details behind the board and
  move list.

## Snapshot API

`GET /api/options` returns an `engine_players` array for game setup.
It includes `network` when the server starts with a valid checkpoint.

Successful game creation, read, move, and undo responses include an
`analysis` list in ply order. Ply 0 is the starting position; ply `n`
is the position after the first `n` actions in `record`.

| Field | Value |
|---|---|
| `ply` | Number of actions already played |
| `seat` | Zero-based seat to move |
| `depth`, `score_type`, `score` | Last reported QTP depth and score, or `null` when absent |
| `action` | Recommended action in QTP notation |
| `pv` | Search line starting with the recommendation, or just that recommendation when there is no matching line |
| `win_probability` | Array of win probabilities in seat order, or `null` when the score is unavailable |
| `candidates` | Up to three moves in engine rank order, each with `action`, `pv`, and `win_probability` |

At the terminal ply the seat, depth, score fields, and action are `null`.
The PV and candidate list are empty. The winner gets probability 1 and
other seats get 0. A draw gives every seat 0. The snapshot's
`analysis_pending` is true while there are positions left to analyse.
`analysis_error` gives an analyser failure or `null`. Disabling analysis
yields an empty list and clears the pending flag.

## Calibration

For the seat to move, the model uses
`P(win) = 1 / (1 + exp(-(intercept + slope * score / 100)))` for a QTP
`cp` score from alpha-beta search. With the network engine the analyser
uses the mover's outcome share from the branch value. QTP mate wins and
losses give that seat 1 and 0 respectively.
The remaining probability is divided equally among opponents because QTP
supplies a single score from the seat-to-move perspective. A four-player
mate loss gives equal probability to the three opponents.

Run the fit from the repository root after building the native engine.
The script uses NumPy.

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python contrib/calibration/win_probability.py \
    --jobs 8 --save runs/calibration.json
PYTHONPATH=. python contrib/calibration/win_probability.py --load runs/calibration.json
```

`--save` keeps the played games and `--load` refits them without playing.
The 2026-12-13 run used seed 48, 9x9 boards, standard wall counts, the
64 MB hash, and the default analysis time and threads (500 ms, 2 threads)
with 8 games in parallel on 24 logical CPUs. Each opening has 2 to 8
uniformly sampled legal actions. Search plays from there to a win or the
160-ply limit. Every fifth game is held out by game index. Drawn games
are excluded from the likelihood and evaluation, so the model estimates
win probability conditional on a decisive outcome. The seeded openings
and split are reproducible. Search depth under a wall-clock limit can
vary with the machine and its load.

The two logistic coefficients are fitted by maximum likelihood on the
training `cp` scores. The held-out metrics include mates, with
probabilities clipped to \[0.000001, 0.999999\] for log loss. The constant
baseline predicts `1 / players` for every held-out position.

| Players | Games (draws) | Train games | Train cp positions | Test games | Test scored positions | Intercept | Slope per step |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 400 (11) | 320 | 14,695 | 80 | 4,771 | -0.099848083 | 0.395390124 |
| 4 | 200 (6) | 160 | 11,770 | 40 | 3,379 | -0.392042739 | 0.221540741 |

| Players | Model log loss | Baseline log loss | Model calibration error | Baseline calibration error |
|---|---:|---:|---:|---:|
| 2 | 0.367588 | 0.693147 | 3.62% | 0.39% |
| 4 | 0.523907 | 0.567293 | 4.44% | 0.45% |

Calibration error is the position-weighted mean absolute difference
between predicted and observed rates in each bucket. The tables report
held-out outcomes for the seat to move. The last row gives the constant
baseline across the same positions.

| Predicted range | 2p positions | 2p mean prediction | 2p observed | 4p positions | 4p mean prediction | 4p observed |
|---|---:|---:|---:|---:|---:|---:|
| 0-10% | 872 | 1.64% | 0.80% | 311 | 4.63% | 4.50% |
| 10-20% | 230 | 14.86% | 6.96% | 829 | 15.13% | 17.97% |
| 20-30% | 290 | 25.13% | 15.17% | 1,175 | 25.01% | 23.49% |
| 30-40% | 480 | 35.63% | 35.21% | 710 | 33.73% | 25.49% |
| 40-50% | 470 | 45.37% | 44.47% | 210 | 43.27% | 57.14% |
| 50-60% | 556 | 54.92% | 49.64% | 75 | 53.44% | 70.67% |
| 60-70% | 401 | 64.97% | 72.32% | 21 | 64.55% | 90.48% |
| 70-80% | 311 | 74.77% | 85.85% | 8 | 71.31% | 100.00% |
| 80-90% | 253 | 84.51% | 90.91% | 0 | - | - |
| 90-100% | 908 | 98.36% | 98.68% | 40 | 100.00% | 100.00% |
| Constant | 4,771 | 50.00% | 50.39% | 3,379 | 25.00% | 25.45% |

Positions from one game are strongly correlated, so the held-out buckets
are noisier than their position counts suggest: resampling the 400
two-player games gives a 95% interval of 22.7% to 31.2% for the observed
rate in the 20-30% bucket. Fitted on all 400 games, the same two-parameter
curve is within 2.5 percentage points of the observed rate in every
bucket. A score-only curve also ignores the game phase, which matters most
in four-player games.
