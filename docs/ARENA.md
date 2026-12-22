# Quoridor arena

From the repository root, use Python 3.12 or newer to run the reference
baseline. The 5x5 game has a short ply limit for a quick smoke test.

```sh
python -m quoridor.arena --config baselines \
    --games 20 --seed 1 --jobs 2 --out runs/reference-arena --json
```

Run `make build` to produce `build/release/bin/quoridor_engine`, then
run the 9x9 comparison with the same entry point.

```sh
python -m quoridor.arena --config cpp-baselines \
    --games 200 --seed 1 --jobs 2 --out runs/cpp-arena --json
```

The built-in configurations live in `quoridor/arena/configs/`. Pass a
built-in name without `.toml` or a path to a TOML file. An existing path
takes precedence over a built-in name.

The `[game]` table sets the board and ply limit. The `[arena]` table sets the
game count, opening plies, schedule seed, and rating anchor. Each `[[engines]]`
entry has a distinct name, a command array resolved from the working
directory, and optional QTP `options` and `go` limits. The arena replaces
`{python}` anywhere in a command array with the path to its own Python
interpreter. Set an engine's `timeout` in seconds to override the default
of 2 seconds plus five times its requested `movetime`. The arena sets
engine seeds for each game.

Keep the configuration, game count, seed, and engine versions fixed to
repeat the schedule. Two-player pairings swap seats on the same opening.
Four-player groups rotate through all four seats. Deterministic engines
repeat their moves given the same game seeds. Timing fields and engines
using wall-clock search limits can vary between runs.

The table reports Elo relative to the anchor at zero, the half-width of the
95% confidence interval, and games played. Pair counts are from the first
engine's perspective. Draws count as half a win. In four-player games the
winner scores a win over each opponent. Each pair scores a draw in a drawn
game. If a seat forfeits, each other seat scores a win over that seat.
`unbounded` indicates one-sided results relative to the anchor. `unrated`
indicates that the results cannot relate an engine's rating to the anchor.

After the table, the arena prints game end counts for `goal`, `max_plies`
(ply limit), and the forfeit categories `crash` (engine exits or its input
pipe fails), `timeout`, `illegal_move`, and `qtp_error` (other QTP errors
during play). An engine launch, QTP handshake, or game setup failure aborts
the run with an error and a nonzero exit status before writing results.

The output directory contains `games.jsonl` and, with `--json`,
`ratings.json`, which includes the same counts in `end_reasons`.
To replay a game, start from its `config` and apply `record`
in order using the [reference rules](RULES.md). The full record
includes the opening. Opening moves have zero recorded search time.
Forfeits identify the offending seat and reason, with a replay that ends
at the last legal position.

## Compare with Claustrophobia

Build the Python extension and get the
[Claustrophobia v1.3.1 weights](../contrib/external/README.md#claustrophobia-qtp-adapter).
Copy the built-in configuration and replace `CHECKPOINT.pt` with the
path to the checkpoint to test.

```sh
export QUORIDOR_CLAUSTROPHOBIA_WEIGHTS="$HOME/.cache/quoridor-engine/external/claustrophobia/champion.pt"
mkdir -p runs
cp quoridor/arena/configs/nn-vs-claustrophobia.toml runs/nn-vs-claustrophobia.toml
# Set the checkpoint path in runs/nn-vs-claustrophobia.toml.
python -m quoridor.arena --config runs/nn-vs-claustrophobia.toml \
    --out runs/nn-vs-claustrophobia --json
```

The configuration uses CUDA for both networks, 100 games, and 400 nodes
per side. Each pair swaps seats on the same four-ply random opening.
Both engines use the native neural search. To repeat the one-node match,
set both `go` limits to `{ nodes = 1 }` and pass `--games 60`.
Set both `--device` arguments to `cpu` for a CPU run.

The generation 2000 network of the first 9x9 run loses this match clearly:

| Nodes per move | Games | Wins | Draws | Losses | Elo (95% CI) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 60 | 17 | 0 | 43 | -161 +/- 98 |
| 400 | 100 | 11 | 0 | 89 | -363 +/- 109 |

Equal nodes compare the networks, not the two projects: the external
network runs inside this project's search. It has 7.1 million parameters,
15 times as many as the generation 2000 network.

## Search strength

The table records how the alpha-beta search of #20 was tuned. Each stage
was kept only when its gain over the previous build at 100 ms per move had a
95% confidence interval above zero (paired openings, one thread, 16 MB hash).

| Change | Games | Elo over the previous build |
| --- | ---: | ---: |
| Late reductions for quiet wall moves | 200 | +139 +/- 52 |
| Wall-reserve weight 1.5x | 200 | +198 +/- 56 |
| Wall-reserve weight 2x | 400 | +39 +/- 34 |
| 8 threads vs 1 thread, same build, 100 ms | 240 | +50 (95% CI +5 to +94) |
| Root race cost when behind on walls (no retreating shuffles) | 400 | +28 (95% CI -6 to +62) |

The last change fixes a game lost to `greedy` by shuffling the pawn back and
forth; it is kept for that reason with a non-negative estimate. With it the
20-game `SearchStrength` test against `greedy` won 60 of 60 games in three
runs on a loaded machine.

At one second per move with one thread, the final build scored 24-0
against `greedy` and `random`, 15-1-8 against the untuned build, and
against gorisanson/quoridor-ai 40-0 at 2,500 simulations, 36-4 at 7,500
and 37-3 at 20,000 (40 games each; see
[contrib/external](../contrib/external/README.md)).

Reproduce the current build's results from the repository root after
`make build`. The gorisanson match also needs Node and
`QUORIDOR_GORISANSON_DIR` pointing to a checkout of gorisanson/quoridor-ai.
Nightly tests use commit `e15d6e7825e6f7c2f3a41de0ecef1af7aa290f1e`.

```sh
python -m quoridor.arena --config strength --jobs 8 --out runs/strength --json
python -m quoridor.arena --config threads --games 160 --seed 73 --jobs 2 \
    --out runs/threads --json
python -m quoridor.arena --config search-vs-gorisanson --jobs 6 \
    --out runs/search-vs-gorisanson --json
```

To compare two builds, copy each binary under `runs/engines/` (ignored by
git) before rebuilding and point a configuration's engine commands at
them. Budget CPU threads across concurrent games: each game can run the
eight-thread engine during its turn. Check the confidence interval and the
end reasons before attributing wins to search strength.

The standalone engine defaults to a 256 MB transposition table and up
to eight hardware threads. An unconstrained `go` uses a 1000 ms move
budget. Threads share the transposition table in two-player search.
Four-player searches and searches with a node limit run on one thread.
