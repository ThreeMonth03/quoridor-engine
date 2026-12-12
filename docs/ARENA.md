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
