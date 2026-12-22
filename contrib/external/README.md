# Third-party engine adapters

This directory holds adapters that connect third-party engines to QTP.
See [the protocol specification](../../docs/PROTOCOL.md).

## Gorisanson QTP adapter

Run the adapter from the repository root with Node 20 or later and a separate
checkout of [gorisanson/quoridor-ai](https://github.com/gorisanson/quoridor-ai)
(MIT).

```sh
export QUORIDOR_GORISANSON_DIR="$HOME/.cache/quoridor-engine/external/quoridor-ai"
node contrib/external/gorisanson_qtp.js
```

The adapter loads `src/js/game.js` and `src/js/ai.js` from that checkout at run
time. It starts a standard game and accepts [QTP](../../docs/PROTOCOL.md) on
standard input. The `external` arena configuration pairs it with the Python
reference engine in `greedy` mode. Run the arena from the repository root
with Node on `PATH` and the same environment variable exported.

```sh
python3 -m quoridor.arena --config external --games 8
```

### Game and search options

The adapter supports the 9x9, two-player game, wall inventories from 0 to 20
per player, and QTP's `max_plies` draw rule. Other QTP board sizes and
four-player games return `error unsupported configuration`.

`player=search` is the upstream MCTS with the UI's UCT constant of 0.2.
`player=greedy` moves toward the goal without placing walls, and `player=random`
chooses uniformly among legal actions. `seed` controls the pseudorandom
choices. Fixed node and depth limits give repeatable choices with the same
seed and command sequence. Time limits and `stop` can change how many rollouts
finish.

`simulations` sets the maximum rollouts per `go` (100 to 200,000, default
7,500). The upstream UI maps levels as follows.

| Level | Simulations |
| --- | ---: |
| Novice | 2,500 |
| Average | 7,500 |
| Good | 20,000 |
| Strong | 60,000 |

`go nodes` lowers the rollout budget, `go depth` limits tree expansion, and
`go movetime` sets a wall-clock budget in milliseconds. A worker checks the
limits between rollouts. If the deadline or `stop` prevents the worker from
returning a tree move, the adapter returns a legal shortest-path pawn move.
`info` reports completed rollouts when the worker can provide a count, including
zero for upstream opening moves that bypass search.

### Rules compatibility

The upstream two-player pawn moves include straight jumps and both kinds of
diagonal jump in [RULES.md](../../docs/RULES.md). `legal` uses the upstream
board's pawn and wall checks, translated into ASCII-sorted QTP notation.
The adapter enforces the wall inventory and ends the game at the QTP ply limit.
The upstream opening heuristic can propose a wall without checking inventory,
overlap, or path legality. The adapter validates that choice and uses the
upstream tree's choice when the opening wall is illegal.

Run the differential checks with the same environment variable exported.

```sh
python3 -m pytest tests/external/test_gorisanson.py
```

## Claustrophobia QTP adapter

Download the TorchScript `champion.pt` to a directory outside this checkout.
Use the weights from the [Claustrophobia v1.3.1 release][release].
The 20-plane format follows the definition in `src/encode.rs` from
[Plaaasma/Claustrophobia][claustrophobia] (MIT).
The adapter uses this project's search and supports 9x9 games with two
players.

```sh
export QUORIDOR_CLAUSTROPHOBIA_WEIGHTS="$HOME/.cache/quoridor-engine/external/claustrophobia/champion.pt"
python -m contrib.external.claustrophobia_qtp
```

The adapter accepts only the archive with SHA-256
`821bd10f2736fc433c82de4dfc090ab95fc81b524f04fa09e68c4a26e30b496c`.
It checks the digest before loading, since TorchScript archives can run
code. Use `--device cuda` to enable half-precision GPU inference.

The encoder tests run without the archive. Export the weight path to run
the policy and QTP tests too.

```sh
python -m pytest tests/external/test_claustrophobia*.py
```

See [the arena guide](../../docs/ARENA.md#compare-with-claustrophobia) for
checkpoint matches.

[claustrophobia]: https://github.com/Plaaasma/Claustrophobia/tree/v1.3.1
[release]: https://github.com/Plaaasma/Claustrophobia/releases/tag/v1.3.1
