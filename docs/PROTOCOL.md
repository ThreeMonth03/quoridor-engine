# Quoridor Text Protocol (QTP)

QTP is the line protocol between an engine process and its clients: the web
UI, the arena and any future platform adapter. It borrows from GTP and UCI.
Actions use the notation of [RULES.md](RULES.md). Where this document says
MUST, every engine and every client behaves exactly as stated.

## Transport

- The client starts the engine as a child process and writes commands to its
  standard input. The engine writes responses to standard output.
- Commands and responses are single lines of printable ASCII ending in `\n`.
  The engine flushes standard output after every line.
- Words are separated by single spaces. Empty input lines are ignored.
  Commands and keywords are lowercase.
- Standard error is free-form logging; clients MUST NOT parse it.

## Responses

Every command produces exactly one *final line*:

- `ok` or `ok <payload>` on success;
- `error <message>` on failure. A failed command changes nothing.

Some commands print *data lines* before the final line: `id`, `option`,
`info` and `#` lines, defined below. The final line of `go` is `bestmove`
instead of `ok`.

The engine processes commands in order. While `go` is running the engine
still reads input: `stop` and `quit` take effect immediately; any other
command waits until `bestmove` has been written.

## Commands

### `qtp`

Handshake. The engine prints its identity and options, then `ok`.

```text
> qtp
< id name quoridor-engine
< id version 0.1.0
< option name player type combo default search var search var greedy var random
< option name threads type spin default 1 min 1 max 64
< option name multipv type spin default 1 min 1 max 5
< ok
```

Option lines have the form
`option name <name> type <spin|combo|string> default <value>` followed by
`min <a> max <b>` for spin options and `var <value>` for each combo choice.

### `newgame [key=value ...]`

Starts a new game and clears the history. Keys: `size`, `players`, `walls`,
`max_plies`, with the ranges and defaults of RULES.md (`size=9`,
`players=2`, `walls` 10 for 2 players and 5 for 4 players, `max_plies=0`).
Unknown keys and out-of-range values are errors.

```text
> newgame size=5 players=2 walls=3
< ok
```

The engine starts in the state of a plain `newgame`.

### `setoption <name>=<value>`

Sets an engine option announced by `qtp`. Engines MUST support:

| Option | Type | Meaning |
|---|---|---|
| `player` | combo | `search` (strongest), `greedy` (steps along a shortest path; places a wall only when it has no pawn move), `random` (uniform over legal actions) |
| `seed` | spin | Seed for every random choice; the same seed and commands give the same moves |

An engine MAY add options such as `threads` or `hash`.
An engine that supports ranked search announces the `multipv` spin option.
Its default is 1. Check the announced maximum before asking for more
lines. The alpha-beta and network engines support up to five.

### `position [action ...]`

Resets to the start of the current game and plays the given actions. If an
action is malformed or illegal the response is
`error illegal action <action> at ply <k>` (`k` counts from 0) and the
position is left as it was before the command.

### `play <action>`

Plays one action in the current position.

### `undo`

Takes back the last action. `error nothing to undo` at the start.

### `legal`

`ok` followed by every legal action in ascending ASCII order of the notation
(the order of Python's `sorted`). A finished game prints a bare `ok`.

```text
> legal
< ok a1h a1v a2h ... d1 e2 f1 ... h8v
```

### `state`

`ok` followed by `key=value` fields, in this order:

| Key | Value |
|---|---|
| `size`, `players`, `walls`, `max_plies` | the game configuration |
| `ply` | actions played so far |
| `to_move` | seat to move, or `-` when the game is over |
| `result` | `ongoing`, `win` or `draw` |
| `winner` | winning seat, or `-` |
| `pawns` | squares of seats 0, 1, ... separated by commas |
| `walls_left` | remaining walls per seat, comma separated |
| `distances` | shortest-path length to the goal per seat, comma separated |
| `placed` | placed walls in play order, comma separated, or `-` |
| `record` | all actions in play order, comma separated, or `-` |

```text
> state
< ok size=9 players=2 walls=10 max_plies=0 ply=3 to_move=1 result=ongoing winner=- pawns=e2,e8 walls_left=9,10 distances=8,8 placed=e3h record=e2,e8,e3h
```

### `go [movetime=<ms>] [depth=<n>] [nodes=<n>]`

Searches the current position for the seat to move. The limits combine:
the search stops at the first one reached. Without limits the engine picks
its own default. The engine prints zero or more `info` lines and then exactly
one `bestmove <action>` line. The best move MUST be legal. On a finished game
the response is `error game over`.

`go` does not play the move; the client sends `play` if it wants it played.

An `info` line has the fields below, each optional except `depth`, in this
order, with `pv` last:

```text
info depth <n> multipv <k> score <cp <n> | win <n> | loss <n>> nodes <n> nps <n> time <ms> pv <action> ...
```

- `score cp <n>`: evaluation for the seat to move in hundredths of a step
  (positive is good for the seat to move).
- `score win <n>` / `score loss <n>`: a forced win or loss for the seat to
  move in `n` plies.

When `multipv` is 1, the engine omits the `multipv` field. For higher
settings, each update is a group numbered from 1 in rank order. Lines in a
group have the same depth and distinct first moves. Rank 1 starts a new
group, even if the depth is repeated. The last published rank 1 starts
with the move returned by `bestmove`. The engine may report fewer lines
than requested, or none if the search stops before the first update.

The alpha-beta engine reports a group after all its lines finish at that
depth. The number of legal moves caps the group size. If a limit or
`stop` interrupts an iteration, the previous group still applies.
The network engine reports groups between batches and at the end. The
first line is the most visited root move and the others are the next most
visited, ordered by score. Each score is the mean value of that branch.
A confident policy can leave the alternatives almost unvisited, so each
of the `multipv` moves with the highest priors gets at least a sixteenth
of the visits. Alternatives need at least four visits to be reported.
The first move has no score when it has no samples. A solved pawn race
reports one move with its exact outcome. In both modes, network `cp` is
100 times the difference between win and loss probability for two seats.
For four seats, it is 100 times the mover's outcome share minus 25.

```text
> go movetime=500
< info depth 1 score cp 0 nodes 131 time 1 pv e2
< info depth 4 score cp 100 nodes 52013 nps 410000 time 127 pv e2 e8 e3 e7
< bestmove e2
```

```text
> setoption multipv=3
< ok
> go depth=1
< info depth 1 multipv 1 score cp 88 nodes 393 time 0 pv e2
< info depth 1 multipv 2 score cp -12 nodes 393 time 0 pv d1
< info depth 1 multipv 3 score cp -12 nodes 393 time 0 pv f1
< bestmove e2
```

### `stop`

Ends a running `go` as soon as possible; the engine then prints its
`bestmove`. Without a running search `stop` prints `ok`.

The network engine finishes the current evaluation batch before returning
on `stop` or `movetime`. It evaluates the root even if a search is stopped
before it starts so it can return a legal move. It reports progress
between batches about every 100 ms and once at the end. The first CUDA
evaluation with compilation enabled can take longer.

### `show`

Prints the board as `#`-prefixed data lines (free-form, for people) and then
`ok`.

### `quit`

The engine exits. It MAY print `ok` first.

## Errors

| Situation | Final line |
|---|---|
| Unknown command | `error unknown command <word>` |
| Bad argument | `error <short description>` |
| Illegal or malformed action | `error illegal action <action>` (`at ply <k>` for `position`) |
| `go` on a finished game | `error game over` |

## Example session

```text
> qtp
< id name quoridor-engine
< id version 0.1.0
< option name player type combo default search var search var greedy var random
< option name seed type spin default 0 min 0 max 2147483647
< ok
> newgame size=9 players=2
< ok
> play e2
< ok
> go depth=3
< info depth 1 score cp 0 nodes 131 time 0 pv e8
< info depth 3 score cp 0 nodes 25210 time 31 pv e8 e3 e7
< bestmove e8
> play e8
< ok
> state
< ok size=9 players=2 walls=10 max_plies=0 ply=2 to_move=0 result=ongoing winner=- pawns=e2,e8 walls_left=10,10 distances=7,7 placed=- record=e2,e8
> quit
```

## Conformance tests

Build the C++ engine with `make build`, then run the suite against
both the C++ and reference engines.

```sh
QUORIDOR_ENGINE=build/release/bin/quoridor_engine \
    python -m pytest tests/qtp/test_conformance.py
```
