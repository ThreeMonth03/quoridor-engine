# The Great Escape

Build the standalone C++17 bot and run a series from the repository root.
Use Python 3.12 or later and a POSIX system for the local referee.

```sh
mkdir -p build/great_escape
g++ -std=c++17 -O2 -Wall -Wextra -Werror contrib/great_escape/bot.cpp \
    -o build/great_escape/bot
python -m contrib.great_escape.match --games 200 --seed 63 \
    build/great_escape/bot 'python -m contrib.great_escape.baseline'
```

Quote each bot command that contains arguments. The runner starts fresh
processes for every game, alternates the two seats, and reports each bot's
win count, score, forfeits, and slowest turn. A first-place tie splits one
point among the leaders. The 100 ms deadline covers the referee's write and
read, including first-turn startup. Use `--timeout-ms` to set a different
limit. Bot stderr is discarded.

Give a third command to play three-player matches and rotate all three seats.
For example, run the C++ bot against two copies of the baseline.

```sh
python -m contrib.great_escape.match --games 12 --seed 63 \
    build/great_escape/bot 'python -m contrib.great_escape.baseline' \
    'python -m contrib.great_escape.baseline'
```

## Rules and local assumptions

The board is 9 by 9, with coordinates increasing right and down from the
upper-left cell. Seat 0 races from the left edge to the right, and seat 1
from the right edge to the left. Seat 2, when present, starts on top and aims
for the bottom. Each starting row, or starting column for seat 2, is drawn
independently and uniformly. A pawn can move one cell up, down, left, or
right if that step stays on the board and crosses no wall. Pawns may occupy
the same cell.

A wall blocks two cell adjacencies. At anchor `(x, y)`, a horizontal wall
blocks travel across the top of `(x, y)` and `(x + 1, y)`. A vertical wall
blocks travel across the left of `(x, y)` and `(x, y + 1)`. Both blocked
adjacencies must be on the board. Walls may touch at endpoints, including a
vertical wall between the ends of two horizontal walls. They may neither
share a blocked adjacency nor intersect at their midpoints. A wall must
leave a route to the goal edge for every active pawn. Each player starts
with 10 walls in a two-player match. For three players the referee assumes
six walls each, adjustable with `--three-walls`.

A turn consists of a step or a wall placement. Invalid actions and exceeded
deadlines forfeit the game. A two-player match ends at the first arrival or
forfeit. In a three-player match, arrivals take places in order and leave the
board, and forfeits leave the board and take the lowest available places in
the order they occur. The remaining players continue. The local limit is
100 rounds, with one action from each active player per round. Any pawns
still on the board after round 100 share the next available place.

## Bot protocol and search

The referee sends four initial lines containing the width, height, number of
players, and the bot's zero-based seat. On each turn it sends one `x y
wallsLeft` line per seat in order, using `-1 -1 -1` for an inactive player.
The next line is the wall count, followed by that many `x y H|V` lines.
The bot replies with one flushed line containing `LEFT`, `RIGHT`, `UP`,
`DOWN`, or `x y H|V`, with an optional message of up to 20 characters.

The C++ bot uses breadth-first path distances and wall inventory to evaluate
positions. It examines step moves and walls intersecting a shortest rival
route, with iterative-deepening alpha-beta and a legal shortest-step
fallback. With two rivals active, it searches up to four plies and considers
the strongest single reply from either rival before its next move. With one
rival active, it searches up to eight plies in turn order. In a three-player
match, every pawn step the bot chooses must shorten its current path, which
prevents sideways cycles on an unchanged board. Search is limited to 48 ms
after reading the first pawn line to leave time for process scheduling and
I/O. The Python baseline follows a shortest path and tries a delaying wall
if the nearest rival has a shorter route.

## Submit to CodinGame

Sign in with the maintainer's account and open The Great Escape puzzle.
Select C++ with C++17 support and paste all of `bot.cpp` into the editor.
Run the puzzle's tests, then submit the source from the puzzle interface to
enter the leaderboard.
