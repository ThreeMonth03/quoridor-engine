# Rules and notation

This document is the normative specification of the game implemented by this
project. The C++ core and the Python reference implementation are written
independently from it, and the differential tests compare them. Where this
document says MUST, both implementations behave exactly as stated; nothing is
left to the implementer.

The rules follow the official Gigamic rules for 2 and 4 players. The two
points where common implementations differ are decided in
[Pawn moves](#pawn-moves) and [Pass](#pass).

## Configuration

A game is defined by four integers:

| Field | Range | Meaning |
|---|---|---|
| `size` | 3 to 9 | The board has `size` x `size` squares. |
| `players` | 2 or 4 | Number of seats. |
| `walls` | 0 to 20 | Walls each player holds at the start. |
| `max_plies` | 0 or more | Ply limit; 0 means no limit. |

The standard game is `size=9, players=2, walls=10, max_plies=0`. The standard
4-player game uses `walls=5`. Tools that omit `walls` use these defaults.

## Board and coordinates

Squares have zero-based coordinates `(x, y)` with `0 <= x, y < size`. `x` grows
to the east (right) and `y` grows to the north (up).

A square is written as a column letter followed by a row number:
`x = 0, 1, 2, ...` is `a, b, c, ...` and `y = 0, 1, 2, ...` is `1, 2, 3, ...`.
On the standard board the squares run from `a1` (south-west corner) to `i9`
(north-east corner).

Two squares are adjacent when they differ by one in exactly one coordinate.
The boundary between two adjacent squares is an *edge*. A wall blocks edges.

## Seats, start squares and goals

Let `m = size // 2` (integer division) and `n = size - 1`.

| Seat | Players | Name | Start square | Goal |
|---|---|---|---|---|
| 0 | 2 and 4 | South | `(m, 0)` | row `y = n` |
| 1 | 4 only | West | `(0, n - m)` | column `x = n` |
| 2 (seat 1 with 2 players) | 2 and 4 | North | `(n - m, n)` | row `y = 0` |
| 3 | 4 only | East | `(n, m)` | column `x = 0` |

With 2 players the seats are numbered 0 (South) and 1 (North). With 4 players
they are 0 South, 1 West, 2 North, 3 East: clockwise seen from above, and
each start square is the previous one rotated by a quarter turn clockwise.

Examples: on 9x9 South starts on `e1` and North on `e9`; with 4 players West
starts on `a5` and East on `i5`. On a 4x4 board (`m = 2`) the 4-player start
squares are `c1`, `a2`, `b4` and `d3`.

Seat 0 moves first. Turns pass to seat `(seat + 1) % players`.

## Walls

A wall is two squares long and lies in the groove between squares. It is
identified by its *anchor* square `(x, y)` with `0 <= x, y <= size - 2` and its
orientation:

- A **horizontal** wall at `(x, y)` blocks the edges between `(x, y)` and
  `(x, y + 1)` and between `(x + 1, y)` and `(x + 1, y + 1)`.
- A **vertical** wall at `(x, y)` blocks the edges between `(x, y)` and
  `(x + 1, y)` and between `(x, y + 1)` and `(x + 1, y + 1)`.

In other words, the centre of the wall is the north-east corner of its anchor
square. There are `2 * (size - 1)^2` wall positions: 128 on the standard
board.

## Actions

On each turn the player to move takes exactly one action: move their pawn,
place a wall, or pass when nothing else is legal.

### Pawn moves

Let the player's pawn stand on `p`. For each of the four directions `d`
(north, east, south, west), let `q` be the neighbour of `p` in direction `d`.
The direction contributes destinations as follows:

1. If `q` is off the board or the edge `p`-`q` is blocked by a wall, the
   direction contributes nothing.
2. If `q` is empty, `q` is a destination (a *step*).
3. If `q` holds another pawn, let `r` be the neighbour of `q` in direction `d`:
   1. If `r` is on the board, the edge `q`-`r` is not blocked, and `r` is
      empty, then `r` is a destination (a *straight jump*).
   2. If `r` is off the board or the edge `q`-`r` is blocked by a wall, then
      each of the two neighbours `s` of `q` perpendicular to `d` is a
      destination (a *diagonal jump*) when `s` is on the board, the edge
      `q`-`s` is not blocked and `s` is empty.
   3. If `r` holds a pawn, the direction contributes nothing. A pawn never
      jumps over two pawns, and a pawn behind the jumped pawn does not permit
      a diagonal jump.

The set of pawn-move destinations is the union over the four directions
(a square reachable in two ways is one destination). A move is written as its
destination square, whatever kind of move it is.

### Wall placement

Placing the wall `w` is legal when all of the following hold:

1. The player has at least one wall left.
2. No placed wall *overlaps* `w`. A horizontal wall at `(x, y)` overlaps the
   horizontal walls at `(x - 1, y)`, `(x, y)` and `(x + 1, y)` and the
   vertical wall at `(x, y)` (the two would cross). Symmetrically, a vertical
   wall at `(x, y)` overlaps the vertical walls at `(x, y - 1)`, `(x, y)` and
   `(x, y + 1)` and the horizontal wall at `(x, y)`.
3. After placing `w`, every player's pawn can still reach that player's goal
   by a sequence of steps between adjacent squares over unblocked edges.
   Pawns do not block this path; only walls do. All players are checked, not
   only the opponents of the player placing the wall.

Placing a wall decrements the player's wall count by one. Walls are never
removed.

### Pass

A player MUST pass when they have no legal pawn move and no legal wall
placement, and MAY NOT pass otherwise. Passing changes nothing but the player
to move and the ply count.

With 4 players a forced pass happens when pawns and walls enclose a pawn
whose player has no legal wall placement. With 2 players it cannot happen:
a pawn without a move would need the opponent as its only open neighbour,
with no open edge beyond the opponent, which closes both pawns into two
adjacent squares that cannot touch both goal rows.

## End of the game

- A player **wins** as soon as their pawn stands on their goal row or column
  after their own action. The game ends immediately; the remaining players do
  not move.
- Otherwise, when `max_plies > 0` and the number of actions taken (passes
  included) reaches `max_plies`, the game ends in a **draw**.
- A finished game has no legal actions.

The win check comes first: a winning action on the last allowed ply is a win.

## Notation

| Action | Form | Example |
|---|---|---|
| Pawn move | destination square | `e2` |
| Horizontal wall | anchor square + `h` | `e3h` |
| Vertical wall | anchor square + `v` | `e3v` |
| Pass | `pass` | `pass` |

Notation is lowercase ASCII without spaces. A string that is malformed, names
a square outside the board, or names an action that is not legal in the
current position is rejected. A game record is the list of actions from the
start position, separated by single spaces.

## Perft

`perft(state, depth)` counts move sequences:

- `perft(state, 0) = 1`;
- for `depth >= 1`, `perft(state, depth)` is the sum of
  `perft(child, depth - 1)` over every legal action of `state`, where `child`
  is the state after that action. A finished game contributes 0, and a
  forced pass counts as one action.

Check values for the standard 2-player start: `perft(1) = 131` (3 pawn
moves and 128 walls) and `perft(2) = 16677`.

## Examples

Each example gives a configuration, a game record from the start position,
and the expected result for the player to move. Pawn-move sets are listed in
notation order and exclude walls.

### 1. Start position

`size=9, players=2, walls=10`. Record: empty.
South to move. Pawn moves: `d1 e2 f1`. Legal actions: 131.

### 2. Straight jump

`size=9, players=2, walls=10`. Record: `e2 e8 e3 e7 e4 e6 e5`.
North (on `e6`) to move; South stands on `e5` and `e4` is empty.
Pawn moves: `d6 e4 e7 f6`.

### 3. Diagonal jump caused by a wall

`size=9, players=2, walls=10`. Record: `e2 e8 e3 e7 e4 e6 e3h e5 a8h`.
North (on `e5`) to move; South stands on `e4` and the wall `e3h` blocks the
edge behind it. Pawn moves: `d4 d5 e6 f4 f5`. South has 8 walls left.

### 4. Diagonal jump at the board edge

`size=5, players=2, walls=3`. Record: `c2 b5 c3 c5 c4 a1h`.
South (on `c4`) to move; North stands on `c5` on the edge row.
Pawn moves: `b4 b5 c3 d4 d5`. Moving to `b5` or `d5` wins.

### 5. No jump over two pawns

`size=5, players=4, walls=2`. Record: `c2 b3 c4 d3 a4h c3 d1h a1h`.
South (on `c2`) to move; West stands on `c3` and North on `c4`.
Pawn moves: `b2 c1 d2`.

### 6. Forced pass

`size=3, players=4, walls=1`. Record: `b1v b2 a1v c3`.
South (on `b1`, no walls left) to move. `a1v` blocks the west, `b1v` blocks
the east, and West on `b2` has North on `b3` behind it.
Legal actions: `pass`.

### 7. Overlapping walls

`size=9, players=2, walls=10`. Record: `e3h`.
North to move. `d3h`, `e3h`, `f3h` and `e3v` are illegal (overlap);
`c3h`, `g3h`, `d3v` and `f3v` are legal.

### 8. Wall that would cut a path

`size=3, players=2, walls=2`. Record: `a1h`.
North to move. `b1v` is illegal: with `a1h` it would leave South on `b1`
able to reach only `a1`. `b2v` is illegal too: it would shut North on `b3`
into `a2 a3 b2 b3`. `b2h` is legal.

### 9. Win by jumping

`size=3, players=2, walls=0`. Record: `b2 b1`.
North jumped over South onto row 1 and won. The game is finished; there are
no legal actions.

### 10. Ply limit

`size=9, players=2, walls=10, max_plies=2`. Record: `e2 e8`.
The game is a draw: finished, no winner, no legal actions.
