# Neural-network encoding

Use this contract to exchange positions and training targets between the C++
engine and Python. The layout is the same on every supported board size
(`3 <= n <= 9`) and uses the coordinates, seats, and notation in
[RULES.md](RULES.md).

## Canonical frame

Rotate the board so the player to move is South and their goal is the north
edge. In a two-player game, rotate by zero or two quarter turns for seats 0
and 1 respectively. In a four-player game, rotate by `k` quarter turns
counter-clockwise for seat `k`. One counter-clockwise quarter turn maps a
square `(x, y)` to `(n - 1 - y, x)`. For wall anchors, the same turn maps
`(x, y)` to `(n - 2 - y, x)` and exchanges horizontal and vertical. A wall's
center is at the north-east corner of its anchor square, which accounts for
the different offset.

Relative seat `r` is absolute seat `(current_player + r) % players`. Relative
seat 0 always has the north goal. The remaining goals are south in two-player
games and east, south, west in four-player games. Array row `y = 0` is the
south edge of the canonical board. This applies to terminal states as well.

## Policy

The flat policy has `3 * n * n + 1` entries. The index within a plane is
`plane * n * n + y * n + x` using canonical coordinates.

| Plane | Action |
| --- | --- |
| 0 | Move the pawn to `(x, y)`, including jumps. |
| 1 | Place a horizontal wall at anchor `(x, y)`. |
| 2 | Place a vertical wall at anchor `(x, y)`. |

The last entry (`3 * n * n`) is `pass`. Wall plane entries with `x = n - 1`
or `y = n - 1` are padding. They are always masked off. The legal mask is
true exactly for the legal actions of the input position and all false for a
finished game. Index conversion uses the geometry alone. For example, `pass`
has an index in every position. Use the mask to test legality. An out-of-range
index or a wall padding index cannot be decoded.

## Features

Each position becomes a contiguous `float32` tensor of shape `(16, n, n)` in
`(plane, y, x)` order.

| Planes | Contents |
| --- | --- |
| 0-3 | One pawn per relative seat. Its square is 1 and all other squares are 0. |
| 4-5 | Placed horizontal and vertical walls, respectively. Placed anchors are 1 and all other entries are 0, including padding. |
| 6-9 | Distance from each square to the relative seat's goal, ignoring all pawns and respecting placed walls. The distance is the shortest path length divided by `n - 1`. Goals are 0, detours can exceed 1, and unreachable squares are -1. |
| 10-13 | Walls left per relative seat, divided by 10 and broadcast across the plane. |
| 14 | Board mask. Every square of the encoded board is 1. |
| 15 | 1 in a four-player game and 0 in a two-player game, broadcast across the plane. |

Absent seats in two-player games have zero pawn, distance, and wall count
planes. Each example uses its own board size. A caller that pads examples
for training must also pad the board mask with zeros and account for the
per-size layout of the policy.

## Value target

Use five categories in order `relative seat 0 win`, `relative seat 1 win`,
`relative seat 2 win`, `relative seat 3 win`, `draw`. For a win, use
`(winner - current_player + players) % players`, where `current_player` is
the mover of the position being labeled and `winner` is the eventual
absolute winning seat. The draw category is always 4. Categories 2 and 3
are unused in two-player games. The category can be used as a class index or
as the location of the 1 in a one-hot target.

## Left-right symmetry

Reflect canonical squares by `x -> n - 1 - x` and valid wall anchors by
`x -> n - 2 - x`. The reflection preserves `y`, orientation, `pass`, and
each wall padding slot. Apply it to the policy and legal mask, and to the
spatial coordinates of all feature planes. In four-player games, also swap
relative seats 1 and 3 in the pawn, distance, and wall count planes and in
the value target. Seats 0 and 2, the draw category, and the order of the
two seats in two-player games are fixed. Applying the mirror twice restores
the original arrays.

## APIs

In C++, include `<quoridor/nn/encoding.hpp>` and link `quoridor_nn`.
`quoridor::nn` provides action index conversion, feature and legal mask
encoding into caller-owned spans, value category encoding, and mirror
helpers. Use `policy_size(n)` for the policy length and `FEATURE_PLANES`
for the channel count. `value_index(state, winner)` takes `-1` for a draw.

In Python, `quoridor._core` exposes the following API. The array operations
require NumPy at runtime.

| Call | Result |
| --- | --- |
| `state.features()` | New `float32` array of shape `(16, n, n)`. |
| `state.policy_mask()` | New `bool` array of shape `(3 * n * n + 1,)`. |
| `state.action_index(notation)` | Canonical policy index of a board-notation string. |
| `state.action_from_index(index)` | Board-notation string in the original frame. |
| `action_to_index(state, action)` | Canonical policy index of a `_core.Action` such as the result of `parse_action`. |
| `index_to_action(state, index)` | `_core.Action` in the original frame. |
| `value_index(state, winner)` | Value category for an absolute seat `winner` or `None` for draw. |
| `encode_batch(states, features, legal_mask)` | Fill two NumPy arrays in place and return `None`. |
| `mirror_features(features)` | New mirrored `float32` feature array, shape `(..., 16, n, n)`. |
| `mirror_policy(policy, n)` | New mirrored array, shape `(..., 3 * n * n + 1)`, preserving dtype. Accepts policies or masks. |
| `mirror_value(value, players)` | New mirrored array, shape `(..., 5)`, preserving dtype. Pass `players` as 2 or 4. |

`encode_batch` takes a list of `B` `GameState` objects of one board size.
Their player counts and other configuration fields may differ. Supply
`features` as a native `float32` array of shape `(B, 16, n, n)` and
`legal_mask` as a `bool` or `uint8` array of shape `(B, 3 * n * n + 1)`.
The output arrays must be writable, aligned, C-contiguous, and disjoint.
Invalid buffers and invalid list entries raise `ValueError` before either
array is filled. An empty list with matching zero-length arrays is valid.
The binding snapshots the input states before releasing the GIL. Keep the
output storage available exclusively to the encoder until the call returns.
The feature mirror accepts aligned, C-contiguous inputs and reads each
example's player count from plane 15.

## Worked 5x5 example

Start a two-player game with three walls per seat. After `c2 c4 a2h`, North
is to move. In the 180-degree canonical frame, North's pawn is at `c2`
(plane 0), South's is at `c4` (plane 1), and the horizontal wall is at `d3`
(plane 4). North has three walls and South has two, so planes 10 and 11 are
filled with `0.3` and `0.2`. The distance values at the pawn locations in
their respective planes (6 and 7) are each `3 / 4`. Planes 2, 3, 5, 8, 9,
12, 13, and 15 are zero, and plane 14 is one throughout.

If North plays `d4`, South moves next. In South's frame the pawns in planes
0 and 1 are at `c2` and `d4`, the horizontal wall in plane 4 is at `a2`, and
the constant wall counts in planes 10 and 11 are `0.2` and `0.3`. The values
at `c2` in plane 6 and at `d4` in plane 7 are again `3 / 4`.

| Mover | Legal action in board notation | Action in canonical frame | Index |
| --- | --- | --- | --- |
| North | `d4` | `b2` | 6 |
| North | `a1h` | `d4h` | 43 |
| North | `d1v` | `a4v` | 65 |
| South | `c3` | `c3` | 12 |
| South | `a1h` | `a1h` | 25 |
| South | `d1v` | `d1v` | 53 |

## Self-play

Use `quoridor._core.SelfPlayConfig(size=9, players=2, walls=None,
max_plies=512, *, full_visits=200, fast_visits=None, full_probability=0.25,
temperature_plies=15, c_puct=1.5, fpu_reduction=0.25)` with
`SelfPlayPool(config, games, seed)`. The default wall inventory is 10 per
seat for two players and 5 per seat for four. The default fast budget is
one quarter of the full budget, rounded down with a minimum of 1.
`max_plies=0` allows games without a ply limit.

Allocate reusable NumPy buffers for the evaluator. Both calls require
C-contiguous arrays. Features, logits, and values require aligned native
`float32`. The mask may use `bool` or `uint8`. Both collect buffers must be
writable and disjoint, with a shared positive capacity `B`. Keep the
buffers available exclusively to the pool for the duration of each call.

```python
config = _core.SelfPlayConfig(size=5, players=2, walls=4)
pool = _core.SelfPlayPool(config, games=256, seed=1)
features = np.empty((1024, 16, 5, 5), dtype=np.float32)
mask = np.empty((1024, 3 * 5 * 5 + 1), dtype=np.bool_)
while not pool.done():
    count = pool.collect(features, mask)
    if count:
        logits, probs = evaluate(features[:count], mask[:count])
        pool.submit(logits, probs)
    for game in pool.take_results():
        log_game(game["game_id"], game["plies"], game["winner"])
        consume(game["samples"])
```

`collect(features_out, mask_out)` fills only the first returned rows with
canonical features and legal masks. A return of zero means all games
finished, and there is no batch to submit. Each nonempty collection requires
one `submit(policy_logits, value_probs)` before the next collection.
Submit arrays of shapes `(count, 3*n*n+1)` and `(count, 5)`. Apply softmax
to the network's value logits before submitting. Each value probability
must be in `[0, 1]` and the sum must be within 0.01 of one. Only legal policy
logits participate in the policy softmax. They can include negative infinity,
and a row with all legal logits at negative infinity uses uniform priors.
A rejected submission leaves the batch available for retry. Tree work in
both calls releases the Python GIL. A pool creates no worker threads.

PUCT backs up zero-sum values in two-player games using the difference
between the two valid win probabilities. For four players it backs up
each seat's win probability plus one quarter of the draw probability,
and selects moves using the value of the seat to move. Terminal nodes use
the actual outcome. At each move the pool draws a full or fast visit
budget, excluding the initial root evaluation from the visit count. A full
search mixes 25% Dirichlet noise into the root prior with per-action
concentration `10 / legal_actions`. Moves are sampled proportionally to
visits for the first `temperature_plies` plies, then selected by highest
visit count. Fast searches use the same move selection without root noise.

`take_results()` drains completed games in completion order. Each result
contains `game_id` (a zero-based ID within the pool), `plies` (the total
moves played), `winner` (the absolute seat index or `None` for a draw), and
`samples` (the game's training examples in ply order). A fast-only game
has an empty `samples` list. `take_samples()` drains the same completed
games and returns their examples as a single flat list. Use one of these
methods to consume each game.

Each full search contributes one example in the original canonical frame.
Apply any left-right symmetry in the trainer. Fast searches contribute no
examples.

| Field | Meaning |
| --- | --- |
| `features` | Owned `float32` array of shape `(16, n, n)`. |
| `legal_mask` | Owned `uint8` array of shape `(3*n*n+1,)` with entries 0 or 1. |
| `policy` | Owned `float32` array of shape `(3*n*n+1,)` containing normalized visits at temperature 1 for PUCT or the completed-Q improved policy for Gumbel. |
| `opponent_policy` | Reply search policy as a `float32` array with the same shape, or `None` if the immediately following ply has no sample. |
| `opponent_legal_mask` | Reply legal mask as a `uint8` array with the same shape, or `None` when the reply policy is absent. |
| `moves_left` | Final game ply minus the sample's ply, divided by the game ply limit. For an unlimited game the divisor is `16 * n`. |
| `value_category` | Integer category for the final result relative to the sample's mover. A ply-limit draw is category 4. |
| `players` | Seat count, either 2 or 4. |
| `full_search` | Boolean, currently always true. |
| `game_id` | Zero-based ID of the game within the pool. |
| `ply` | Zero-based ply of the sampled position before its move. |

Index the reply policy and reply mask in the current mover's frame even
though their actions are legal at the next position. Convert each legal
reply index to an absolute action in the next mover's frame, then encode it
using the current mover's frame. This rotates the next mover's canonical
coordinates by 180 degrees for two players and 90 degrees clockwise for
four players. The quarter turn exchanges horizontal and vertical walls.
Pass keeps its index. The game-ending move has no following sample.

For single-game search, pass any combination of the positive keyword
limits `simulations`, `time_ms`, and `depth`. Omitted limits default to
`None`. The first limit reached ends the search. Depth is the longest
selection path from the root in moves, including paths to terminal
nodes. With depth as the only numeric limit, search visits each terminal
leaf once, stops if the tree is exhausted, and caps the target at the
remaining plies if the game has a ply limit. The root evaluation counts
toward elapsed time and contributes zero visits at depth zero.

```python
stop = _core.SearchStop()
best, visits, value, pv = _core.search(
    state, evaluate, simulations=200, time_ms=500, depth=3, stop=stop,
    on_progress=report, progress_ms=100,
)
```

Pass at least one limit or a stop token. Call `stop.set()` from another
thread to end the search at the next batch boundary, after backing up
the evaluations from the in-flight batch. Use `stop.is_set()` to read
the flag and `stop.clear()` to reset it. The time and depth limits are
checked between selections as well as between batches. A nonterminal
root is evaluated even if the time expires or the token is already set.
With zero completed visits, search returns the highest-prior legal action.

`on_progress` is optional and defaults to `None`. The callback runs with
the Python GIL between batches, at least `progress_ms` apart, plus once
at the end. `progress_ms` defaults to 100 and must be positive. Each
report contains `depth`, `visits` (total completed simulations), `value`
(the root value vector), `pv` (the principal variation), and `time_ms`
(elapsed milliseconds).

The optional keyword arguments `batch_size`, `c_puct`, and `fpu_reduction`
default to 8, 1.5, and 0.25. The evaluator receives a batch of features and
a `uint8` mask and returns a tuple of policy logits and value probabilities
with the shapes and dtypes above. Search uses a snapshot of the input
position and returns
`(best_action, visit_counts, root_value, pv)`. The action and principal
variation use board notation, visit counts use the canonical policy
layout, and `root_value` is a `float32` vector in absolute seat order.
A finished position yields `None` for the action, zero visits and an empty
variation.

In C++, include `<quoridor/mcts/mcts.hpp>` or
`<quoridor/mcts/selfplay.hpp>` and link `quoridor_mcts`.
