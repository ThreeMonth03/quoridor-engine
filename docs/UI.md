# Local web UI

![A 9x9 game against the search engine with shortest paths shown](images/ui.png)

From the repository checkout, start the server and open
[http://127.0.0.1:8000](http://127.0.0.1:8000) in a desktop browser. When
running from WSL2, open the same address in your Windows browser.

```sh
python -m quoridor.ui
```

The server uses `build/release/bin/quoridor_engine` when that binary exists.
Run `make build` to build it. Without that binary, the server starts the
Python reference engine. The UI needs no browser build step or Python
packages beyond the standard library.

Use `--engine` to pass a different QTP command, including any arguments.
Use `--host` or `--port` to change the listening address. Press Ctrl+C in
the terminal to shut down the server and its engine processes.

```sh
python -m quoridor.ui --engine "python -m quoridor.reference.engine" --port 8000
```

## Play

- Select **New game** or press **N** to choose the board size, player
  count, and walls per player. Set each seat to human or engine. Engine
  seats have a player option and a time limit per move in milliseconds.
  Starting a game replaces the server's current game.
- Click a highlighted square to move your pawn toward the edge marked
  in your seat color. Hover over a groove to preview a wall at the nearest
  junction along that groove. Near the junction, aim to the left or right
  for a horizontal wall, or above or below for a vertical wall. A tie
  previews a horizontal wall. Click a green preview to place the wall.
  A red preview is unavailable. With the keyboard, Tab to each legal wall
  to preview it and press Enter or Space to place it.
- A ring marks the square the last pawn move came from. If the most recent
  action was a wall placement, that wall is brighter until the next action.
- Turn on **Shortest paths** to see paths through the board's walls.
  The engine analysis shows depth, evaluation, and principal variation
  when the engine provides them. The evaluation names the seat the engine
  was searching for. A forced win or loss is shown as mate in the reported
  number of plies for or against that seat.
- Select **Undo** or press **U** to rewind to before the most recent
  human action. Any engine actions since that turn are also undone.
- When the game ends, the board overlay and turn panel show the winner or
  draw. Select **New game** on the board to open setup. See
  [Rules and notation](RULES.md) for the details behind the board and
  move list.
