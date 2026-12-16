# AI Chessathon

In September 2026, I won [second place in Final Qualification](assets/leaderboard.png) as a solo entrant for Warwick. My chess engine, **Miskeen**, scored **10/13** with eight wins, four draws and one loss.

I built the engine to run on one AMD EPYC core with 2 GB of RAM, no GPU and no network. The entire submission had to fit in 50 MB. With two minutes per side and half a second added per move, I had to weigh the cost of evaluating a position against the extra moves I could search in that time.

The tournament weights and private training data are unavailable. I’ve included a classical evaluator so you can run the search immediately. The F512 network below came **after qualification**.

## Follow one move

1. [`get_move`](agent.py) takes a FEN position and the remaining time in milliseconds. It uses `python-chess` to validate the position and keeps the legal moves for an independent check before returning.
2. [`GameState.observe_board`](engine/state.py) tries each legal reply to the previous move. If exactly one explains the new position, I can keep the known game history for repetition checks. Otherwise the engine treats the earlier history as unknown.
3. [`Searcher.search`](engine/search.py) searches one level deeper on each pass. Its `_ab` routine tries the most promising move first, then tests whether another move can beat it. At the depth limit, `_qs` follows captures, promotions and replies to check before accepting a static score.
4. [`Deadline.poll`](engine/clock.py) can interrupt a pass. The engine undoes the moves on that branch and returns the best move from the last completed depth. If the first pass never finishes, it still has a legal fallback.

## Run the baseline

From the checkout, use Python 3.12 and uv.

```sh
uv sync --locked --extra dev
uv run python -c 'import chess, agent; print(agent.get_move(chess.STARTING_FEN, 1000))'
make benchmark
```

The one-line example prints a move in UCI notation, such as `b1c3`. The [benchmark](tests/benchmark.py) repeats each depth-three search three times with a fresh 8 MiB transposition table. I got the same node counts on every run.

| Position | Total nodes | Quiescence nodes |
| --- | ---: | ---: |
| Opening | 145 | 81 |
| Kiwipete | 2,281 | 2,156 |
| Endgame | 294 | 186 |

Kiwipete took almost 16 times as many nodes as the opening at the same depth. Quiescence accounted for 2,075 of the 2,136 extra nodes. That’s why I compare timings for each position separately.

## The later F512 experiment

I used [`Stack.push` and `Stack.materialize`](engine/evaluate.py) to update the features affected by a move. Each side has 512 running totals for piece placement, threats and pawn pairs. The largest possible magnitude is `2,040 + 32×255 + 256×63 + 120×31 = 30,048`. I store each total in 16 bits and update it in 32 bits to catch overflow before narrowing. [Packing the weights](engine/model_io.py) reduces the numeric payload from 41.0 MB to 32.9 MB.

The [trainer](training/train.py) predicts `P(win) + ½P(draw)` for the player to move. A lower bound of 0.7 for one player becomes an upper bound of 0.3 for the other. [`assign_splits`](training/splits.py) keeps related positions together, even when different games reach the same board.

Training version 3 corrects how mirrored pawn threats share weights. Start a new training run if you have an older checkpoint. Existing RXF1 exports still use the same feature layout.

To load a trained export, call [`engine.agent_rx.init("pilot.rxf1")`](engine/agent_rx.py) before starting the clock. That adapter uses Python search. [`CompiledSearcher`](engine/kernels/driver.py) runs the recursive search in Numba. Run `make test` for the default checks. `make test-deep` runs the longer board, move generation, evaluator and search interruption checks.

## Licence and credits

[GPL-3.0-or-later](LICENSE). Copyright © 2026 AI Chessathon team for the Python and Numba implementation. Stockfish components © 2004–2026 [the Stockfish developers](assets/Stockfish-AUTHORS.txt), GPL-3.0-or-later.

The encoders adapt [Stockfish FullThreats](https://github.com/official-stockfish/Stockfish/tree/59aae690f91d6f69aac194f447d84b4a2c3be778/src/nnue/features) and the PlentyChess (`04e07a98ee6ac104c30e7374450c94b96d94ef4d`) king-bucket layout. Search and exchange evaluation draw on Stockfish (`edb0d9db6731067ec50ce619ff372b463bc4dd5d`), Ethereal, Terje Kirstihagen's Weiss (`c735b8f3d2ddb0cdf42b135a5fb42e21c01f7a3d`) and Jay Honnold's Berserk (`32628515050b83805bab4afa1026dd2bcaa93f55`).
