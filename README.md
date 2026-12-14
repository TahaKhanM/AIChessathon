# AIChessathon

**Miskeen, Warwick · 2nd in Final Qualification · 10/13 points**

Eight wins, four draws and one loss in a competition that drew roughly 500 teams.

![Final Qualification leaderboard showing Miskeen in second place](docs/assets/aichessathon-leaderboard.png)

I built Miskeen for a single AMD EPYC core with 2 GB of RAM, a 50 MB submission limit and no GPU or network. Each side had 120 seconds plus 0.5 seconds per move. Every extra microsecond spent evaluating a position reduced the number of branches I could search.

For the tournament build, I trained a network on teacher-labelled positions and public Lichess evaluations. It used 16 king buckets × 768 piece-square features, 1,024 incremental channels and eight material outputs. Profiling the Numba search on EPYC showed that multidimensional indexing stopped LLVM vectorising a critical dot product. Contiguous row views fixed it without changing the arithmetic. I tested candidates at the competition clock, playing both colours from the same openings.

This checkout includes the search, a classical baseline and a later F512 neural experiment. The tournament weights, private data and match logs are unavailable, so the qualification score cannot be reproduced from this checkout.

## Where the search spends its time

[Principal variation search](engine/search.py) searches the first move with a full window. A later move gets a narrow test against the current best score. If it looks competitive, the search can revisit it at full depth and width. At the nominal depth limit, quiescence search follows captures and promotions, or all legal evasions when in check.

The [Python baseline](bench/run.py) produced identical node counts in three depth-three runs per position, each with a fresh 8 MiB transposition table.

| Position | Total nodes | Quiescence nodes | Share |
| --- | ---: | ---: | ---: |
| Opening | 145 | 81 | 56% |
| Middlegame (Kiwipete) | 2,281 | 2,156 | 95% |
| Endgame | 294 | 186 | 63% |

At the same depth, Kiwipete takes nearly 16 times as many nodes as the opening. Quiescence accounts for 2,075 of the 2,136 extra nodes. I compare timings within each position because pooling them hides that difference. These three cases provide a regression check only.

- **History changes the value of a position.** The [transposition table](engine/tt.py) can use a cached move for ordering while rejecting its score. It checks model identity, repetition history, the fifty-move clock and distance to the 600-ply cap. Tests compare this compact heuristic with a full-history table.
- **The clock can interrupt any branch.** The [driver](engine/kernels/driver.py) saves a legal move first and commits only completed iterations. An expired budget returns that fallback before entering the compiled kernel, where zero means unlimited time. Polling leaves some risk of overrun between checks.

## Integer evaluation and training

The later [F512 model](spec/RX_FINAL_PLAN/architecture.json) accumulates piece-square, threat and pawn-pair features into 512 channels per perspective. It updates changed rows on each move and refreshes a perspective when the king's coordinate frame changes. The [scalar output](engine/evaluate.py) uses 9,312 dense multiply-accumulates.

The absolute bound per channel is `2,040 + 32×255 + 256×63 + 120×31 = 30,048`. That fits in signed 16-bit storage. Updates use 32-bit scratch space so a temporary overflow cannot wrap into a plausible value before the range check. [Packing](engine/model_io.py) the three tables at 9, 7 and 6 bits reduces the numeric payload from 41,047,712 to 32,900,768 bytes. The decoder expands it in chunks. Those figures exclude headers and runtime memory.

The [trainer](training/train.py) uses the side-to-move expected score `u = P(win) + ½P(draw)`. Changing perspective maps `u` to `1 − u`, so a lower bound of 0.7 becomes an upper bound of 0.3. Censored observations contribute no target. Each loss term is averaged over its observed labels, and [finite differences](tests/test_training.py) check the combined gradient.

[Split assignment](training/splits.py) groups games, parent records and duplicate positions before assigning held-out data. A shared opening can join many games into one cluster. Inspect the realised split sizes before interpreting validation error. The bundled PGNs exercise parsing, training and export only.

## Run locally

Use CPython 3.12 and [uv](https://docs.astral.sh/uv/). Run from the checkout for training and benchmarks.

```sh
uv sync --locked --extra dev
make benchmark
make lint
make test
```

The benchmark reports median and range per position alongside raw samples, code hash, revision, platform and dependency versions. It excludes initialization. Use `make test-deep` for the extended move counts and randomized search checks.

[agent.py](agent.py) uses a classical evaluator with no model download. One process owns one game's history.

```python
import chess
from agent import get_move

board = chess.Board()
move = chess.Move.from_uci(get_move(board.fen(), time_left_ms=1_000))
assert move in board.legal_moves
```

For an F512 export, call `engine.agent_rx.init("path/to/pilot.rxf1")` before the clock starts. This adapter runs the Python search with incremental neural evaluation. [CompiledSearcher](engine/kernels/driver.py) is a separate Numba backend. The [cache test](tests/test_kernels_segload.py) compiles in one process and reloads in another.

## Licence and credits

[GPL-3.0-or-later](LICENSE). Copyright © 2026 AI Chessathon team for the Python and Numba implementation. Stockfish components © 2004–2026 [the Stockfish developers](LICENSES/Stockfish-AUTHORS.txt), GPL-3.0-or-later.

The encoders adapt [Stockfish FullThreats](https://github.com/official-stockfish/Stockfish/tree/59aae690f91d6f69aac194f447d84b4a2c3be778/src/nnue/features) and the PlentyChess (`04e07a98ee6ac104c30e7374450c94b96d94ef4d`) king-bucket layout. Search and exchange evaluation draw on Stockfish (`edb0d9db6731067ec50ce619ff372b463bc4dd5d`), Ethereal, Terje Kirstihagen's Weiss (`c735b8f3d2ddb0cdf42b135a5fb42e21c01f7a3d`) and Jay Honnold's Berserk (`32628515050b83805bab4afa1026dd2bcaa93f55`).
