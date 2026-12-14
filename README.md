# AI Chessathon

**Miskeen · University of Warwick · [2nd in Final Qualification](assets/leaderboard.png)**

We scored 10/13 with eight wins, four draws and one loss. Each side had two minutes plus half a second per move. The engine ran on one AMD EPYC core with 2 GB of RAM, no GPU or network, and a 50 MB limit for the entire submission.

This repository contains the search engine, a classical evaluator and a later neural network experiment. The tournament weights and private training data are unavailable.

## Search

[Principal variation search](engine/search.py) tests the most promising move first. For most other moves it only needs to answer one question. Can this move beat the current best score? The engine searches one level deeper on each pass and keeps the last completed decision if time runs out.

The expensive part often comes after the nominal depth limit. Quiescence search follows captures, promotions and replies to check until the position settles. At depth three, it accounted for **2,075 of the 2,136 extra nodes** needed to search Kiwipete compared with the opening position.

| Position | Nodes | Of which quiescence |
| --- | ---: | ---: |
| Opening | 145 | 81 |
| Kiwipete | 2,281 | 2,156 |
| Endgame | 294 | 186 |

The [benchmark](tests/benchmark.py) reproduced these counts in three runs per position with the classical Python evaluator and a fresh 8 MiB cache. It reports time per position and excludes initialisation. The [Numba backend](engine/kernels/driver.py) uses the same board representation with preallocated search buffers.

## Neural evaluation

The [F512 evaluator](engine/evaluate.py) keeps a running sum of piece-square, threat and pawn-pair features for each player. A move usually changes only a few rows. If a king moves into a different coordinate frame, the evaluator rebuilds that side's sum.

The largest possible channel magnitude is `2,040 + 32×255 + 256×63 + 120×31 = 30,048`. The result fits in 16 bits. Updates use 32 bits so the range check sees any overflow before narrowing. [Packing the weights](engine/model_io.py) reduces the numeric payload from 41.0 MB to 32.9 MB.

The [trainer](training/train.py) predicts `P(win) + ½P(draw)` for the player to move. Switching sides turns a lower bound of 0.7 into an upper bound of 0.3. [Related positions](training/splits.py) stay together across train and validation splits, including transpositions between games.

## Run locally

Use Python 3.12 and uv. The default [agent](agent.py) needs no weights.

```sh
uv sync --locked --extra dev
make benchmark
make test
```

Run `make test-deep` for extended move counts and search interruption checks. To use a trained model, initialise [the neural adapter](engine/agent_rx.py) with `init("pilot.rxf1")` before the first move.

## Licence and credits

[GPL-3.0-or-later](LICENSE). Copyright © 2026 AI Chessathon team for the Python and Numba implementation. Stockfish components © 2004–2026 [the Stockfish developers](assets/Stockfish-AUTHORS.txt), GPL-3.0-or-later.

The encoders adapt [Stockfish FullThreats](https://github.com/official-stockfish/Stockfish/tree/59aae690f91d6f69aac194f447d84b4a2c3be778/src/nnue/features) and the PlentyChess (`04e07a98ee6ac104c30e7374450c94b96d94ef4d`) king-bucket layout. Search and exchange evaluation draw on Stockfish (`edb0d9db6731067ec50ce619ff372b463bc4dd5d`), Ethereal, Terje Kirstihagen's Weiss (`c735b8f3d2ddb0cdf42b135a5fb42e21c01f7a3d`) and Jay Honnold's Berserk (`32628515050b83805bab4afa1026dd2bcaa93f55`).
