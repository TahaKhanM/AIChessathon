"""A fresh Python process must be able to load and run the cached Numba search."""

import json
import os
import subprocess
import sys
from pathlib import Path

from engine.evaluate import EvalWeights
from engine.kernels.driver import CompiledSearcher
from engine.kernels.search_nb import n_search
from engine.search import MATE
from engine.state import GameState, _match_uci
from engine.tt import BOUND_EXACT, TranspositionTable, ValueContext
from tests.benchmark import POSITIONS


def run_searches():
    results = []
    opening = GameState.from_fen(POSITIONS["opening"])
    for kind in (0, 1):
        weights = EvalWeights.random(1234) if kind else None
        searcher = CompiledSearcher(
            tt=TranspositionTable(mib=4), check_mask=15, weights=weights, eval_kind=kind
        )
        assert searcher.choose_move(opening, 0, root_answer=lambda _: "e2e4") == "e2e4"

        # A deeper entry can retain an old hint even after a new root search.
        hint = _match_uci(opening.board, "a2a3")
        ctx = ValueContext(0, 600, 0, 0, 1, True)
        searcher.tt.store(opening.board.key, hint, 0, 0, 32, BOUND_EXACT, ctx, 0)
        for age, (name, depth) in enumerate((("opening", 1), ("opening", 3), ("middlegame", 3)), 1):
            result = searcher.search(GameState.from_fen(POSITIONS[name]), max_depth=depth)
            assert result.depth == depth and not result.aborted
            assert result.pv[0] == result.move and result.nodes > 0
            assert searcher.tt.age == age and searcher.tt.writes > 1
            results.append((result.uci, result.score, result.nodes))

        endgame = GameState.from_fen(POSITIONS["endgame"])
        result = searcher.search(endgame, max_depth=12, node_limit=251)
        assert result.aborted and result.move and result.nodes > 0
        results.append((result.uci, result.score, result.nodes))

        # An expired deadline is different from the kernel's unlimited sentinel.
        result = searcher.search(opening, hard_ns=1, max_depth=2)
        assert result.aborted and result.fallback_used and result.move
        assert result.depth == result.nodes == searcher.nodes == 0
        mated = GameState.from_fen("K7/1q6/2k5/8/8/8/8/8 w - - 1 301")
        result = searcher.search(mated, max_depth=1)
        assert not result.aborted and not result.move and result.score == -MATE and not result.nodes

    # Recursive calls across specializations can fail to resolve on cache reload.
    assert len(n_search.signatures) == 1
    return results


def test_cached_search_matches_fresh_process(tmp_path):
    def run():
        output = subprocess.check_output(
            [sys.executable, "-X", "faulthandler", "-m", "tests.test_compiled_search"],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "NUMBA_CACHE_DIR": str(tmp_path)},
            text=True,
            timeout=1800,
        )
        return json.loads(output)

    fresh = run()
    assert run() == fresh


if __name__ == "__main__":
    print(json.dumps(run_searches()))
