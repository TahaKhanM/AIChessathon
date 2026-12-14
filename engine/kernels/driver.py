"""Run iterative deepening in Python and recurse in Numba.

The compiled search shares the transposition table's underlying array,
so Python can inspect entries after a search.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from engine.board import Board
from engine.clock import IterationScaler
from engine.movegen import generate_legal, in_check
from engine.search import (
    DRAW,
    INF,
    MAX_DEPTH,
    MATE,
    MATE_IN_MAX,
    SEARCH_PATH,
    SearchDriver,
    SearchResult,
)
from engine.state import GameState, referee_terminal
from engine.tt import TranspositionTable

from engine.kernels import layout as L
from engine.kernels import search_nb as SN


class CompiledSearcher(SearchDriver):
    """Drop-in compiled counterpart of ``engine.search.Searcher``.

    Set eval_kind=0 for the classical evaluator or 1 for an F512 model.
    The transposition table shares storage with the Python implementation.
    """

    def __init__(
        self,
        tt: TranspositionTable | None = None,
        history=None,
        eval_fn=None,  # kept for signature parity; unused
        params: dict[str, int] | None = None,
        trace: bool = False,
        now: Callable[[], int] | None = None,
        check_mask: int = 2047,
        weights=None,
        eval_kind: int = 0,
    ) -> None:
        self.tt = tt if tt is not None else TranspositionTable()
        self.now = now or time.monotonic_ns
        self._check_mask = check_mask
        hist_arrays = None
        if history is not None:
            hist_arrays = (
                history.quiet,
                history.capture,
                history.cont,
                history.counter,
                history.pawn,
                history.threat,
                history.corr,
            )
        self.ctx = L.build_ctx(
            tt_clusters=self.tt.clusters,
            hist_arrays=hist_arrays,
            params=params,
            weights=weights,
            eval_kind=eval_kind,
            log_rows=0,
        )
        self._v = L.views(self.ctx)
        self.st = self._v["st"]
        # The kernel owns the history regions — expose shaped views so tests
        # and the abort gate can inspect/mirror the oracle's HistoryTables.
        self.hist = None
        self.state: GameState | None = None
        self.board: Board = Board()

    def _sync_state(self, state: GameState) -> None:
        """Copy game position + known history into the arenas."""
        self.state = state
        self.board = state.board
        L.load_board(self.ctx, state.board)
        st = self.st
        n = state._game_n
        au = self.ctx[L.AU]
        a8 = self.ctx[L.A8]
        au[L.X_HISTKEY : L.X_HISTKEY + n] = np.asarray(state._game_keys[:n], np.uint64)
        a8[L.X_HISTIRR : L.X_HISTIRR + max(0, n - 1)] = np.asarray(
            state._game_irr[: max(0, n - 1)], np.int8
        )
        st[L.I_HISTN] = n
        st[L.I_UNKNOWN] = 1 if state.unknown_prefix else 0
        st[L.I_MODELVER] = state.model_version
        st[L.I_UTILVER] = state.utility_version

    @property
    def nodes(self) -> int:
        return int(self.st[L.I_NODES])

    @property
    def qnodes(self) -> int:
        return int(self.st[L.I_QNODES])

    @property
    def seldepth(self) -> int:
        return int(self.st[L.I_SELDEPTH])

    @property
    def root_best(self) -> int:
        return int(self.st[L.I_ROOTBEST])

    @property
    def root_score(self) -> int:
        return int(self.st[L.I_ROOTSCORE])

    def search(
        self,
        state: GameState,
        soft_ns: int = 0,
        hard_ns: int = 0,
        max_depth: int = MAX_DEPTH,
        node_limit: int = 0,
        root_hint: int = 0,
        scaler: IterationScaler | None = None,
    ) -> SearchResult:
        started = self.now()
        result = SearchResult()
        board = state.board
        buf = [0] * 256
        n_root = generate_legal(board, buf)
        self._sync_state(state)
        # Early exits must not report counters or moves from the last call.
        self.st[L.I_NODES] = self.st[L.I_QNODES] = self.st[L.I_SELDEPTH] = 0
        self.st[L.I_ROOTBEST] = 0
        self.st[L.I_ROOTSCORE] = -INF
        if n_root == 0:
            result.score = -MATE if in_check(board) else DRAW
            result.elapsed_ms = (self.now() - started) / 1e6
            return result
        fallback = buf[0]
        if root_hint:
            for i in range(n_root):
                if (buf[i] & 0x7FFF) == (root_hint & 0x7FFF):
                    fallback = buf[i]
                    break
        result.move = fallback

        # The recursive kernel handles draws only below the root.
        term = referee_terminal(state)
        if term is not None:
            result.score = DRAW if term[0] == "draw" else -MATE
            result.elapsed_ms = (self.now() - started) / 1e6
            return result
        # The kernel clock's epoch differs from time.monotonic_ns on some
        # platforms, so pass the remaining *budget* (ns) — k_begin anchors
        # it against its own clock_ns() stamp.
        now = self.now()
        if hard_ns and hard_ns <= now:
            # The kernel reserves a zero duration for unlimited searches.
            result.aborted = result.fallback_used = True
            result.elapsed_ms = (now - started) / 1e6
            return result
        hard_budget = int(hard_ns) - now if hard_ns else 0
        SN.k_begin(self.ctx, hard_budget, int(node_limit), self._check_mask)
        st = self.st
        st[L.I_ROOTHINT] = int(root_hint)
        a32 = self.ctx[L.A32]
        v = self._v
        scaler = scaler or IterationScaler()

        p_asp_delta = int(v["params"][L.P_asp_delta])
        p_asp_min = int(v["params"][L.P_asp_min_depth])
        p_asp_wpct = int(v["params"][L.P_asp_widen_pct])
        p_asp_wadd = int(v["params"][L.P_asp_widen_add])
        p_asp_blend = int(v["params"][L.P_asp_fail_low_blend])
        p_mate_break = int(v["params"][L.P_mate_break_depth])
        stable = 0
        last_best = 0
        prev_score = 0
        iter_started = started
        ss_eval = v["ss_eval"]
        ss_null = v["ss_null"]
        ss_excl = v["ss_excl"]
        rootsc = v["rootsc"]

        for depth in range(1, max_depth + 1):
            st[L.I_ROOTSCORE] = -INF
            st[L.I_ROOTBEST] = 0  # torn candidates may never leak out
            st[L.I_BESTNODES] = 0
            st[L.I_ROOTDEPTH] = depth
            rootsc[:n_root] = L.ROOT_SCORE_SENT
            nodes_at_iter_start = st[L.I_NODES]
            ss_eval[: SEARCH_PATH + 4] = -INF
            ss_null[: SEARCH_PATH + 4] = 0
            ss_excl[: SEARCH_PATH + 4] = 0
            delta = p_asp_delta
            if depth >= p_asp_min:
                alpha = max(prev_score - delta, -INF)
                beta = min(prev_score + delta, INF)
            else:
                alpha, beta = -INF, INF
            score = 0
            while True:
                score = SN.n_search(self.ctx, depth, alpha, beta, 0, 1, 0)
                if st[L.I_DL_STOP]:
                    break
                if score <= alpha:
                    if p_asp_blend:
                        beta = (alpha + beta) // 2
                    alpha = max(score - delta, -INF)
                elif score >= beta:
                    beta = min(score + delta, INF)
                else:
                    break
                delta += delta * p_asp_wpct // 100 + p_asp_wadd
            now = self.now()
            if st[L.I_DL_STOP]:
                # Preserve the last complete line or the initial fallback.
                result.aborted = True
                result.fallback_used = result.depth == 0
                result.partial = True
                break
            result.move = int(st[L.I_ROOTBEST])
            result.score = int(score)
            result.depth = depth
            result.seldepth = int(st[L.I_SELDEPTH])
            n_pv = SN.n_extract_pv(self.ctx, depth)
            result.pv = [int(a32[L.X_PVBUF + i]) for i in range(n_pv)]
            iter_nodes = st[L.I_NODES] - nodes_at_iter_start
            result.iterations.append(
                (depth, int(score), int(st[L.I_NODES]), (now - started) // 1_000_000)
            )
            drop = prev_score - score if depth > 1 else 0
            prev_score = score
            if abs(score) >= MATE_IN_MAX and depth >= p_mate_break:
                break
            if result.move == last_best:
                stable += 1
            else:
                stable = 0
                last_best = result.move
            iter_ns = now - iter_started
            iter_started = now
            elapsed = now - started
            if soft_ns:
                frac = (
                    st[L.I_BESTNODES] / iter_nodes
                    if depth >= int(v["params"][L.P_effort_min_depth]) and iter_nodes > 0
                    else None
                )
                if frac is not None:
                    result.best_effort = float(frac)
                gap = self._contender_gap(n_root)
                result.contender_gap = gap
                scale = scaler.scale(
                    depth=depth,
                    stable_iters=stable,
                    score_drop_cp=drop,
                    best_move_node_fraction=frac,
                    contender_gap_cp=gap if gap >= 0 else None,
                )
                if elapsed >= soft_ns * scale:
                    break
                if (
                    hard_ns
                    and depth >= int(v["params"][L.P_next_iter_min_depth])
                    and now + iter_ns * int(v["params"][L.P_next_iter_cost_pct]) // 100 >= hard_ns
                ):
                    break
        result.nodes = int(st[L.I_NODES])
        result.qnodes = int(st[L.I_QNODES])
        result.elapsed_ms = (self.now() - started) / 1e6
        if not result.move:
            result.move = fallback
            result.fallback_used = True
        return result

    def _contender_gap(self, n_root: int) -> int:
        """Score separation between the two best root moves (mirror)."""
        rootsc = self._v["rootsc"][:n_root]
        vals = sorted((int(x) for x in rootsc if x != L.ROOT_SCORE_SENT), reverse=True)
        if len(vals) < 2:
            return -1
        return vals[0] - vals[1]
