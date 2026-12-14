"""F512 adapter for one game. Keep history between calls and emit JSON on stderr."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import chess
import numpy as np

from engine.board import MAX_MOVES, Board, move_to_uci, snapshot
from engine.clock import Allocation, SoftAllocator, SoftScaler, now_ns
from engine.evaluate import Evaluator, EvalWeights
from engine import model_io
from engine.movegen import generate_legal
from engine.search import Searcher, SearchResult, resolve_root_answer, simple_eval
from engine.state import GameState, referee_terminal
from engine.tt import TranspositionTable
from engine.history import HistoryTables

INCREMENT_MS = 500
OPENING_BOOK_MAX_FULLMOVE = 20
TB_MAX_PIECES = 7
DEFAULT_TT_MIB = 128
# The slow reference search reads the clock once every eight nodes.
CHECK_MASK = 7
DEFAULT_SEED = 0x8F512E
MODEL_VERSION = 1
UTILITY_VERSION = 0

_MOVES = [0] * MAX_MOVES


def weights_from_model_dict(model: dict) -> EvalWeights:
    """Transpose the model's dense weights for evaluation."""
    return EvalWeights.from_model(model)


def model_dict_from_weights(w: EvalWeights, meta: dict | None = None) -> dict:
    """EvalWeights ([out][in] heads) -> RXF1 section dict ([in][out] heads)."""
    merged = {
        "scale_num": int(w.scale_num),
        "scale_shift": int(w.scale_shift),
        "neural_bound": int(w.neural_bound),
    }
    if meta:
        merged.update(meta)
    return {
        "bias": np.asarray(w.bias, dtype=np.int16),
        "psq": np.asarray(w.psq_w, dtype=np.int16),
        "thr": np.asarray(w.thr_w, dtype=np.int8),
        "pp": np.asarray(w.pp_w, dtype=np.int8),
        "head_w1": np.ascontiguousarray(w.w1.transpose(0, 2, 1)),
        "head_b1": np.asarray(w.b1, dtype=np.int32),
        "head_w2": np.ascontiguousarray(w.w2.transpose(0, 2, 1)),
        "head_b2": np.asarray(w.b2, dtype=np.int32),
        "head_w3": np.ascontiguousarray(w.w3.transpose(0, 2, 1)),
        "head_b3": np.asarray(w.b3, dtype=np.int32),
        "psqt_w": np.asarray(w.psqt_w, dtype=np.int16),
        "psqt_b": np.asarray(w.psqt_b, dtype=np.int32),
        "_meta": merged,
    }


def load_weights(path: str | Path) -> tuple[EvalWeights, dict]:
    """Read a trainer export or the uint8 NumPy wrapper used in submissions."""
    with Path(path).open("rb") as fh:
        wrapped = fh.read(6) == b"\x93NUMPY"
        fh.seek(0)
        if wrapped:
            data = np.load(fh, allow_pickle=False)
            if data.dtype != np.uint8 or data.ndim != 1:
                raise model_io.ModelFormatError("expected a one-dimensional uint8 container")
            blob = data.tobytes()
        else:
            blob = fh.read()
    return _weights_from_blob(blob)


def _emit(payload: dict) -> None:
    try:
        line = json.dumps(payload, separators=(",", ":"), default=str)
        if len(line) > 1900:
            # Truncating the encoded line would leave invalid JSON.
            line = json.dumps({"event": payload.get("event"), "truncated": True})
        print(line, file=sys.stderr, flush=True)
    except Exception:
        pass


def committed_move(result, fallback: int) -> int:
    """Prefer the last completed line over any in-progress candidate."""
    if result is None:
        return int(fallback)
    pv = getattr(result, "pv", None)
    return int(pv[0] if pv else getattr(result, "move", 0) or fallback)


class Agent:
    """Keep the evaluator, search tables and history for one game."""

    def __init__(
        self,
        weights: EvalWeights,
        meta: dict | None = None,
        *,
        tt_mib: int = DEFAULT_TT_MIB,
        model_version: int = MODEL_VERSION,
        utility_version: int = UTILITY_VERSION,
        increment_ms: int = INCREMENT_MS,
        reserve_ms: float = 80.0,
    ) -> None:
        self.weights = weights
        self.meta = meta or {}
        self.model_version = model_version
        self.utility_version = utility_version
        self.increment_ms = increment_ms

        self.evaluator = Evaluator(weights)
        self.history = HistoryTables()
        self.tt = TranspositionTable(tt_mib)
        self.allocator = SoftAllocator(reserve_ms=reserve_ms)
        self.scaler = SoftScaler()
        self.searcher = Searcher(
            tt=self.tt,
            history=self.history,
            eval_fn=self._eval,
            check_mask=CHECK_MASK,
        )
        # Update the accumulator before each move and pop it after undo.
        self.searcher.on_make.append(self._on_make)
        self.searcher.on_unmake.append(self._on_unmake)

        self.state: GameState | None = None
        self._stack_ok = True
        # Reserve time for FEN parsing, history and the final legality check.
        self.overhead_ms = 25.0
        self.eval_faults = 0
        self.history_resets = 0
        self.fallback_events = 0
        self.moves_played = 0
        self.last_result: SearchResult | None = None
        # Optional opening book or tablebase lookup.
        self.root_table: Callable[[GameState], int | str | None] | None = None

    def _evaluator_fault(self, where: str, exc: Exception) -> None:
        self._stack_ok = False
        self.eval_faults += 1
        _emit(
            {
                "event": "fallback",
                "reason": "fallback:evaluator_fault",
                "where": where,
                "error": repr(exc)[:300],
            }
        )

    def _on_make(self, ply: int, m: int) -> None:
        if self._stack_ok:
            try:
                self.evaluator.push(self.searcher.board, m)
            except Exception as exc:
                self._evaluator_fault("push", exc)

    def _on_unmake(self, ply: int, m: int) -> None:
        if self._stack_ok:
            try:
                self.evaluator.pop()
            except Exception as exc:
                self._evaluator_fault("pop", exc)

    def _eval(self, board: Board) -> int:
        if self._stack_ok:
            try:
                return self.evaluator.evaluate(board)
            except Exception as exc:
                self._evaluator_fault("evaluate", exc)
        return simple_eval(board)

    def _reconcile(self, incoming: Board) -> GameState:
        if self.state is None:
            self.state = GameState(
                incoming, model_version=self.model_version, utility_version=self.utility_version
            )
            return self.state

        previous = self.state.board
        self.state.observe_board(incoming)
        if self.state.board is not previous:
            self.history_resets += 1
            _emit(
                {
                    "event": "history_discontinuity",
                    "reason": "unmatched_observation",
                    "history_resets": self.history_resets,
                }
            )
        return self.state

    def _root_answer(self, state: GameState, legal: list[int]) -> tuple[str | None, str]:
        """Check an opening book or tablebase answer against the original position."""
        b = state.board
        eligible = b.fullmove <= OPENING_BOOK_MAX_FULLMOVE or (
            b._occ_all.bit_count() <= TB_MAX_PIECES
        )
        if not eligible or self.root_table is None:
            return None, "ineligible" if not eligible else "miss"
        try:
            move = resolve_root_answer(self.root_table(state), legal)
        except Exception as exc:
            _emit({"event": "root_gate", "result": "error", "error": repr(exc)[:300]})
            return None, "miss"
        return (move_to_uci(move), "hit") if move else (None, "miss")

    def _search(
        self, state: GameState, time_left_ms: int, started: int
    ) -> tuple[SearchResult | None, Allocation]:
        try:
            self.evaluator.set_root(state.board)
            self._stack_ok = True
        except Exception as exc:
            self._evaluator_fault("set_root", exc)

        now = now_ns()
        alloc = self.allocator.allocate(
            max(0, int(time_left_ms)),
            self.increment_ms,
            state.board.absolute_ply(),
            overhead_ms=max(self.overhead_ms, (now - started) / 1e6),
        )
        try:
            # SoftAllocator has already reserved time to unwind the search.
            result = self.searcher.search(
                state, soft_ns=alloc.soft_ns, hard_ns=now + alloc.hard_ns, scaler=self.scaler
            )
        except Exception as exc:
            self.fallback_events += 1
            _emit(
                {
                    "event": "fallback",
                    "reason": "fallback:search_exception",
                    "error": repr(exc)[:300],
                }
            )
            result = None
        finally:
            if not self._stack_ok:
                # Never reuse classical scores cached under the neural model's key.
                self.searcher.new_game()
        return result, alloc

    def _checked_move(self, result: SearchResult | None, legal: list[int]) -> str:
        move = committed_move(result, legal[0])
        if result and result.fallback_used:
            self.fallback_events += 1
            _emit({"event": "fallback", "reason": "fallback:search_no_result"})
        if result and result.partial and result.pv and result.move != result.pv[0]:
            _emit(
                {
                    "event": "pv_guard",
                    "discarded": move_to_uci(result.move),
                    "played": move_to_uci(result.pv[0]),
                    "depth": result.depth,
                }
            )
        if move not in legal:
            self.fallback_events += 1
            _emit({"event": "fallback", "reason": "fallback:illegal_result"})
            move = legal[0]
        return move_to_uci(move)

    def get_move(self, fen: str, time_left_ms: int) -> str:
        t0 = now_ns()
        self.last_result = None
        try:
            position = chess.Board(fen)
            if not position.is_valid():
                raise ValueError("FEN does not describe a valid chess position")
            incoming = Board.from_chess(position)
            n = generate_legal(incoming, _MOVES)
        except Exception as exc:
            _emit(
                {
                    "event": "fallback",
                    "reason": "fallback:fen_parse",
                    "fen": str(fen)[:160],
                    "error": repr(exc)[:300],
                }
            )
            return "0000"
        if n == 0:
            _emit({"event": "fallback", "reason": "fallback:no_legal_move", "fen": str(fen)[:160]})
            return "0000"

        # Keep a private copy. The book, evaluator and search all reuse move buffers.
        legal = _MOVES[:n]
        fallback = move_to_uci(legal[0])
        root_ply = incoming.absolute_ply()
        result = alloc = None
        try:
            state = self._reconcile(incoming)
            term = referee_terminal(state)
            if term is not None:
                gate = f"terminal:{term[1]}"
                _emit({"event": "root_terminal", "result": term[0], "termination": term[1]})
                uci = fallback
            else:
                before = snapshot(state.board)
                uci, gate = self._root_answer(state, legal)
                if uci is None:
                    result, alloc = self._search(state, time_left_ms, t0)
                if snapshot(state.board) != before:
                    # The incoming board can alias the search board on the first turn.
                    self.fallback_events += 1
                    _emit({"event": "fallback", "reason": "fallback:board_desync"})
                    state = self.state = GameState(
                        Board.from_chess(position),
                        model_version=self.model_version,
                        utility_version=self.utility_version,
                    )
                    uci, result = fallback, None
                elif uci is None:
                    uci = self._checked_move(result, legal)
                self.last_result = result
        except Exception as exc:
            self.fallback_events += 1
            _emit(
                {
                    "event": "fallback",
                    "reason": "fallback:agent_exception",
                    "error": repr(exc)[:300],
                }
            )
            self.state = None
            return fallback

        # Record our own move so the next call can infer the opponent reply.
        try:
            state.apply_own_uci(uci)
        except Exception as exc:
            self.state = None
            self.history_resets += 1
            _emit(
                {
                    "event": "history_discontinuity",
                    "reason": "own_move_apply_failed",
                    "uci": uci,
                    "error": repr(exc)[:300],
                    "history_resets": self.history_resets,
                }
            )
        self.moves_played += 1

        elapsed_ms = (now_ns() - t0) / 1e6
        diag: dict[str, Any] = {
            "event": "move",
            "ply": root_ply,
            "fen": str(fen)[:120],
            "time_left_ms": int(time_left_ms),
            "uci": uci,
            "book": gate,
            "history_known": not state.unknown_prefix,
            "history_resets": self.history_resets,
            "eval_faults": self.eval_faults,
            "fallback_events": self.fallback_events,
            "elapsed_ms": round(elapsed_ms, 2),
        }
        if alloc is not None:
            diag["alloc"] = {
                "soft_ms": round(alloc.soft_ns / 1e6, 1),
                "hard_ms": round(alloc.hard_ns / 1e6, 1),
                "est_moves": alloc.estimated_moves,
            }
        if result is not None:
            diag.update(
                {
                    "depth": result.depth,
                    "seldepth": result.seldepth,
                    "score": result.score,
                    "nodes": result.nodes,
                    "qnodes": result.qnodes,
                    "search_ms": round(result.elapsed_ms, 1),
                    "partial": result.partial,
                    "aborted": result.aborted,
                    "fallback_used": result.fallback_used,
                    "pv": [move_to_uci(m) for m in result.pv[:12]],
                }
            )
        _emit(diag)
        return uci


# Process-level singleton + init/warm (the platform's 90 s import budget)

_AGENT: Agent | None = None


def init(
    model: str | Path | bytes | None = None,
    *,
    tt_mib: int = DEFAULT_TT_MIB,
    weights_seed: int = DEFAULT_SEED,
    warm: bool = True,
    emit: bool = True,
) -> Agent:
    """Initialize the process agent from RXF1 bytes or a model path.

    The default uses seeded random parameters for tests.
    """
    global _AGENT
    t0 = time.monotonic()
    if model is None:
        weights = EvalWeights.random(weights_seed)
        meta: dict = {
            "weights": "random",
            "seed": weights_seed,
            "scale_num": int(weights.scale_num),
            "scale_shift": int(weights.scale_shift),
        }
    elif isinstance(model, (bytes, bytearray)):
        weights, meta = _weights_from_blob(bytes(model))
    else:
        weights, meta = load_weights(model)
    _AGENT = Agent(weights, meta, tt_mib=tt_mib)
    init_s = time.monotonic() - t0
    warm_s = 0.0
    if warm:
        t1 = time.monotonic()
        try:
            _warm(_AGENT)
        except Exception as exc:
            _emit(
                {
                    "event": "warm_incomplete",
                    "error": repr(exc)[:300],
                }
            )
        warm_s = time.monotonic() - t1
    if emit:
        _emit(
            {
                "event": "init",
                "init_seconds": round(init_s + warm_s, 3),
                "load_seconds": round(init_s, 3),
                "warm_seconds": round(warm_s, 3),
                "tt_mib": tt_mib,
                "model": {k: meta.get(k) for k in ("weights", "seed", "name") if k in meta},
            }
        )
    return _AGENT


def _weights_from_blob(blob: bytes) -> tuple[EvalWeights, dict]:
    model = model_io.read_model(blob)
    return weights_from_model_dict(model), model.get("_meta", {})


def get_move(fen: str, time_left_ms: int) -> str:
    """``agent.py``-compatible entry: FEN + remaining clock -> UCI."""
    ag = _AGENT
    if ag is None:
        ag = init()
    try:
        return ag.get_move(fen, time_left_ms)
    except Exception as exc:
        # Last-resort legality: never let the call raise out of get_move.
        _emit(
            {
                "event": "fallback",
                "reason": "fallback:agent_crash",
                "error": repr(exc)[:300],
            }
        )
        try:
            position = chess.Board(fen)
            if position.is_valid():
                return next((m.uci() for m in position.legal_moves), "0000")
        except ValueError:
            pass
        return "0000"


def configure_for_development(increment_ms: int = 0, reserve_ms: int = 10) -> None:
    """Arena development-clock hook: adjust increment/reserve assumptions."""
    ag = _AGENT or init()
    ag.increment_ms = int(increment_ms)
    ag.allocator.reserve_ms = float(reserve_ms)


def reset_for_tests() -> None:
    """Drop the singleton so a test can re-init with a different model."""
    global _AGENT
    _AGENT = None


# Cover every move flag, a king-bucket refresh and ordinary incremental updates.
_WARM_SCRIPT: tuple[tuple[str, list[str]], ...] = (
    (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ["e2e4", "d7d5", "e4d5", "d8d5", "g1f3", "b8c6"],
    ),
    (
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
        ["e1g1", "e8c8"],
    ),
    (
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
        ["e5d6"],
    ),
    (
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        ["a7a8q"],
    ),
    (
        "4k3/8/8/8/8/8/p7/1K6 b - - 0 1",
        ["a2a1n"],
    ),
    (
        "r3k3/1P6/8/8/8/8/8/4K3 w q - 0 1",
        ["b7a8q"],
    ),
    (
        "4k3/8/8/8/8/8/3K4/8 w - - 0 1",
        ["d2e2"],
    ),
    (
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        ["f3g5", "e8e7", "g5f7"],
    ),
)


def _match_move(board: Board, uci: str) -> int:
    n = generate_legal(board, _MOVES)
    for i in range(n):
        if move_to_uci(_MOVES[i]) == uci:
            return _MOVES[i]
    raise ValueError(f"warm script move {uci} not legal in {board.to_fen()}")


def _warm(ag: Agent) -> None:
    """Exercise every flag/kernel path so JIT cost lands in the init budget."""
    ev = ag.evaluator
    for fen, ucis in _WARM_SCRIPT:
        board = Board.from_fen(fen)
        ev.set_root(board)
        made = 0
        try:
            for uci in ucis:
                m = _match_move(board, uci)
                ev.push(board, m)
                board.make(m)
                made += 1
                ev.evaluate(board)
        finally:
            for _ in range(made):
                board.unmake()
                ev.pop()
        ev.evaluate(board)
    board = Board.from_fen(_WARM_SCRIPT[0][0])
    ev.set_root(board)
    ev.evaluate_wdl(board)
    state = GameState.from_fen(
        _WARM_SCRIPT[0][0],
        model_version=ag.model_version,
        utility_version=ag.utility_version,
    )
    ev.set_root(state.board)
    ag._stack_ok = True
    ag.searcher.search(state, max_depth=3)
