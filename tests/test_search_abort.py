"""Search interruptions and terminal positions at the root."""

from __future__ import annotations

import random
import time

import chess
import pytest

from engine.board import MAX_MOVES, move_to_uci, snapshot
from engine.movegen import generate_legal
from engine.search import DRAW, INF, MATE, Searcher
from engine.state import PLY_CAP, GameState, referee_terminal
from engine.tt import TranspositionTable
from tests import reference_outcome

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KIWI = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
ENDGAME = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"  # node_limit=251 case
TACTIC = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
MATE1 = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"
KRK = "k7/8/2K5/8/8/8/8/7R w - - 0 1"

# Root-terminal edge cases (verified against python-chess + the referee).
# Referee draw: fifty-move root even though a1a8 mates next ply.
FIFTY_WITH_MATE = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 100 50"
# Referee mate: checkmate beats the fifty-move claim (outcome() first).
MATED_AT_FIFTY = "R5k1/5ppp/8/8/8/8/8/6K1 b - - 101 50"
# Referee draw: absolute ply >= 600 (startpos pushed to fullmove 301).
CAP_ROOT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 301"
# Referee mate: mated at exactly ply 600 — outcome() beats the cap.
MATED_AT_CAP = "K7/1q6/2k5/8/8/8/8/8 w - - 1 301"
# Non-terminal root at ply 599 with b1b7 delivering mate exactly at 600.
PRE_CAP_MATE = "K7/8/2k5/8/8/8/8/1q6 b - - 0 300"

ABORT_FENS = (
    START,
    KIWI,
    ENDGAME,
    TACTIC,
    MATE1,
    KRK,
    "r1bqk2r/pp1ppppp/2n2n2/8/3PP3/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 1",
    "8/6k1/8/8/8/2K5/8/4R3 w - - 0 1",
    "rnbqk2r/pppp1ppp/5n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/1P6/8/4k3/8/4K3 w - - 0 1",
    "rnbq1bnr/pppkpppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1",
    "8/8/8/8/8/5k2/8/3K3q b - - 0 1",
)

ABORTS_TARGET = 20_000
TERMINAL_POSITIONS = 50_000


def _far() -> int:
    return time.monotonic_ns() + 10**12


def _searcher(mib: int = 1, **kw) -> Searcher:
    return Searcher(tt=TranspositionTable(mib=mib), **kw)


class _CommitTap:
    """Capture committed moves when search extracts the completed line."""

    def __init__(self, s: Searcher) -> None:
        self.s = s
        self.calls: list[dict] = []
        self._orig = s._extract_pv
        s._extract_pv = self._wrapped  # type: ignore[method-assign]

    def _wrapped(self, depth: int) -> list[int]:
        pv = self._orig(depth)
        self.calls.append(
            {
                "move": int(self.s.info.root_best),
                "score": int(self.s.info.root_score),
                "depth": int(depth),
                "pv": list(pv),
            }
        )
        return pv

    @property
    def last(self) -> dict | None:
        return self.calls[-1] if self.calls else None

    def close(self) -> None:
        self.s._extract_pv = self._orig  # type: ignore[method-assign]


def _expected_fallback(gs: GameState, root_hint: int = 0) -> int:
    """The move ``search()`` pre-establishes as the legal fallback."""
    buf = [0] * MAX_MOVES
    n = generate_legal(gs.board, buf)
    fb = buf[0]
    if root_hint:
        for i in range(n):
            if (buf[i] & 0x7FFF) == (root_hint & 0x7FFF):
                fb = buf[i]
                break
    return fb


def _assert_committed(res, tap: _CommitTap, gs: GameState, root_hint: int = 0) -> None:
    last = tap.last
    if last is None:
        assert res.move == _expected_fallback(gs, root_hint), (
            f"no completed iteration but played {move_to_uci(res.move)}; "
            f"expected the legal fallback "
            f"{move_to_uci(_expected_fallback(gs, root_hint))}"
        )
        assert res.depth == 0 and res.pv == []
        return
    assert res.move == last["move"], (
        f"torn-PV: played {move_to_uci(res.move)}, committed "
        f"{move_to_uci(last['move'])} at depth {last['depth']}"
    )
    assert res.pv == last["pv"], "aborted iteration overwrote the committed PV"
    assert res.depth == last["depth"]
    assert res.score == last["score"]


def test_regression_abort_returns_committed_move_known_case() -> None:
    """A stop at node 251 used to replace e2e4 with the incomplete b4f4."""
    s = _searcher(4)
    gs = GameState.from_fen(ENDGAME)
    tap = _CommitTap(s)
    try:
        res = s.search(gs, node_limit=251, hard_ns=_far(), max_depth=10)
    finally:
        tap.close()
    assert res.aborted
    assert tap.last is not None  # at least one iteration completed
    _assert_committed(res, tap, gs)


@pytest.mark.parametrize(
    "fen,reason,depth",
    [
        (FIFTY_WITH_MATE, "fifty_moves", 4),
        (START, "threefold_repetition", 4),
        (CAP_ROOT, "ply_cap", 3),
        ("6k1/8/8/8/8/8/1B6/K7 w - - 0 60", "insufficient_material", 3),
    ],
)
def test_draw_decided_at_root(fen: str, reason: str, depth: int) -> None:
    gs = GameState.from_fen(fen)
    if reason == "threefold_repetition":
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
            gs.apply_own_uci(uci)
    if reason == "ply_cap":
        assert gs.board.absolute_ply() == PLY_CAP
    assert referee_terminal(gs) == ("draw", reason)
    s = _searcher()
    s._begin(gs, _far(), 0)
    assert s._ab(depth, -INF, INF, 0, 1, 0) == DRAW
    assert s.info.nodes == 1
    result = _searcher().search(gs, hard_ns=_far(), max_depth=depth)
    assert result.score == DRAW
    assert result.depth == 0 and result.iterations == []
    assert chess.Move.from_uci(result.uci) in chess.Board(gs.board.to_fen()).legal_moves


def test_mate_at_ply_cap_is_mate_not_draw() -> None:
    gs = GameState.from_fen(MATED_AT_CAP)
    assert gs.board.absolute_ply() == PLY_CAP
    assert referee_terminal(gs) == ("black", "checkmate")
    s = _searcher(1)
    s._begin(gs, _far(), 0)
    assert s._ab(3, -INF, INF, 0, 1, 0) == -MATE


def test_fifty_move_claim_on_mated_ply_is_mate() -> None:
    """halfmove >= 100 AND mated on the same ply: outcome() beats fifty."""
    gs = GameState.from_fen(MATED_AT_FIFTY)
    assert gs.board.halfmove >= 100
    assert referee_terminal(gs) == ("white", "checkmate")
    s = _searcher(1)
    s._begin(gs, _far(), 0)
    assert s._ab(3, -INF, INF, 0, 1, 0) == -MATE


def test_mate_in_one_at_the_cap_is_found() -> None:
    gs = GameState.from_fen(PRE_CAP_MATE)
    assert gs.board.absolute_ply() == PLY_CAP - 1
    assert referee_terminal(gs) is None
    s = _searcher(1)
    s._begin(gs, _far(), 0)
    nodes0 = s.info.nodes
    v = s._ab(3, -INF, INF, 0, 1, 0)
    assert s.info.nodes - nodes0 > 1  # a real search ran
    assert v == MATE - 1


def test_twofold_root_is_not_terminal() -> None:
    """Only a third occurrence ends the game at the root."""
    gs = GameState.from_fen(START)
    for u in ("g1f3", "g8f6", "f3g1", "f6g8"):
        gs.apply_own_uci(u)
    assert referee_terminal(gs) is None  # twofold only
    s = _searcher(1)
    s._begin(gs, _far(), 0)
    nodes0 = s.info.nodes
    v = s._ab(3, -INF, INF, 0, 1, 0)
    assert s.info.nodes - nodes0 > 1  # real search, not a false draw claim
    assert -MATE < v < MATE


def test_fifty_move_play_path_returns_legal_without_search() -> None:
    gs = GameState.from_fen(FIFTY_WITH_MATE)
    s = _searcher(1)
    mv = s.choose_move(gs, 5000)
    buf = [0] * MAX_MOVES
    n = generate_legal(gs.board, buf)
    assert any(move_to_uci(buf[i]) == mv for i in range(n))
    assert s.info.nodes == 0  # decided by the referee: no search ran


def test_pre_fifty_mate_in_one_play_path_still_searches() -> None:
    gs = GameState.from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 99 50")
    assert referee_terminal(gs) is None
    s = _searcher(1)
    assert s.choose_move(gs, 5000) == "a1a8"
    assert s.info.nodes > 0


@pytest.mark.parametrize("target", [256, pytest.param(ABORTS_TARGET, marks=pytest.mark.slow)])
def test_abort_keeps_completed_move(target: int) -> None:
    """Interrupt both main and quiescence search with node and time limits."""
    rng = random.Random(0xB03F1)
    s = _searcher(4)
    aborts = 0
    with_committed = 0
    phases = set()
    clock_aborts = 0
    while aborts < target:
        fen = rng.choice(ABORT_FENS)
        gs = GameState.from_fen(fen)
        buf = [0] * MAX_MOVES
        n = generate_legal(gs.board, buf)
        if n == 0:
            continue
        # ~1 trial in 9 uses an injected monotonic clock that jumps past the
        # deadline mid-search — the same path a real 120+0.5 flag fall hits.
        use_clock = rng.random() < 0.11
        hint = buf[rng.randrange(n)] if rng.random() < 0.12 else 0
        if use_clock:
            expire_after = rng.randint(6, 300)
            base = time.monotonic_ns()
            hard = base + 50_000_000
            reads = {"n": 0}

            def clock(
                reads: dict = reads,
                base: int = base,
                hard: int = hard,
                k: int = expire_after,
            ) -> int:
                reads["n"] += 1
                return hard + 1 if reads["n"] >= k else base

            srch = _searcher(4, now=clock)
            kw = {"hard_ns": hard}
        else:
            limit = rng.choice(
                (
                    rng.randint(1, 60),
                    rng.randint(30, 300),
                    rng.randint(200, 900),
                )
            )
            srch = s
            kw = {"node_limit": limit, "hard_ns": _far()}
        tap = _CommitTap(srch)
        try:
            res = srch.search(gs, max_depth=10, root_hint=hint, **kw)
        finally:
            tap.close()
        if not res.aborted:
            continue
        aborts += 1
        if use_clock:
            clock_aborts += 1
        phases.add(srch.info.phase)
        _assert_committed(res, tap, gs, hint)
        with_committed += tap.last is not None
    assert {1, 2} <= phases
    assert 0 < clock_aborts < target
    assert with_committed >= target // 2


# referee_terminal() termination name -> REASONS bucket for the root note.
_ROOT_REASON = {
    "checkmate": "mate",
    "stalemate": "stalemate",
    "insufficient_material": "insufficient",
    "seventyfive_moves": "seventyfive",
    "fivefold_repetition": "fivefold",
    "threefold_repetition": "rep",
    "fifty_moves": "fifty",
    "ply_cap": "cap",
}
_TERMINAL_STATS = set(_ROOT_REASON.values())


def _check_root(
    cb: chess.Board, gs: GameState, s: Searcher, reasons: dict, check_driver: bool
) -> None:
    assert cb.is_valid(), cb.fen()
    expected = reference_outcome(cb)
    reason = expected[1] if expected else "nonterminal"
    reasons[reason] = reasons.get(reason, 0) + 1
    before = {r: s.stats[r] for r in _TERMINAL_STATS}
    s._begin(gs, _far(), 0)
    score = s._ab(1, -INF, INF, 0, 1, 0)
    if expected is None:
        assert s.info.nodes > 1 and -MATE < score < MATE, cb.fen()
    else:
        # Even a child with the same score would use another node.
        assert s.info.nodes == 1, cb.fen()
        assert score == (DRAW if expected[0] == "draw" else -MATE), cb.fen()
        changed = {r: s.stats[r] - before[r] for r in before if s.stats[r] != before[r]}
        assert changed == {_ROOT_REASON[reason]: 1}, cb.fen()
    if check_driver:
        result = s.search(gs, hard_ns=_far(), max_depth=1)
        assert not result.aborted, cb.fen()
        if expected is None:
            assert result.depth >= 1, cb.fen()
        else:
            assert result.depth == 0 and result.score == score, cb.fen()
        if cb.legal_moves:
            assert chess.Move.from_uci(result.uci) in cb.legal_moves, cb.fen()
        else:
            assert result.move == 0, cb.fen()


@pytest.mark.parametrize("target", [1000, pytest.param(TERMINAL_POSITIONS, marks=pytest.mark.slow)])
def test_terminal_scores_match_referee(target: int) -> None:
    """Check the recursive root and public driver against python-chess."""
    rng = random.Random(0x7E3D)
    s = _searcher(1)
    reasons: dict[str, int] = {}
    compared = 0

    def compare(cb: chess.Board, gs: GameState, *, driver: bool = True) -> None:
        nonlocal compared
        _check_root(cb, gs, s, reasons, driver)
        compared += 1

    edge_fens = [
        FIFTY_WITH_MATE,  # fifty root with a mate-in-1 available -> draw
        MATED_AT_FIFTY,  # mated AND halfmove>=100 -> mate
        CAP_ROOT,  # abs_ply 600 with legal moves -> draw
        MATED_AT_CAP,  # mated at exactly ply 600 -> mate
        PRE_CAP_MATE,  # ply 599, mate-in-1 at the cap -> search finds it
        "8/8/8/3k4/8/3K4/3R4/8 w - - 99 40",  # halfmove 99: near-fifty
        "8/8/8/3k4/8/3K4/8/3N4 w - - 100 40",  # fifty
        "6k1/8/8/8/8/8/1B6/K7 w - - 100 60",  # fifty AND insufficient
        "k7/8/8/8/8/8/8/K6R w - - 99 55",  # near-fifty
        "k7/8/8/8/8/8/8/K6R w - - 100 55",  # fifty
        "k7/8/8/8/8/8/8/K6R w - - 149 55",  # near-seventyfive
        "k7/8/8/8/8/8/8/K6R w - - 150 55",  # seventyfive
        "8/8/8/8/8/8/8/K6k w - - 0 1",  # bare kings, legal moves
        "8/8/8/8/8/8/2B5/K6k w - - 0 1",  # KBvK
        "8/8/8/8/8/8/3N4/K6k w - - 0 1",  # KNvK
        "6k1/8/8/8/8/5b2/6B1/K7 w - - 0 1",  # KBvKB same-colour bishops
        "k7/8/1Q6/8/8/8/K7/8 b - - 0 1",  # stalemate shapes
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
        "k7/2Q5/8/8/8/8/8/K7 b - - 0 1",
        "K7/8/8/8/4q3/8/8/6k1 w - - 0 1",  # mated / near-mate
        "8/8/8/8/8/2k5/1q6/K7 w - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b - - 0 300",  # ply 599
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b - - 0 301",  # ply 601
        "k7/8/8/8/8/8/8/K6R w - - 100 301",  # fifty and ply cap
        "k7/8/8/8/8/8/8/K6R b - - 99 300",  # near-fifty at ply 599
    ]
    for fen in edge_fens:
        cb = chess.Board(fen)
        gs = GameState.from_fen(fen)
        compare(cb, gs)
        for mv in list(cb.legal_moves):
            cb2 = chess.Board(fen)
            cb2.push(mv)
            gs2 = GameState.from_fen(fen)
            gs2.apply_own_uci(mv.uci())
            compare(cb2, gs2)

    # Repetition counts at the root.
    for cycles in (1, 2, 4):
        cb = chess.Board()
        gs = GameState.from_fen(START)
        seq = ("g1f3", "g8f6", "f3g1", "f6g8")
        for _rep in range(cycles):
            for u in seq:
                compare(cb, gs)
                gs.apply_own_uci(u)
                cb.push_uci(u)

    # Long reversible games can reach both a repetition and the fifty-move limit.
    for _ in range(40):
        cb = chess.Board("8/8/8/8/3k4/8/3K4/3r3R w - - 0 1")
        gs = GameState.from_fen(cb.fen())
        while not cb.is_game_over() and cb.halfmove_clock < 160:
            compare(cb, gs)
            if cb.is_repetition(3) and cb.halfmove_clock >= 100:
                break
            mv = rng.choice(list(cb.legal_moves))
            gs.apply_own_uci(mv.uci())
            cb.push(mv)

    # fivefold reached past seventyfive: outcome() orders seventyfive first.
    cb = chess.Board()
    gs = GameState.from_fen(START)
    seq = ("g1f3", "g8f6", "f3g1", "f6g8")
    for _rep in range(38):
        for u in seq:
            compare(cb, gs)
            gs.apply_own_uci(u)
            cb.push_uci(u)

    # Keep the full random sample in addition to the boundary checks.
    random_target = max(target, compared + target * 4 // 5)
    while compared < random_target:
        cb = chess.Board()
        gs = GameState.from_fen(START)
        opening = 0 if compared < target * 4 // 5 else rng.randint(2, 30)
        for _ in range(opening):
            if cb.is_game_over():
                break
            mv = rng.choice(list(cb.legal_moves))
            gs.apply_own_uci(mv.uci())
            cb.push(mv)
        while compared < random_target:
            compare(cb, gs, driver=compared % 10 == 0)
            if cb.is_game_over():
                break
            mv = rng.choice(list(cb.legal_moves))
            gs.apply_own_uci(mv.uci())
            cb.push(mv)

    assert compared >= target
    for k in (
        "checkmate",
        "threefold_repetition",
        "fifty_moves",
        "ply_cap",
        "insufficient_material",
        "stalemate",
        "nonterminal",
    ):
        assert reasons.get(k, 0) > 0, f"no coverage for {k}: {reasons}"


def test_exception_in_leaf_restores_observed_position_and_callbacks():
    state = GameState.from_fen(START)
    state.apply_own_uci("e2e4")
    before = snapshot(state.board)
    path = []

    def evaluate(board):
        if len(path) >= 2:
            raise ArithmeticError("leaf evaluation failed")
        return 0

    searcher = _searcher(eval_fn=evaluate)
    searcher.on_make.append(lambda ply, move: path.append((ply, move)))
    searcher.on_unmake.append(lambda ply, move: path.pop())
    with pytest.raises(ArithmeticError, match="leaf evaluation"):
        searcher.search(state, max_depth=3)
    assert not path
    assert snapshot(state.board) == before
    assert state.board._un == 1


def test_expired_clock_reports_fallback():
    searcher = _searcher(now=lambda: 10)
    result = searcher.search(GameState.from_fen(START), hard_ns=10, max_depth=2)
    assert result.aborted and result.fallback_used
    assert result.depth == 0 and not result.pv
    assert chess.Move.from_uci(result.uci) in chess.Board().legal_moves
