"""Search correctness, abort replay, referee comparisons and cache reuse."""

from __future__ import annotations

import random
import time

import chess
import numpy as np
import pytest

from engine.board import MAX_MOVES, decode_move, move_to_uci, snapshot
from engine.clock import (
    DEFAULT_UNWIND_MARGIN_NS,
    IterationScaler,
    TimeAllocator,
    measure_unwind_ns,
    validate_bridge,
)
from engine.movegen import generate_legal
from engine.search import (
    INF,
    MATE,
    MATE_IN_MAX,
    Searcher,
    _gives_check_fast,
    simple_eval,
)
from engine.state import PLY_CAP, GameState, _match_uci, referee_terminal
from engine.tt import BOUND_EXACT, TranspositionTable, ValueContext
from tests import reference_outcome
from tests.test_search_abort import _CommitTap, _assert_committed

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KIWI = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
ENDGAME = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
TACTIC = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"

ABORT_TRIALS = 10_000
TERMINAL_POSITIONS = 50_000


def _searcher(mib: int = 4, **kw) -> Searcher:
    return Searcher(tt=TranspositionTable(mib=mib), **kw)


def _far() -> int:
    return time.monotonic_ns() + 600_000_000_000


# Basic correctness


def test_search_returns_legal_move() -> None:
    s = _searcher()
    for fen in (START, KIWI, ENDGAME, TACTIC):
        gs = GameState.from_fen(fen)
        res = s.search(gs, hard_ns=_far(), max_depth=4)
        buf = [0] * MAX_MOVES
        n = generate_legal(gs.board, buf)
        assert res.move != 0
        assert any(buf[i] == res.move for i in range(n)), (fen, res.uci)
        assert res.depth >= 1


def test_completed_move_overrides_a_deeper_cached_hint() -> None:
    state = GameState.from_fen(START)
    s = _searcher()
    stale = _match_uci(state.board, "a2a3")
    ctx = ValueContext(0, PLY_CAP, 0, 0, 1, True)
    s.tt.store(state.board.key, stale, 0, 10, 24, BOUND_EXACT, ctx, 0)
    result = s.search(state, max_depth=1)
    assert result.move != stale
    assert result.pv[0] == result.move


def test_special_checks_restore_the_board() -> None:
    moves = np.empty(MAX_MOVES, dtype=np.uint32)
    for fen, uci in (
        ("5k2/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1"),
        ("8/8/8/R2pP2k/8/8/8/4K3 w - d6 0 1", "e5d6"),
    ):
        board = GameState.from_fen(fen).board
        before = snapshot(board)
        n = generate_legal(board, moves)
        move = next(m for m in moves[:n] if move_to_uci(m) == uci)
        assert _gives_check_fast(board, move)
        assert snapshot(board) == before and board._un == 0


def test_mate_in_one_found() -> None:
    s = _searcher()
    gs = GameState.from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    res = s.search(gs, hard_ns=_far(), max_depth=4)
    assert res.uci == "a1a8"
    assert res.score > MATE_IN_MAX  # mate score band


def test_mate_in_two_found() -> None:
    """Pruning a quiet check here once delayed the forced mate by a move."""
    s = _searcher()
    gs = GameState.from_fen("k7/8/2K5/8/8/8/8/7R w - - 0 1")
    res = s.search(gs, hard_ns=_far(), max_depth=7)
    assert res.score == MATE - 3  # forced mate-in-2 under DEFAULT params
    assert res.uci in ("c6b6", "c6c7")
    buf = [0] * MAX_MOVES
    n = generate_legal(gs.board, buf)
    assert any(buf[i] == res.move for i in range(n))


def test_terminal_root_returns_no_move() -> None:
    s = _searcher()
    mated = GameState.from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert referee_terminal(mated) == ("black", "checkmate")
    res = s.search(mated, hard_ns=_far())
    assert res.move == 0 and res.uci == "0000"


def test_qsearch_no_standpat_in_check() -> None:
    s = _searcher()
    # side to move is checkmated on the spot
    gs = GameState.from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    s._begin(gs, _far(), 0)
    v = s._qs(-INF, INF, 1)
    assert v == -MATE + 1
    # in check with legal evasions (no captures): qsearch must search them
    gs2 = GameState.from_fen("8/8/8/8/8/8/8/r3K2k w - - 0 1")
    s._begin(gs2, _far(), 0)
    v2 = s._qs(-INF, INF, 1)
    assert -MATE_IN_MAX < v2 < MATE_IN_MAX
    assert s.info.nodes > 1


def test_threefold_in_game_history_is_terminal() -> None:
    gs = GameState.from_fen(START)
    for _ in range(2):
        for u in ("g1f3", "g8f6", "f3g1", "f6g8"):
            gs.apply_own_uci(u)
    assert referee_terminal(gs) == ("draw", "threefold_repetition")


def test_null_move_never_enters_history_or_ply_budget() -> None:
    s = _searcher()
    gs = GameState.from_fen(KIWI)
    s._begin(gs, _far(), 0)
    b = gs.board
    ply0 = b.absolute_ply()
    half0 = b.halfmove
    key0 = int(b.key)
    s._make_null(0)
    assert b.absolute_ply() == ply0  # official budget untouched
    assert b.side == 1
    # path floor bounds the repetition scan: the pre-null position is off-limits
    ph, gh = s._rep_scan(1)
    assert ph is False
    s._unmake_null(0)
    assert int(b.key) == key0 and b.halfmove == half0 and b.absolute_ply() == ply0


def test_null_position_cannot_count_as_a_repetition() -> None:
    state = GameState.from_fen(START)
    state.make_null()
    for uci in ("g8f6", "g1f3", "f6g8", "f3g1"):
        state.push_search_uci(uci)
    assert state.repetition_count() == 1


def test_in_path_repetition_detected() -> None:
    s = _searcher()
    gs = GameState.from_fen(START)
    s._begin(gs, _far(), 0)
    b = gs.board
    moves = []
    for ply, uci in enumerate(("g1f3", "g8f6", "f3g1", "f6g8")):
        move = _match_uci(b, uci)
        moves.append(move)
        s._make(ply, move)
    repeated, _ = s._rep_scan(4)
    assert repeated
    for ply in reversed(range(len(moves))):
        s._unmake(ply, moves[ply])
    assert b.to_fen() == START


def test_reasons_are_recorded() -> None:
    s = _searcher()
    gs = GameState.from_fen(KIWI)
    s.search(gs, hard_ns=_far(), max_depth=6)
    # at least the common pruning machinery must have fired and been counted
    assert s.stats["lmp"] + s.stats["futility"] + s.stats["see_quiet"] > 0
    assert s.stats["tt_cut"] + s.stats["nmp"] > 0


def test_lmrs_and_researches_happen() -> None:
    s = _searcher()
    gs = GameState.from_fen(KIWI)
    s.search(gs, hard_ns=_far(), max_depth=7)
    assert s.stats["lmr"] > 0
    assert s.stats["lmr_research"] > 0


def test_nmp_verification_is_live_at_search_depths() -> None:
    s = _searcher()
    gs = GameState.from_fen("8/3k4/8/8/2p5/8/8/2K1N3 w - - 0 1")
    s.search(gs, hard_ns=_far(), max_depth=8)
    assert s.stats["nmp"] > 0
    assert s.stats["nmp_verify_fail"] > 0


def test_white_pawn_previous_move_scores_history() -> None:
    """White pawns use code 0. Only -1 means no previous move."""
    from engine.board import PAWN
    from engine.history import HistoryTables

    hist = HistoryTables()
    gs = GameState.from_fen(START)
    board = gs.board
    buf = [0] * MAX_MOVES
    n = generate_legal(board, buf)
    assert n > 0
    m = buf[0]
    piece = board._sq[m & 63]
    hist.update_quiets(
        board,
        m,
        [m],
        1,
        depth=8,
        prev1=(PAWN, 28),  # a white pawn moved to e4 last ply
        prev2=(-1, 0),  # no two-plies-up move
    )
    assert int(hist.cont[0, PAWN, 28, piece, (m >> 6) & 63]) != 0
    assert int(hist.counter[PAWN, 28]) == m
    # and the ordering path reads both back
    assert hist.counter_move((PAWN, 28)) == m
    assert hist.counter_move((-1, 0)) == 0
    s = hist.quiet_score(board, m & 63, (m >> 6) & 63, piece, (PAWN, 28), (-1, 0))
    assert s != 0
    # a null-move sentinel is still "no previous move"
    s2 = hist.quiet_score(board, m & 63, (m >> 6) & 63, piece, (-1, 0), (-1, 0))
    assert s != s2


def test_no_research_starts_after_stop() -> None:
    s = _searcher()
    gs = GameState.from_fen(KIWI)
    stopped_entries = 0
    armed = False
    orig = s._ab

    prev_lmr = 0

    def tap(d, a, b, p, pv, cn):
        nonlocal stopped_entries, armed, prev_lmr
        if s.deadline.stop:
            stopped_entries += 1
        # The "lmr" counter bumps immediately before the reduced call —
        # a call entered right after a bump IS that reduced search.
        bumped = s.stats["lmr"] > prev_lmr
        prev_lmr = s.stats["lmr"]
        # beta > 0 means the parent's alpha < 0, so the torn score 0 > alpha
        # would force the re-search — exactly the window the defect lives in.
        if not armed and bumped and p >= 1 and pv == 0 and cn == 1 and b == a + 1 and b > 0:
            armed = True
            s.deadline.stop = True  # the deadline lands inside the reduced call
        return orig(d, a, b, p, pv, cn)

    s._ab = tap
    try:
        res = s.search(gs, hard_ns=_far(), max_depth=8)
    finally:
        s._ab = orig
    assert armed  # the stop-inside-a-reduced-search scenario really ran
    assert res.aborted
    assert stopped_entries == 0


def test_search_stack_sentinel_is_not_a_piece() -> None:
    s = _searcher()
    gs = GameState.from_fen(KIWI)
    s._begin(gs, _far(), 0)
    assert s.ss_piece[3] == -1 and s.ss_piece[2] == -1
    # what _ab writes around a null: an empty (move, piece) pair
    s.ss_null[4] = 1
    s.ss_move[4] = 0
    s.ss_piece[4] = -1
    s._make_null(0)
    # the child reads "no previous move" — no counter/continuation ordering
    assert s.hist.counter_move((s.ss_piece[4], (s.ss_move[4] >> 6) & 63)) == 0
    s._unmake_null(0)
    assert s.ss_piece[4] == -1 and s.ss_move[4] == 0


def test_aborted_iteration_never_overwrites_completed_pv() -> None:
    s = _searcher()
    gs = GameState.from_fen(KIWI)
    full = s.search(gs, hard_ns=_far(), max_depth=4)
    assert full.pv
    for limit in (60, 150, 400, 1200, 4000):
        tap = _CommitTap(s)
        try:
            res = s.search(gs, node_limit=limit, hard_ns=_far(), max_depth=12)
        finally:
            tap.close()
        if res.aborted and tap.last is not None:
            _assert_committed(res, tap, gs)
            assert res.move
            return
    pytest.fail("no limit produced an abort after a completed iteration")


def test_hard_deadline_is_monotonic() -> None:
    s = _searcher()
    gs = GameState.from_fen(KIWI)
    t0 = time.monotonic()
    res = s.search(gs, hard_ns=time.monotonic_ns() + 80_000_000, max_depth=12)
    elapsed = time.monotonic() - t0
    assert res.aborted
    # stop + unwind must land well inside the margin scale
    assert elapsed < 0.4
    buf = [0] * MAX_MOVES
    n = generate_legal(gs.board, buf)
    assert any(buf[i] == res.move for i in range(n))


def test_objmode_clock_bridge_validates() -> None:
    assert validate_bridge()


def test_deadline_node_limit_fires_everywhere() -> None:
    s = _searcher()
    for limit in (1, 2, 17, 333):
        gs = GameState.from_fen(KIWI)
        res = s.search(gs, node_limit=limit, hard_ns=_far(), max_depth=8)
        assert res.aborted and s.info.nodes <= limit + 1
        buf = [0] * MAX_MOVES
        n = generate_legal(gs.board, buf)
        assert any(buf[i] == res.move for i in range(n))


def test_allocator_bounds() -> None:
    alloc = TimeAllocator()
    for left in (120_000, 60_000, 5_000, 900):
        a = alloc.allocate(left, 500, 0)
        assert 0 < a.soft_ns <= a.hard_ns
        assert a.hard_ns <= left * 1_000_000


def test_allocator_reserve_is_a_remaining_time_floor() -> None:
    alloc = TimeAllocator()
    for left in (120_000, 20_000, 5_000, 900, 300, 150, 90, 80, 50, 1):
        for overhead in (0.0, 40.0):
            a = alloc.allocate(left, 500, 0, overhead_ms=overhead)
            floor = max(0.0, left - alloc.reserve_ms - overhead) * 1_000_000
            assert a.hard_ns <= floor, (left, overhead, a.hard_ns)
            assert 0 <= a.soft_ns <= a.hard_ns
    a = alloc.allocate(50, 500, 0)
    assert a.hard_ns == 0 and a.soft_ns == 0


def test_scaler_directions() -> None:
    sc = IterationScaler()
    rising = sc.scale(
        depth=8,
        stable_iters=0,
        score_drop_cp=60,
        best_move_node_fraction=0.1,
        contender_gap_cp=5,
    )
    falling = sc.scale(
        depth=8,
        stable_iters=8,
        score_drop_cp=-20,
        best_move_node_fraction=0.9,
        contender_gap_cp=200,
    )
    assert rising > 1.0 and falling < 1.0


def test_unwind_margin_is_measured() -> None:
    """The shipped margin must dominate the real unwind tail."""
    gs = GameState.from_fen(KIWI)
    buf = [0] * MAX_MOVES
    line = []
    for _ in range(24):
        if not generate_legal(gs.board, buf):
            break
        line.append(buf[0])
        gs.board.make(buf[0])
    for _ in line:
        gs.board.unmake()

    def unwind_once() -> None:
        for move in line:
            gs.board.make(move)
        for _ in line:
            gs.board.unmake()

    worst = measure_unwind_ns(unwind_once, reps=32)
    assert gs.board.to_fen() == KIWI
    assert 0 < worst < DEFAULT_UNWIND_MARGIN_NS


ABORT_POSITIONS = [
    START,
    KIWI,
    ENDGAME,
    TACTIC,
    "r1bqk2r/pp1ppppp/2n2n2/8/3PP3/2N2N2/PPP2PPP/R1BQKB1R w KQkq - 0 1",
    "8/6k1/8/8/8/2K5/8/4R3 w - - 0 1",
    "rnbqk2r/pppp1ppp/5n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
]


def test_abort_replay_gate() -> None:
    rng = random.Random(0xA10)
    s = _searcher(mib=4)
    depth = 0

    def mk(_p: int, _m: int) -> None:
        nonlocal depth
        depth += 1

    def umk(_p: int, _m: int) -> None:
        nonlocal depth
        depth -= 1
        assert depth >= 0

    s.on_make.append(mk)
    s.on_unmake.append(umk)
    s.on_null.append(lambda _p: mk(_p, 0))
    s.on_unnull.append(lambda _p: umk(_p, 0))

    phases = set()
    aborted_trials = 0
    buf = [0] * MAX_MOVES
    while aborted_trials < ABORT_TRIALS:
        gs = GameState.from_fen(rng.choice(ABORT_POSITIONS))
        before = snapshot(gs.board)
        undo_size = gs.board._un
        limit = rng.randint(1, 160)
        res = s.search(gs, node_limit=limit, hard_ns=_far(), max_depth=8)
        if not res.aborted:
            continue
        aborted_trials += 1
        phases.add(s.info.phase)
        assert snapshot(gs.board) == before
        assert gs.board._un == undo_size
        assert depth == 0
        # The next turn reuses the table left behind by the interrupted search.
        followup = s.search(gs, node_limit=48, hard_ns=_far(), max_depth=8)
        n = generate_legal(gs.board, buf)
        assert followup.move in buf[:n], (limit, followup.uci)
        assert depth == 0
    assert {1, 2} <= phases


def _compare(cb: chess.Board, gs: GameState, reasons: dict) -> int:
    want = reference_outcome(cb)
    got = referee_terminal(gs)
    if want is not None:
        reasons[want[1]] = reasons.get(want[1], 0) + 1
    else:
        reasons["nonterminal"] = reasons.get("nonterminal", 0) + 1
    assert got == want, f"disagree: ours={got} oracle={want} fen={cb.fen()}"
    return 1


def test_terminal_adjudication_gate() -> None:
    rng = random.Random(0x7EF)
    reasons: dict[str, int] = {}
    compared = 0

    cb = chess.Board()
    gs = GameState.from_fen(START)
    for u in ("g1f3", "g8f6", "f3g1", "f6g8") * 3:
        compared += _compare(cb, gs, reasons)
        gs.apply_own_uci(u)
        cb.push_uci(u)

    cap_pre = "K7/8/2k5/8/8/8/8/1q6 b - - 0 300"  # black mates at ply 600
    cb = chess.Board(cap_pre)
    gs = GameState.from_fen(cap_pre)
    compared += _compare(cb, gs, reasons)
    gs.apply_own_uci("b1b7")
    cb.push_uci("b1b7")
    compared += _compare(cb, gs, reasons)
    assert reasons.get("checkmate", 0) >= 1
    edge_fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b - - 0 300",
        "8/8/8/3k4/8/3K4/3R4/8 w - - 99 40",
        "8/8/8/3k4/8/3K4/8/3N4 w - - 100 40",
        "6k1/8/8/8/8/8/1B6/K7 w - - 100 60",
        "k7/8/8/8/8/8/8/K6R w - - 99 55",
        "8/8/8/8/8/8/8/K6k w - - 0 1",  # bare kings
        "8/8/8/8/8/8/6B1/K6k w - - 0 1",
        "k7/8/1Q6/8/8/8/K7/8 b - - 0 1",  # mate/stalemate shapes
        "k7/8/1Q6/K7/8/8/8/8 b - - 0 1",
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
        "k7/2Q5/8/8/8/8/8/K7 b - - 0 1",
        "K7/8/8/8/4q3/8/8/6k1 w - - 0 1",
        "8/8/8/8/8/2k5/1q6/K7 w - - 0 1",
    ]
    for fen in edge_fens:
        cb = chess.Board(fen)
        gs = GameState.from_fen(fen)
        compared += _compare(cb, gs, reasons)
        # and every legal move's landing position
        for mv in list(cb.legal_moves):
            cb.push(mv)
            gs2 = GameState.from_fen(fen)
            gs2.apply_own_uci(mv.uci())
            compared += _compare(cb, gs2, reasons)
            cb.pop()

    while compared < TERMINAL_POSITIONS:
        cb = chess.Board()
        gs = GameState.from_fen(START)
        opening = 0 if compared < 34_000 else rng.randint(2, 30)
        for _ in range(opening):
            if cb.is_game_over():
                break
            mv = rng.choice(list(cb.legal_moves))
            gs.apply_own_uci(mv.uci())
            cb.push(mv)
        while compared < TERMINAL_POSITIONS:
            compared += _compare(cb, gs, reasons)
            if cb.is_game_over():
                break
            mv = rng.choice(list(cb.legal_moves))
            gs.apply_own_uci(mv.uci())
            cb.push(mv)

    assert compared >= TERMINAL_POSITIONS
    for k in (
        "checkmate",
        "threefold_repetition",
        "fifty_moves",
        "ply_cap",
        "insufficient_material",
        "stalemate",
    ):
        assert reasons.get(k, 0) > 0, f"no coverage for {k}: {reasons}"


# Replay the same 40 plies at each table size to measure reuse across turns.
LONG_GAME = (
    "b1a3 d7d6 a3b1 c8e6 a2a3 a7a6 b2b3 f7f6 g2g3 c7c5 g1h3 e8d7 "
    "c1b2 d8a5 b2e5 d6e5 f2f3 b7b5 h3f2 g7g5 b1c3 d7d6 b3b4 d6c7 "
    "c3a4 e6d7 d1c1 c7c8 f2h3 e5e4 a1a2 e4f3 c1a1 e7e5 a1c3 a5b6 "
    "c3a1 a8a7 a1d4 h7h5"
).split()


def test_tt_sweep_gate() -> None:
    results = {}
    for mib in (64, 128, 256, 512):
        s = _searcher(mib=mib)
        s.new_game()
        gs = GameState.from_fen(START)
        hits = 0
        for uci in LONG_GAME:
            res = s.search(gs, hard_ns=_far(), max_depth=4)
            buf = [0] * MAX_MOVES
            n = generate_legal(gs.board, buf)
            assert any(buf[i] == res.move for i in range(n)), (mib, uci)
            hits += s.info.tt_hits
            gs.apply_own_uci(uci)  # fixed line: same positions for every size
        results[mib] = hits
    # larger tables must retain enough for at least as much reuse on the game
    assert results[512] >= results[64]
    assert all(v > 0 for v in results.values())


def test_fallback_legal_before_expensive_work() -> None:
    s = _searcher()
    gs = GameState.from_fen(KIWI)
    res = s.search(gs, hard_ns=time.monotonic_ns() - 1, max_depth=8)
    buf = [0] * MAX_MOVES
    n = generate_legal(gs.board, buf)
    assert any(buf[i] == res.move for i in range(n))


def test_book_answer_used_when_legal() -> None:
    s = _searcher()
    gs = GameState.from_fen(START)
    mv = s.choose_move(gs, 5_000, root_answer=lambda _s: "e2e4")
    assert mv == "e2e4"


def test_compact_book_answer_preserves_promotion_piece() -> None:
    state = GameState.from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    buf = [0] * MAX_MOVES
    n = generate_legal(state.board, buf)
    knight = next(m for m in buf[:n] if move_to_uci(m) == "a7a8n")
    searcher = _searcher()
    assert searcher.choose_move(state, 0, root_answer=lambda _: knight & 0x7FFF) == "a7a8n"
    assert searcher.info.nodes == 0


@pytest.mark.parametrize("answer", [None, object(), "e2e5", RuntimeError("tablebase read failed")])
def test_invalid_book_answer_falls_back_to_search(answer) -> None:
    def lookup(_state):
        if isinstance(answer, Exception):
            raise answer
        return answer

    state = GameState.from_fen(START)
    searcher = _searcher()
    uci = searcher.choose_move(state, 1500, root_answer=lookup, max_depth=4)
    assert chess.Move.from_uci(uci) in chess.Board().legal_moves
    assert searcher.info.nodes > 0


def test_terminal_position_returns_0000() -> None:
    s = _searcher()
    gs = GameState.from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert s.choose_move(gs, 5_000) == "0000"


def test_legality_recheck_of_final_move() -> None:
    s = _searcher()
    rng = random.Random(3)
    for _ in range(12):
        cb = chess.Board()
        for _ in range(rng.randint(0, 40)):
            if cb.is_game_over():
                break
            cb.push(rng.choice(list(cb.legal_moves)))
        if cb.is_game_over():
            continue
        gs = GameState.from_fen(cb.fen())
        res = s.search(gs, hard_ns=_far(), max_depth=4)
        buf = [0] * MAX_MOVES
        n = generate_legal(gs.board, buf)
        assert any(buf[i] == res.move for i in range(n)), gs.board.to_fen()


def test_correction_history_learns_residual() -> None:
    """Correction updates move the corrected score toward searched evidence
    relative to the raw static value (never recursively on itself)."""
    from engine.history import HistoryTables

    h = HistoryTables()
    gs = GameState.from_fen(KIWI)
    b = gs.board
    raw = simple_eval(b)
    before = h.correction_cp(b, b.side)
    for _ in range(6):
        h.update_correction(b, b.side, depth=8, raw_static=raw, best=raw + 60)
    after = h.correction_cp(b, b.side)
    assert after > before  # learned the +60 residual direction
    assert after <= 60


def test_move_decode_consistency() -> None:
    gs = GameState.from_fen(KIWI)
    buf = [0] * MAX_MOVES
    n = generate_legal(gs.board, buf)
    for i in range(n):
        frm, to, promo, flag, piece, captured = decode_move(buf[i])
        assert 0 <= frm < 64 and 0 <= to < 64
        assert gs.board._sq[frm] == piece
