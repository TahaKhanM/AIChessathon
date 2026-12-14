"""Tactics, move selection, pruning and transposition table reuse."""

from __future__ import annotations

import chess
import pytest

from engine.board import MAX_MOVES, decode_move, snapshot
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

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KIWI = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
ENDGAME = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
TACTIC = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"


def _searcher(mib: int = 4, **kw) -> Searcher:
    return Searcher(tt=TranspositionTable(mib=mib), **kw)


def test_search_returns_legal_move() -> None:
    s = _searcher()
    for fen in (START, KIWI, ENDGAME, TACTIC):
        gs = GameState.from_fen(fen)
        res = s.search(gs, max_depth=4)
        assert chess.Move.from_uci(res.uci) in chess.Board(fen).legal_moves
        assert res.depth == 4 and not res.aborted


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
    for fen, uci in (
        ("5k2/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1"),
        ("8/8/8/R2pP2k/8/8/8/4K3 w - d6 0 1", "e5d6"),
    ):
        board = GameState.from_fen(fen).board
        before = snapshot(board)
        move = _match_uci(board, uci)
        assert _gives_check_fast(board, move)
        assert snapshot(board) == before and board._un == 0


def test_mate_in_one_found() -> None:
    s = _searcher()
    gs = GameState.from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    res = s.search(gs, max_depth=4)
    assert res.uci == "a1a8"
    assert res.score > MATE_IN_MAX  # mate score band


def test_mate_in_two_found() -> None:
    """Pruning a quiet check here once delayed the forced mate by a move."""
    s = _searcher()
    gs = GameState.from_fen("k7/8/2K5/8/8/8/8/7R w - - 0 1")
    res = s.search(gs, max_depth=7)
    assert res.score == MATE - 3  # forced mate-in-2 under DEFAULT params
    assert res.uci in ("c6b6", "c6c7")
    buf = [0] * MAX_MOVES
    n = generate_legal(gs.board, buf)
    assert any(buf[i] == res.move for i in range(n))


def test_terminal_root_returns_no_move() -> None:
    s = _searcher()
    mated = GameState.from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert referee_terminal(mated) == ("black", "checkmate")
    res = s.search(mated)
    assert res.move == 0 and res.uci == "0000"
    assert s.choose_move(mated, 5000) == "0000"


def test_qsearch_no_standpat_in_check() -> None:
    s = _searcher()
    # side to move is checkmated on the spot
    gs = GameState.from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    s._begin(gs, 0, 0)
    v = s._qs(-INF, INF, 1)
    assert v == -MATE + 1
    # in check with legal evasions (no captures): qsearch must search them
    gs2 = GameState.from_fen("8/8/8/8/8/8/8/r3K2k w - - 0 1")
    s._begin(gs2, 0, 0)
    v2 = s._qs(-INF, INF, 1)
    assert -MATE_IN_MAX < v2 < MATE_IN_MAX
    assert s.info.nodes > 1


def test_null_move_never_enters_history_or_ply_budget() -> None:
    s = _searcher()
    gs = GameState.from_fen(KIWI)
    s._begin(gs, 0, 0)
    b = gs.board
    ply0 = b.absolute_ply()
    half0 = b.halfmove
    key0 = int(b.key)
    assert s.ss_piece[2] == s.ss_piece[3] == -1  # Piece zero is a white pawn.
    s._make_null(0)
    assert b.absolute_ply() == ply0  # official budget untouched
    assert b.side == 1
    # path floor bounds the repetition scan: the pre-null position is off-limits
    repeated, _ = s._rep_scan(1)
    assert not repeated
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
    s._begin(gs, 0, 0)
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


def test_pruning_and_late_move_researches() -> None:
    s = _searcher()
    gs = GameState.from_fen(KIWI)
    s.search(gs, max_depth=7)
    # At least one early exit and one quiet-move pruning condition should fire.
    assert s.stats["lmp"] + s.stats["futility"] + s.stats["see_quiet"] > 0
    assert s.stats["tt_cut"] + s.stats["nmp"] > 0
    assert s.stats["lmr"] > 0
    assert s.stats["lmr_research"] > 0


def test_nmp_verification_is_live_at_search_depths() -> None:
    s = _searcher()
    gs = GameState.from_fen("8/3k4/8/8/2p5/8/8/2K1N3 w - - 0 1")
    s.search(gs, max_depth=8)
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
    assert hist.counter_move((PAWN, 28)) == m
    assert hist.counter_move((-1, 0)) == 0
    s = hist.quiet_score(board, m & 63, (m >> 6) & 63, piece, (PAWN, 28), (-1, 0))
    assert s != 0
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
        res = s.search(gs, max_depth=8)
    finally:
        s._ab = orig
    assert armed  # the stop-inside-a-reduced-search scenario really ran
    assert res.aborted
    assert stopped_entries == 0


# Replay the same 40 plies at each table size to measure reuse across turns.
LONG_GAME = (
    "b1a3 d7d6 a3b1 c8e6 a2a3 a7a6 b2b3 f7f6 g2g3 c7c5 g1h3 e8d7 "
    "c1b2 d8a5 b2e5 d6e5 f2f3 b7b5 h3f2 g7g5 b1c3 d7d6 b3b4 d6c7 "
    "c3a4 e6d7 d1c1 c7c8 f2h3 e5e4 a1a2 e4f3 c1a1 e7e5 a1c3 a5b6 "
    "c3a1 a8a7 a1d4 h7h5"
).split()


def test_table_reuse_across_turns() -> None:
    for mib in (1, 8):
        s = _searcher(mib=mib)
        s.new_game()
        gs = GameState.from_fen(START)
        hits = 0
        for uci in LONG_GAME:
            res = s.search(gs, max_depth=4)
            buf = [0] * MAX_MOVES
            n = generate_legal(gs.board, buf)
            assert any(buf[i] == res.move for i in range(n)), (mib, uci)
            hits += s.info.tt_hits
            gs.apply_own_uci(uci)  # fixed line: same positions for every size
        assert hits > 0, mib


def test_book_answer_used_when_legal() -> None:
    s = _searcher()
    gs = GameState.from_fen(START)
    mv = s.choose_move(gs, 5_000, root_answer=lambda _s: "e2e4")
    assert mv == "e2e4"


def test_compact_book_answer_preserves_promotion_piece() -> None:
    state = GameState.from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    knight = _match_uci(state.board, "a7a8n")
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
