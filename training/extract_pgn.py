"""Extract outcome labels and parent links from PGN main lines."""

from __future__ import annotations

import hashlib
import io
import os
from itertools import chain

import chess
import chess.pgn

from training.features import canonical_board_key
from training.records import (
    make_observation,
    make_position,
    make_record,
    make_source,
)

DECODER_REVISION = "training.extract_pgn@2/python-chess-1.11.2"

_OUTCOME_U = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
_OUTCOME_WDL = {"1-0": [1.0, 0.0, 0.0], "0-1": [0.0, 0.0, 1.0], "1/2-1/2": [0.0, 1.0, 0.0]}


def _game_id(game: chess.pgn.Game, fallback: str) -> str:
    h = game.headers
    base = (
        f"{h.get('Event', '?')}|{h.get('Date', '?')}|{h.get('Round', '?')}"
        f"|{h.get('White', '?')}-vs-{h.get('Black', '?')}"
    )
    if all(
        h.get(key, "?") in ("?", "????.??.??")
        for key in ("Event", "Date", "Round", "White", "Black")
    ):
        return fallback
    return base


def extract_pgn_bytes(
    data: bytes,
    *,
    corpus: str,
    object_sha256: str | None = None,
    max_games: int | None = None,
    max_plies: int | None = None,
) -> list[dict]:
    """Parse all games in a PGN byte string into records."""
    if object_sha256 is None:
        object_sha256 = hashlib.sha256(data).hexdigest()
    records: list[dict] = []
    stream = io.StringIO(data.decode("utf-8", errors="replace"))
    n_games = 0
    game_ids = set()
    while max_games is None or n_games < max_games:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        n_games += 1
        fallback = f"{corpus}:{object_sha256[:12]}:game-{n_games}"
        gid = _game_id(game, fallback)
        if gid in game_ids:
            gid = fallback
        game_ids.add(gid)
        vraw = game.headers.get("Variant", "Standard")
        vlow = vraw.lower()
        if vlow in ("standard", "normal", "chess", "", "from position"):
            variant = "standard"
        elif "960" in vlow or vlow in ("fischerandom", "frc", "freestyle"):
            variant = "chess960"
        else:
            raise ValueError(
                f"{gid}: Variant={vraw!r} is unsupported — refusing to "
                "parse a non-standard game as orthodox"
            )
        try:
            board = game.board()
        except ValueError as exc:
            raise ValueError(f"{gid}: cannot build start board (Variant={vraw!r}): {exc}") from exc
        # python-chess recognises Chess960 castling even without a Variant tag.
        if variant == "standard" and board.has_chess960_castling_rights():
            raise ValueError(f"{gid}: Chess960 castling rights in a standard game")
        if not board.is_valid():
            raise ValueError(f"{gid}: invalid starting position")
        if game.errors:
            raise ValueError(f"{gid}: incomplete PGN main line: {game.errors[0]}")
        start_fen = board.fen()
        result = game.headers.get("Result", "*")
        if result != "*" and result not in _OUTCOME_U:
            raise ValueError(f"{gid}: unknown result {result!r}")
        termination = game.headers.get("Termination")
        lineage = f"{corpus}:start:{hashlib.sha256(start_fen.encode()).hexdigest()[:12]}"

        unknown_prefix = board.ply() != 0
        known = ["halfmove_clock", "fullmove_number"]
        if not unknown_prefix:
            known.append("history")
        prev_record_id: str | None = None
        for ply, move in enumerate(chain([None], game.mainline_moves())):
            if max_plies is not None and ply > max_plies:
                break
            if move is not None:
                board.push(move)
            rec_id = f"{gid}#ply{ply}"
            obs = make_observation(
                kind="game_outcome",
                perspective="white",
                score_kind="outcome",
                bound_kind="none",
                context_known=True,
                expected_score=_OUTCOME_U.get(result),
                wdl=_OUTCOME_WDL[result].copy() if result != "*" else None,
                termination=termination,
                interrupted=result == "*",
                right_censored=result == "*",
                parent_record_id=prev_record_id,
                action_uci=move.uci() if move is not None else None,
            )
            rec = make_record(
                record_id=rec_id,
                position=make_position(
                    fen4=canonical_board_key(board),
                    variant=variant,
                    halfmove_clock=board.halfmove_clock,
                    fullmove_number=board.fullmove_number,
                    absolute_ply=board.ply(),
                    history_complete=not unknown_prefix,
                    unknown_prefix=unknown_prefix,
                    known_fields=known.copy(),
                ),
                source=make_source(
                    corpus=corpus,
                    object_sha256=object_sha256,
                    decoder_revision=DECODER_REVISION,
                    lineage_family=lineage,
                    original_position_id=rec_id,
                    original_game_id=gid,
                    derivation_chain=[{"op": "pgn_start", "fen": start_fen}],
                    split_group=gid,
                ),
                observations=[obs],
                legal_actions_enumerated=False,
            )
            records.append(rec)
            prev_record_id = rec_id
    return records


def extract_pgn_file(path: str, *, corpus: str | None = None, **kw) -> list[dict]:
    with open(path, "rb") as fh:
        data = fh.read()
    return extract_pgn_bytes(
        data,
        corpus=corpus or os.path.splitext(os.path.basename(path))[0],
        **kw,
    )
