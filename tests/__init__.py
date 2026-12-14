"""Shared python-chess reference for the competition's adjudication order."""

import chess


def reference_outcome(pc: chess.Board) -> tuple[str, str] | None:
    finish = pc.outcome()
    if finish is not None:
        winner = "draw" if finish.winner is None else ("white" if finish.winner else "black")
        return winner, finish.termination.name.lower()
    if pc.is_repetition(3):
        return "draw", "threefold_repetition"
    if pc.is_fifty_moves():
        return "draw", "fifty_moves"
    if pc.ply() >= 600:
        return "draw", "ply_cap"
    return None
