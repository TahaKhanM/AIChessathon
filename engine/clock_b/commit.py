"""Choose a committed principal variation or the pre-search legal fallback.

An aborted or partial iteration cannot replace a completed result. This
adapter guard complements the searcher's transactional commit protocol."""

from __future__ import annotations

from engine.board import move_to_uci


def committed_move(result, fallback: int) -> int:
    """Prefer the last completed line over any in-progress candidate."""
    if result is None:
        return int(fallback)
    pv = getattr(result, "pv", None)
    return int(pv[0] if pv else getattr(result, "move", 0) or fallback)


def committed_uci(result, fallback: int) -> str:
    move = committed_move(result, fallback)
    return move_to_uci(move) if move else "0000"
