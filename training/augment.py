"""Transform positions and moves while keeping labels and split groups aligned."""

from __future__ import annotations

import hashlib

import chess

from training.features import canonical_board_key


def colour_swap(board: chess.Board) -> chess.Board:
    """Exact colour-exchange symmetry (always legal)."""
    return board.mirror()


def mirror_files(board: chess.Board, *, force: bool = False) -> chess.Board | None:
    """Skip positions with castling rights or en passant unless forced."""
    if not force and (board.castling_rights or board.ep_square is not None):
        return None
    mirrored = board.transform(chess.flip_horizontal)
    return mirrored if mirrored.is_valid() else None


def _map_observation(obs: dict, transform: str) -> dict:
    mapped = dict(obs)
    if transform == "colour_swap":
        # Renaming a fixed-colour perspective already preserves its score.
        perspective = obs["perspective"]
        mapped["perspective"] = {"white": "black", "black": "white"}.get(perspective, perspective)
    if obs.get("parent_record_id"):
        mapped["parent_record_id"] = f"{obs['parent_record_id']}#{transform}"
    if obs.get("action_uci"):
        move = chess.Move.from_uci(obs["action_uci"])
        if move:
            flip = 56 if transform == "colour_swap" else 7
            mapped["action_uci"] = chess.Move(
                move.from_square ^ flip, move.to_square ^ flip, move.promotion, move.drop
            ).uci()
    return mapped


def augment_record(rec: dict, board: chess.Board, transform: str) -> dict | None:
    """Return a derived record or None if the transform is unsafe."""
    if transform == "colour_swap":
        nb = colour_swap(board)
    elif transform == "mirror_files":
        nb = mirror_files(board)
        if nb is None:
            return None
    else:
        raise ValueError(transform)

    position = {**rec["position"], "fen4": canonical_board_key(nb)}
    if position.get("absolute_ply") is not None and transform == "colour_swap":
        position["absolute_ply"] ^= 1
    src = dict(rec["source"])
    chain = list(src.get("derivation_chain", []))
    chain.append(
        {
            "op": transform,
            "parent_record_id": rec["record_id"],
            "parent_fen4": rec["position"]["fen4"],
        }
    )
    src["derivation_chain"] = chain
    src["original_position_id"] = rec["source"]["original_position_id"] + f"#{transform}"
    return {
        **rec,
        "record_id": f"{rec['record_id']}#{transform}",
        "position": position,
        "source": src,
        "observations": [_map_observation(o, transform) for o in rec["observations"]],
    }


def augmented_id(rec: dict, transform: str) -> str:
    return hashlib.sha256(f"{rec['record_id']}|{transform}".encode()).hexdigest()[:16]
