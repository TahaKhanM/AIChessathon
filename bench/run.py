"""Fixed-depth reference-search benchmark with per-sample provenance."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import chess
from engine.search import Searcher, simple_eval
from engine.state import GameState
from engine.tt import TranspositionTable

POSITIONS = {
    "opening": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "middlegame": "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "endgame": "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
}


def git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def source_digest() -> str:
    """Fingerprint the measured code even when the working tree is dirty."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    paths = sorted((root / "engine").rglob("*.py"))
    paths += [root / "engine/clock_b/horizon_table.json", Path(__file__).resolve()]
    for path in paths:
        data = path.read_bytes()
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


def measure(depth: int, repeats: int) -> dict:
    """Use a fresh searcher for each sample, excluding initialization time."""
    if not 1 <= depth <= 8 or not 1 <= repeats <= 100:
        raise ValueError("depth must be 1–8 and repeats must be 1–100")
    Searcher(tt=TranspositionTable(8), eval_fn=simple_eval).search(
        GameState.from_fen(POSITIONS["opening"]), max_depth=1
    )
    samples = []
    by_position = {}
    for name, fen in POSITIONS.items():
        legal = {m.uci() for m in chess.Board(fen).legal_moves}
        times = []
        reference = None
        for repeat in range(repeats):
            searcher = Searcher(tt=TranspositionTable(8), eval_fn=simple_eval)
            result = searcher.search(GameState.from_fen(fen), max_depth=depth)
            if result.aborted or result.depth != depth or result.uci not in legal:
                raise RuntimeError(f"{name}: incomplete or illegal reference result")
            signature = (result.uci, result.score, result.nodes, result.qnodes)
            if reference is not None and reference != signature:
                raise RuntimeError(f"{name}: repeated searches disagree")
            reference = signature
            times.append(result.elapsed_ms)
            samples.append(
                {
                    "position": name,
                    "fen": fen,
                    "repeat": repeat,
                    "depth": result.depth,
                    "move": result.uci,
                    "score": result.score,
                    "nodes": result.nodes,
                    "qnodes": result.qnodes,
                    "elapsed_ms": result.elapsed_ms,
                    "aborted": result.aborted,
                }
            )
        by_position[name] = {
            "median_ms": statistics.median(times),
            "min_ms": min(times),
            "max_ms": max(times),
            "nodes": result.nodes,
            "qnodes": result.qnodes,
        }
    status = git_value("status", "--porcelain")
    return {
        "schema_version": 2,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "revision": git_value("rev-parse", "HEAD"),
        "source_sha256": source_digest(),
        "dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "dependencies": {
            name: importlib.metadata.version(name) for name in ("numpy", "numba", "chess")
        },
        "configuration": {
            "backend": "python",
            "evaluator": "classical",
            "tt_mib": 8,
            "depth": depth,
            "repeats": repeats,
            "initialization_included": False,
        },
        "summary": {
            "samples": len(samples),
            "by_position": by_position,
        },
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.depth <= 8 or not 1 <= args.repeats <= 100:
        parser.error("depth must be 1–8 and repeats must be 1–100")
    report = json.dumps(measure(args.depth, args.repeats), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
