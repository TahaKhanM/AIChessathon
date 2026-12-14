"""Compile recursive search in one process and load its cache in another.

Recursive calls with mixed literal and int64 arguments used to create
multiple specializations. A fresh process could not resolve their mutual
references and crashed on its first search. Exercise both evaluators,
deadline and node-limit cancellation, and check the signature count.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]

_CHILD_SRC = textwrap.dedent(
    """
    import faulthandler, json, sys, time
    faulthandler.enable()
    sys.path.insert(0, {repo!r})
    from engine.evaluate import EvalWeights
    from engine.kernels import search_nb as SN
    from engine.kernels.driver import CompiledSearcher
    from engine.search import MATE
    from engine.state import GameState
    from engine.tt import TranspositionTable

    START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    KIWI = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    ABORT = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
    far = lambda: time.monotonic_ns() + 10**12

    out = {{"nsig": None, "searches": []}}
    for kind in (0, 1):
        w = EvalWeights.random(1234) if kind else None
        s = CompiledSearcher(tt=TranspositionTable(mib=4), check_mask=15,
                             weights=w, eval_kind=kind)
        assert s.choose_move(GameState.from_fen(START), 0, root_answer=lambda _: "e2e4") == "e2e4"
        for fen, d in ((START, 1), (START, 3), (KIWI, 3)):
            r = s.search(GameState.from_fen(fen), hard_ns=far(), max_depth=d)
            out["searches"].append(
                {{"kind": kind, "d": d, "move": int(r.move),
                  "score": int(r.score), "nodes": int(r.nodes),
                  "aborted": bool(r.aborted)}})
        # node-limited abort: unwinds the recursive stack mid-search
        r = s.search(GameState.from_fen(ABORT), hard_ns=far(),
                     max_depth=12, node_limit=251)
        out["searches"].append(
            {{"kind": kind, "abort": True, "aborted": bool(r.aborted),
              "move": int(r.move), "nodes": int(r.nodes)}})
        # A spent budget must never become the kernel's unlimited sentinel.
        r = s.search(GameState.from_fen(START), hard_ns=1, max_depth=2)
        assert r.aborted and r.fallback_used and r.move and r.depth == r.nodes == s.nodes == 0
        mated = "K7/1q6/2k5/8/8/8/8/8 w - - 1 301"
        r = s.search(GameState.from_fen(mated), max_depth=1)
        assert not r.aborted and not r.move and r.score == -MATE and r.nodes == 0
    out["nsig"] = len(SN.n_search.signatures)
    print("CHILD-RESULT " + json.dumps(out), flush=True)
    """
)


def _run_child(cache_dir: Path) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["NUMBA_CACHE_DIR"] = str(cache_dir)
    env["PYTHONUNBUFFERED"] = "1"
    return subprocess.run(
        [sys.executable, "-c", _CHILD_SRC.format(repo=str(_REPO))],
        cwd=str(_REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )


def _child_payload(proc: subprocess.CompletedProcess) -> dict:
    for line in proc.stdout.splitlines():
        if line.startswith("CHILD-RESULT "):
            return json.loads(line[len("CHILD-RESULT ") :])
    return {}


@pytest.fixture(scope="module")
def warm_cache(tmp_path_factory) -> Path:
    """Child A: populate a fresh numba cache by compiling + searching."""
    cache = tmp_path_factory.mktemp("nbcache")
    proc = _run_child(cache)
    assert proc.returncode == 0, (
        "fresh-compile child crashed (not the cache-load bug — worse):\n" + proc.stderr[-3000:]
    )
    payload = _child_payload(proc)
    assert payload.get("searches"), "child produced no search results"
    return cache


def test_cache_load_search_does_not_segfault(warm_cache: Path) -> None:
    """Child B: load the compiled kernels from cache and search."""
    proc = _run_child(warm_cache)
    assert proc.returncode == 0, (
        f"cache-load child exited rc={proc.returncode} "
        "(SIGSEGV on cache load — the n_search recursion/cache bug):\n"
        + proc.stdout[-1500:]
        + "\n--- stderr ---\n"
        + proc.stderr[-3000:]
    )
    payload = _child_payload(proc)
    kinds = {s.get("kind") for s in payload["searches"]}
    assert kinds == {0, 1}, "must exercise eval_kind 0 and 1 from cache"
    for sample in payload["searches"]:
        assert sample["move"] and sample["nodes"] > 0
        assert sample["aborted"] == sample.get("abort", False)


def test_n_search_single_specialization(warm_cache: Path) -> None:
    """The mechanism invariant: one compiled n_search signature, so every
    recursive edge is intra-module and cache-safe."""
    proc = _run_child(warm_cache)
    if proc.returncode != 0:
        pytest.skip("cache-load child crashed (covered by the load test)")
    payload = _child_payload(proc)
    assert payload["nsig"] == 1, (
        f"n_search compiled {payload['nsig']} specialisations — "
        "cross-specialisation recursion is what breaks the numba cache"
    )
