"""Transposition table packing, identity, score reuse and replacement."""

from __future__ import annotations

import random


from engine.tt import (
    BOUND_EXACT,
    BOUND_LOWER,
    BOUND_UPPER,
    CLUSTER,
    MATE,
    MATE_IN_MAX,
    Probe,
    StrictTable,
    SWEEP_MIB,
    TranspositionTable,
    ValueContext,
    score_from_tt,
    score_to_tt,
)


def ctx(
    halfmove=0,
    horizon=600,
    model=0,
    util=0,
    rep=1,
    unknown=False,
) -> ValueContext:
    return ValueContext(halfmove, horizon, model, util, rep, unknown)


def test_default_size_is_128mib() -> None:
    tt = TranspositionTable()
    assert tt.bytes == (128 << 20)
    assert tt.n_clusters == (128 << 20) // (CLUSTER * 16)
    assert tt.clusters.shape == (tt.n_clusters, CLUSTER, 2)
    assert tt.clusters.dtype.itemsize == 8


def test_sweep_capacities() -> None:
    for mib in SWEEP_MIB:
        tt = TranspositionTable(mib=mib)
        assert tt.bytes == mib << 20
        assert tt.n_clusters & (tt.n_clusters - 1) == 0  # power of two


def test_store_probe_roundtrip() -> None:
    tt = TranspositionTable(mib=1)
    c = ctx()
    tt.store(0xDEADBEEFCAFEF00D, 0x1234, 137, 42, 8, BOUND_EXACT, c, ply=0)
    pr = tt.probe(0xDEADBEEFCAFEF00D, 0, c)
    assert pr.hit
    assert pr.move16 == 0x1234
    assert pr.score == 137
    assert pr.raw_eval == 42
    assert pr.depth == 8
    assert pr.bound == BOUND_EXACT
    assert pr.cutoff_ok


def test_mate_ply_normalization_every_depth() -> None:
    """A forced mate stays the same distance away at any probing ply."""
    tt = TranspositionTable(mib=1)
    c = ctx()
    key = 0x0123456789ABCDEF  # gitleaks:allow -- deterministic position-key fixture
    for ply in range(200):
        for k in range(1, 64):
            for sign in (-1, 1):
                score = sign * (MATE - ply - k)
                tt.store(key, 0x111, score, 0, 10, BOUND_EXACT, c, ply)
                for q in (0, ply, ply + 3, 150):
                    probe = tt.probe(key, q, c)
                    assert probe.hit and probe.score == sign * (MATE - k - q)


def test_score_codec_unit() -> None:
    for ply in range(0, 64):
        for s in (-MATE + ply, -500, -1, 0, 1, 500, MATE - ply - 1):
            stored = score_to_tt(s, ply)
            assert score_from_tt(stored, ply) == s
        for sign in (-1, 1):
            mate, ordinary = sign * MATE_IN_MAX, sign * (MATE_IN_MAX - 1)
            assert score_to_tt(mate, ply) == mate + sign * ply
            assert score_from_tt(mate, ply) == mate - sign * ply
            assert score_to_tt(ordinary, ply) == score_from_tt(ordinary, ply) == ordinary


def test_value_context_gates_score_not_hint() -> None:
    """A stored score is not reusable under a mismatched value context, but
    the legal move hint still is."""
    tt = TranspositionTable(mib=1)
    key = 0xAAAA5555FFFF0000
    tt.store(key, 0x2222, 300, 50, 12, BOUND_LOWER, ctx(halfmove=10), ply=0)
    # high current halfmove -> score gated off, hint survives
    pr = tt.probe(key, 0, ctx(halfmove=95))
    assert pr.hit and not pr.cutoff_ok
    assert pr.move16 == 0x2222
    # entry stored at high halfmove is not reusable low either
    tt2 = TranspositionTable(mib=1)
    tt2.store(key, 0x2222, 300, 50, 12, BOUND_LOWER, ctx(halfmove=95), ply=0)
    pr = tt2.probe(key, 0, ctx(halfmove=10))
    assert pr.hit and not pr.cutoff_ok and pr.move16 == 0x2222


def test_horizon_gating_near_cap() -> None:
    tt = TranspositionTable(mib=1)
    key = 0x1111222233334444
    # Both positions are far from the ply cap.
    tt.store(key, 1, 200, 0, 10, BOUND_LOWER, ctx(horizon=600), ply=0)
    assert tt.probe(key, 0, ctx(horizon=590)).cutoff_ok
    # stored near the cap: only same-band reuse cuts off
    tt2 = TranspositionTable(mib=1)
    tt2.store(key, 1, 200, 0, 10, BOUND_LOWER, ctx(horizon=30), ply=0)
    assert not tt2.probe(key, 0, ctx(horizon=600)).cutoff_ok
    assert tt2.probe(key, 0, ctx(horizon=31)).cutoff_ok
    assert not tt2.probe(key, 0, ctx(horizon=10)).cutoff_ok


def test_repetition_context_gating() -> None:
    tt = TranspositionTable(mib=1)
    key = 0x99990000EEEE1111
    tt.store(key, 7, 150, 0, 9, BOUND_EXACT, ctx(rep=1), ply=0)
    assert tt.probe(key, 0, ctx(rep=1)).cutoff_ok
    assert not tt.probe(key, 0, ctx(rep=2)).cutoff_ok
    assert not tt.probe(key, 0, ctx(rep=1, unknown=True)).cutoff_ok


def test_model_utility_identity() -> None:
    tt = TranspositionTable(mib=1)
    key = 0x77778888CCCCDDDD
    tt.store(key, 5, 120, 33, 7, BOUND_EXACT, ctx(model=3, util=1), ply=0)
    assert tt.probe(key, 0, ctx(model=3, util=1)).cutoff_ok
    assert tt.probe(key, 0, ctx(model=3, util=1)).eval_ok
    wrong_model = tt.probe(key, 0, ctx(model=4, util=1))
    assert not wrong_model.cutoff_ok and not wrong_model.eval_ok
    # move hint survives a model change
    assert wrong_model.move16 == 5


def test_upper_bound_score_roundtrip() -> None:
    tt = TranspositionTable(mib=1)
    key = 0x12340000ABCD0000
    c = ctx()
    tt.store(key, 9, -40, -30, 6, BOUND_UPPER, c, ply=0)
    pr = tt.probe(key, 0, c)
    assert pr.hit and pr.bound == BOUND_UPPER and pr.score == -40


SAME_KEY = 0xA5A5C3C30F0F5A5A


def test_replacement_for_the_same_position():
    # Exact scores get two extra plies. Each generation costs the incumbent
    # four plies. On a tie, the deeper entry wins.
    cases = [
        # old bound, age, new bound, new depth, replace an entry at depth 12?
        (BOUND_EXACT, 0, BOUND_UPPER, 4, False),
        (BOUND_EXACT, 0, BOUND_LOWER, 9, False),
        (BOUND_EXACT, 0, BOUND_UPPER, 11, False),
        (BOUND_EXACT, 0, BOUND_EXACT, 10, False),
        (BOUND_EXACT, 0, BOUND_EXACT, 14, True),
        (BOUND_EXACT, 0, BOUND_LOWER, 13, False),
        (BOUND_EXACT, 0, BOUND_LOWER, 14, True),
        (BOUND_UPPER, 0, BOUND_EXACT, 12, True),
        (BOUND_LOWER, 0, BOUND_EXACT, 11, True),
        (BOUND_LOWER, 0, BOUND_EXACT, 10, False),
        (BOUND_LOWER, 0, BOUND_LOWER, 10, False),
        (BOUND_LOWER, 1, BOUND_LOWER, 7, False),
        (BOUND_LOWER, 1, BOUND_LOWER, 9, True),
        (BOUND_EXACT, 3, BOUND_EXACT, 1, True),
    ]
    for old, age, new, depth, replace in cases:
        tt = TranspositionTable(mib=1)
        tt.store(SAME_KEY, 1, 50, 0, 12, old, ctx(), ply=0)
        for _ in range(age):
            tt.new_search()
        tt.store(SAME_KEY, 2, 60, 0, depth, new, ctx(), ply=0)
        probe = tt.probe(SAME_KEY, 0, ctx())
        expected = (depth, new, 60, 2) if replace else (12, old, 50, 1)
        assert (probe.depth, probe.bound, probe.score, probe.move16) == expected, (
            old,
            age,
            new,
            depth,
        )


def test_same_key_hint_inherited_when_moveless() -> None:
    """A score-only store inherits the incumbent's move hint."""
    tt = TranspositionTable(mib=1)
    c = ctx()
    tt.store(SAME_KEY, 0x123, 50, 0, 5, BOUND_LOWER, c, ply=0)
    tt.store(SAME_KEY, 0, 60, 0, 9, BOUND_EXACT, c, ply=0)
    pr = tt.probe(SAME_KEY, 0, c)
    assert (pr.move16, pr.bound) == (0x123, BOUND_EXACT)


def test_age_replacement() -> None:
    tt = TranspositionTable(mib=1)
    c = ctx()
    keys = [0x1000000000000000 + i for i in range(40)]
    for k in keys:
        tt.store(k, 1, 50, 0, 6, BOUND_EXACT, c, ply=0)
    tt.new_search()
    for k in keys:
        tt.store(k, 2, 60, 0, 6, BOUND_EXACT, c, ply=0)
    assert all(tt.probe(k, 0, c).score == 60 for k in keys)


def test_strict_table_identity() -> None:
    """Strict audit: complete identity required; counterfactuals miss."""
    st = StrictTable()
    hist_a = (111, 222, 333)
    hist_b = (111, 999, 333)
    ident_a = StrictTable.identity(42, 10, 600, 1, 0, False, hist_a, 1)
    st.store(ident_a, 5, 100, 40, 8, BOUND_EXACT)
    assert st.probe(ident_a) == (5, 100, 40, 8, BOUND_EXACT)
    # any identity component change -> miss
    assert st.probe(StrictTable.identity(42, 10, 600, 1, 0, False, hist_b, 1)) is None
    assert st.probe(StrictTable.identity(42, 11, 600, 1, 0, False, hist_a, 1)) is None
    assert st.probe(StrictTable.identity(42, 10, 599, 1, 0, False, hist_a, 1)) is None
    assert st.probe(StrictTable.identity(42, 10, 600, 2, 0, False, hist_a, 1)) is None
    assert st.probe(StrictTable.identity(42, 10, 600, 1, 0, True, hist_a, 1)) is None


def test_production_vs_strict_audit() -> None:
    """Even a heuristic cutoff must return the score for the correct position."""
    tt = TranspositionTable(mib=1)
    st = StrictTable()
    rng = random.Random(7)
    keys = [rng.getrandbits(64) for _ in range(200)]
    hist = tuple(keys[:20])
    stored = {}
    for i, k in enumerate(keys):
        half = i % 97
        horizon = 600 - (i % 50)
        rep = 1 + (i % 4)
        unk = bool(i & 1)
        c = ctx(halfmove=half, horizon=horizon, rep=rep, unknown=unk)
        tt.store(k, i & 0x7FFF, i % 500 - 250, i % 300 - 150, 5, BOUND_EXACT, c, 0)
        ident = StrictTable.identity(k, half, horizon, 0, 0, unk, hist, rep)
        st.store(ident, i & 0x7FFF, i % 500 - 250, i % 300 - 150, 5, BOUND_EXACT)
        stored[k] = (half, horizon, rep, unk)
    prod_cutoff_confirmed = 0
    prod_hint_only = 0
    strict_confirmed = 0
    strict_evicted = 0
    for i, k in enumerate(keys):
        half, horizon, rep, unk = stored[k]
        for h2, hz2, r2, u2 in (
            (half, horizon, rep, unk),  # identical context
            ((half + 31) % 97, horizon, rep, unk),  # counterfactual halfmove
            (half, horizon, (rep % 4) + 1, unk),  # counterfactual rep
        ):
            c = ctx(halfmove=h2, horizon=hz2, rep=r2, unknown=u2)
            pr = tt.probe(k, 0, c)
            ident = StrictTable.identity(k, h2, hz2, 0, 0, u2, hist, r2)
            strict_hit = st.probe(ident) is not None
            if strict_hit:
                strict_confirmed += 1
                if not pr.hit:
                    strict_evicted += 1  # same-cluster eviction: legal miss
            if pr.hit and not pr.cutoff_ok:
                prod_hint_only += 1
            if pr.cutoff_ok:
                if strict_hit:
                    prod_cutoff_confirmed += 1
                assert pr.score == i % 500 - 250  # same-position score
    assert strict_confirmed > 0
    assert strict_evicted <= strict_confirmed // 20  # evictions are rare
    assert prod_cutoff_confirmed > 0
    assert prod_hint_only > 0  # the gates actually fire


def test_no_bogus_entry_after_clear() -> None:
    tt = TranspositionTable(mib=1)
    for i in range(300):
        tt.store(i * 0x9E3779B97F4A7C15, i, i - 150, i, 4, BOUND_EXACT, ctx(), 0)
    tt.clear()
    p = Probe()
    for i in range(300):
        tt.probe_into(p, i * 0x9E3779B97F4A7C15, 0, ctx())
        assert not p.hit


def test_hashfull_grows() -> None:
    tt = TranspositionTable(mib=1)
    for i in range(2000):
        tt.store(
            i * 0x1234567 + 0xABCDEF0000000000,
            i & 0x7FFF,
            i % 400 - 200,
            i % 200 - 100,
            6,
            BOUND_EXACT,
            ctx(),
            0,
        )
    assert tt.hashfull() > 0
