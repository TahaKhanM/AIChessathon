"""Packed transposition table with four 16-byte entries per cache line.

A matching Zobrist tag provides a move hint. Raw evaluations also require
matching model and utility versions. A cutoff needs compatible repetition
history and room before the draw limits. StrictTable keeps the exact history
for comparisons against these heuristics.

word0 ``[0:32)`` key tag  ``[32:47)`` move15  ``[47:55)`` depth8
      ``[55:57)`` bound2  ``[57:63)`` age6
word1 ``[0:16)`` score16  ``[16:32)`` eval16  ``[32:39)`` halfmove7
      ``[39:44)`` horizon-band5  ``[44:52)`` model8  ``[52:56)`` util4
      ``[56:58)`` rep-band2  ``[58]`` unknown-prefix1  ``[60:64)`` tag echo
"""

from __future__ import annotations

import numpy as np

MATE = 30000
INF = 32000
# Mate-in-N scores occupy [MATE_IN_MAX, MATE); static evaluations stay below it.
MATE_IN_MAX = MATE - 2048

BOUND_EMPTY, BOUND_UPPER, BOUND_LOWER, BOUND_EXACT = 0, 1, 2, 3

CLUSTER = 4
DEFAULT_MIB = 128
SWEEP_MIB = (64, 128, 256, 512)

RULE50_CUTOFF_MAX = 90
HORIZON_SLACK = 96
HORIZON_BAND = 20

AGE_MASK = 63
MASK64 = 0xFFFFFFFFFFFFFFFF


def _s64(x: int) -> int:
    """Preserve all 64 bits when assigning an unsigned word to an int64 array."""
    return x - 0x10000000000000000 if x >> 63 else x


def score_to_tt(score: int, ply: int, mate_min: int = MATE_IN_MAX) -> int:
    """Normalize a mate score to "plies to mate from this node" on store."""
    if score >= mate_min:
        return score + ply
    if score <= -mate_min:
        return score - ply
    return score


def score_from_tt(score: int, ply: int, mate_min: int = MATE_IN_MAX) -> int:
    """Denormalize a stored mate score to "plies to mate from root" on load."""
    if score >= mate_min:
        return score - ply
    if score <= -mate_min:
        return score + ply
    return score


def horizon_band(remaining_horizon: int) -> int:
    b = remaining_horizon // HORIZON_BAND
    return 31 if b > 31 else b


def rep_band(count: int) -> int:
    return count if count < 3 else 3


class Probe:
    """Result of a TT probe. ``score``/``cutoff_ok`` are only meaningful on hit."""

    __slots__ = (
        "hit",
        "move16",
        "score",
        "raw_eval",
        "depth",
        "bound",
        "cutoff_ok",
        "eval_ok",
        "slot",
    )

    def __init__(self) -> None:
        self.hit = False
        self.move16 = 0
        self.score = 0
        self.raw_eval = -INF
        self.depth = 0
        self.bound = BOUND_EMPTY
        self.cutoff_ok = False
        self.eval_ok = False
        self.slot = -1

    def __repr__(self) -> str:
        return (
            f"Probe(hit={self.hit}, move16={self.move16}, score={self.score}, "
            f"eval={self.raw_eval}, depth={self.depth}, bound={self.bound}, "
            f"cutoff_ok={self.cutoff_ok})"
        )


class ValueContext:
    """The non-geometric identity a stored score was produced under."""

    __slots__ = ("halfmove", "horizon", "model", "util", "rep", "unknown")

    def __init__(
        self,
        halfmove: int,
        remaining_horizon: int,
        model_version: int,
        utility_version: int,
        rep_count: int,
        unknown_prefix: bool,
    ) -> None:
        self.halfmove = halfmove
        self.horizon = remaining_horizon
        self.model = model_version
        self.util = utility_version
        self.rep = rep_count
        self.unknown = unknown_prefix

    def score_cutoff_ok(
        self,
        e_halfmove: int,
        e_horizon: int,
        e_depth: int,
        e_model: int,
        e_util: int,
        e_rep: int,
        e_unknown: int,
    ) -> bool:
        """Check whether a cached score can cut off this search."""
        if e_model != (self.model & 0xFF) or e_util != (self.util & 0xF):
            return False
        if e_unknown != (1 if self.unknown else 0):
            return False
        if e_rep != rep_band(self.rep):
            return False
        if self.halfmove >= RULE50_CUTOFF_MAX or e_halfmove >= RULE50_CUTOFF_MAX:
            return False
        # Near the ply cap, require matching horizon bands.
        stored_safe = e_horizon * HORIZON_BAND > e_depth + HORIZON_SLACK
        current_safe = self.horizon > e_depth + HORIZON_SLACK
        return (stored_safe and current_safe) or horizon_band(self.horizon) == e_horizon


def _pack(
    key: int,
    move16: int,
    score: int,
    raw_eval: int,
    depth: int,
    bound: int,
    age: int,
    ctx: ValueContext,
) -> tuple[int, int]:
    w0 = (key >> 32) & 0xFFFFFFFF
    w0 |= (move16 & 0x7FFF) << 32
    w0 |= (depth & 0xFF) << 47
    w0 |= (bound & 3) << 55
    w0 |= (age & AGE_MASK) << 57
    w1 = score & 0xFFFF
    w1 |= (raw_eval & 0xFFFF) << 16
    w1 |= (min(ctx.halfmove, 127) & 0x7F) << 32
    w1 |= (horizon_band(ctx.horizon) & 0x1F) << 39
    w1 |= (ctx.model & 0xFF) << 44
    w1 |= (ctx.util & 0xF) << 52
    w1 |= (rep_band(ctx.rep) & 3) << 56
    if ctx.unknown:
        w1 |= 1 << 58
    # The tag echo rejects mismatched payloads when the high key bits differ.
    w1 |= (key >> 60) << 60
    return w0, w1


def _unpack(w0: int, w1: int) -> tuple[int, int, int, int, int, int]:
    """Return (move16, score, raw_eval, depth, bound, age)."""
    move16 = (w0 >> 32) & 0x7FFF
    depth = (w0 >> 47) & 0xFF
    bound = (w0 >> 55) & 3
    age = (w0 >> 57) & AGE_MASK
    score = w1 & 0xFFFF
    if score >= 0x8000:
        score -= 0x10000
    raw_eval = (w1 >> 16) & 0xFFFF
    if raw_eval >= 0x8000:
        raw_eval -= 0x10000
    return move16, score, raw_eval, depth, bound, age


def _unpack_ctx(w1: int) -> tuple[int, int, int, int, int, int]:
    """Return (halfmove, horizon_band, model, util, rep_band, unknown)."""
    return (
        (w1 >> 32) & 0x7F,
        (w1 >> 39) & 0x1F,
        (w1 >> 44) & 0xFF,
        (w1 >> 52) & 0xF,
        (w1 >> 56) & 3,
        (w1 >> 58) & 1,
    )


class TranspositionTable:
    """Clustered packed TT, ``mib`` mebibytes, 4 entries per 64-byte cluster."""

    def __init__(self, mib: int = DEFAULT_MIB) -> None:
        total_bytes = mib << 20
        n_clusters = max(1, total_bytes // (CLUSTER * 16))
        # power-of-two cluster count for mask indexing
        p = 1
        while p * 2 <= n_clusters:
            p <<= 1
        self.clusters = np.zeros((p, CLUSTER, 2), dtype=np.int64)
        self.n_clusters = p
        self.mask = p - 1
        self.age = 0
        self.writes = 0
        self.replaces = 0

    @property
    def bytes(self) -> int:
        return int(self.clusters.nbytes)

    def clear(self) -> None:
        self.clusters.fill(0)
        self.age = 0
        self.writes = 0
        self.replaces = 0

    def new_search(self) -> None:
        self.age = (self.age + 1) & AGE_MASK

    def probe_into(self, out: Probe, key: int, ply: int, ctx: ValueContext | None = None) -> Probe:
        """Fill ``out`` with the probe result (no allocation in the hot loop)."""
        out.hit = False
        out.score = 0
        out.move16 = 0
        out.raw_eval = -INF
        out.depth = 0
        out.bound = BOUND_EMPTY
        out.cutoff_ok = False
        out.eval_ok = False
        out.slot = -1
        key &= MASK64
        idx = key & self.mask
        tag = (key >> 32) & 0xFFFFFFFF
        tag_hi = (key >> 60) & 0xF
        cluster = self.clusters[idx]
        for slot in range(CLUSTER):
            w0 = int(cluster[slot, 0]) & MASK64
            if (w0 & 0xFFFFFFFF) != tag or ((w0 >> 55) & 3) == BOUND_EMPTY:
                continue
            w1 = int(cluster[slot, 1]) & MASK64
            if ((w1 >> 60) & 0xF) != tag_hi:
                continue  # torn or colliding pair
            move16, score, raw_eval, depth, bound, age = _unpack(w0, w1)
            score = score_from_tt(score, ply)
            out.hit = True
            out.move16 = move16
            out.score = score
            out.raw_eval = raw_eval
            out.depth = depth
            out.bound = bound
            out.slot = idx * CLUSTER + slot
            if ctx is not None:
                e_half, e_hband, e_model, e_util, e_rep, e_unk = _unpack_ctx(w1)
                out.cutoff_ok = ctx.score_cutoff_ok(
                    e_half, e_hband, depth, e_model, e_util, e_rep, e_unk
                )
                # The raw evaluation is independent of the draw counters.
                out.eval_ok = e_model == (ctx.model & 0xFF) and e_util == (ctx.util & 0xF)
            return out
        return out

    def probe(self, key: int, ply: int, ctx: ValueContext | None = None) -> Probe:
        """Allocating probe for tools/tests; hot loop uses :meth:`probe_into`."""
        return self.probe_into(Probe(), key, ply, ctx)

    def store(
        self,
        key: int,
        move16: int,
        score: int,
        raw_eval: int,
        depth: int,
        bound: int,
        ctx: ValueContext,
        ply: int,
    ) -> None:
        """Store the uncorrected static evaluation and a ply-normalized score."""
        score = score_to_tt(score, ply)
        if score > 32767:
            score = 32767
        elif score < -32768:
            score = -32768
        if raw_eval > 32767:
            raw_eval = 32767
        elif raw_eval < -32768:
            raw_eval = -32768
        depth = min(255, max(0, depth))
        key &= MASK64
        idx = key & self.mask
        tag = (key >> 32) & 0xFFFFFFFF
        cluster = self.clusters[idx]
        target = -1
        best_q = 1 << 30
        for slot in range(CLUSTER):
            w0 = int(cluster[slot, 0]) & MASK64
            obound = (w0 >> 55) & 3
            if obound == BOUND_EMPTY:
                target = slot
                break
            if (w0 & 0xFFFFFFFF) == tag:
                target = slot
                omove, _s, _e, odepth, obound, oage = _unpack(w0, int(cluster[slot, 1]) & MASK64)
                if move16 == 0:
                    move16 = omove  # never lose a stored hint for the same key
                # Match kernels/tthist.py. Exact scores earn two plies,
                # each generation costs four and depth breaks ties.
                q_new = depth + (2 if bound == BOUND_EXACT else 0)
                q_old = (
                    odepth
                    + (2 if obound == BOUND_EXACT else 0)
                    - 4 * ((self.age - oage) & AGE_MASK)
                )
                if q_new < q_old or (q_new == q_old and depth < odepth):
                    return
                break
            _m, _s, _e, odepth, _b, oage = _unpack(w0, int(cluster[slot, 1]) & MASK64)
            q = odepth - 4 * ((self.age - oage) & AGE_MASK)
            if q < best_q:
                best_q = q
                target = slot
        w0, w1 = _pack(key, move16, score, raw_eval, depth, bound, self.age, ctx)
        if int(cluster[target, 0]) != 0:
            self.replaces += 1
        cluster[target, 1] = _s64(w1)
        cluster[target, 0] = _s64(w0)
        self.writes += 1

    def hashfull(self) -> int:
        """Occupancy in per-mille over the first 1000 clusters (diagnostic)."""
        n = min(1000, self.n_clusters)
        used = 0
        for c in range(n):
            for slot in range(CLUSTER):
                w0 = int(self.clusters[c, slot, 0]) & MASK64
                if ((w0 >> 55) & 3) != BOUND_EMPTY:
                    used += 1
        return used * 1000 // (n * CLUSTER)

    def audit_entries(self):
        """Yield the tag, move, scores, depth, bound, age and context for each entry."""
        for c in range(self.n_clusters):
            for slot in range(CLUSTER):
                w0 = int(self.clusters[c, slot, 0]) & MASK64
                bound = (w0 >> 55) & 3
                if bound == BOUND_EMPTY:
                    continue
                w1 = int(self.clusters[c, slot, 1]) & MASK64
                move16, score, raw_eval, depth, _b, age = _unpack(w0, w1)
                yield (
                    w0 & 0xFFFFFFFF,
                    move16,
                    score,
                    raw_eval,
                    depth,
                    bound,
                    age,
                    _unpack_ctx(w1),
                )


class StrictTable:
    """Reference cache keyed by exact counters and the full reversible history."""

    def __init__(self) -> None:
        self.map: dict[tuple, tuple] = {}

    @staticmethod
    def identity(
        key: int,
        halfmove: int,
        remaining_horizon: int,
        model_version: int,
        utility_version: int,
        unknown_prefix: bool,
        reversible_keys: tuple[int, ...],
        rep_count: int,
    ) -> tuple:
        return (
            key,
            halfmove,
            remaining_horizon,
            model_version,
            utility_version,
            unknown_prefix,
            rep_count,
            reversible_keys,
        )

    def store(
        self, ident: tuple, move16: int, score: int, raw_eval: int, depth: int, bound: int
    ) -> None:
        self.map[ident] = (move16, score, raw_eval, depth, bound)

    def probe(self, ident: tuple) -> tuple | None:
        return self.map.get(ident)

    def clear(self) -> None:
        self.map.clear()
