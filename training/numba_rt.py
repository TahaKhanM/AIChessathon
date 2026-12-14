"""Numba reference for an exported RXF1 model.

Accumulate sparse rows in int32. Keep hidden affine sums in int64 because
a full-range bias plus a dot product can overflow int32 before the shift.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from training.export import read_export
from training.feature_spec import SPEC
from training.features import Encoded


@njit(cache=True)
def evaluate_nb(
    psq_w: np.ndarray,
    thr_w: np.ndarray,
    pp_w: np.ndarray,
    ft_b: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
    psqt_w: np.ndarray,
    psqt_b: np.ndarray,
    psq0: np.ndarray,
    thr0: np.ndarray,
    pp0: np.ndarray,
    psq1: np.ndarray,
    thr1: np.ndarray,
    pp1: np.ndarray,
    head: int,
    channels: int,
    hc: int,
    prod_shift: int,
    hid_shift: int,
    sq_shift: int,
) -> np.ndarray:
    """Return [scalar, W, D, L, max_abs_acc] in int64."""
    acc = np.zeros((2, channels), dtype=np.int32)
    for c in range(channels):
        acc[0, c] = np.int32(ft_b[c])
        acc[1, c] = np.int32(ft_b[c])
    for r in psq0:
        for c in range(channels):
            acc[0, c] += np.int32(psq_w[r, c])
    for r in psq1:
        for c in range(channels):
            acc[1, c] += np.int32(psq_w[r, c])
    for r in thr0:
        for c in range(channels):
            acc[0, c] += np.int32(thr_w[r, c])
    for r in thr1:
        for c in range(channels):
            acc[1, c] += np.int32(thr_w[r, c])
    for r in pp0:
        for c in range(channels):
            acc[0, c] += np.int32(pp_w[r, c])
    for r in pp1:
        for c in range(channels):
            acc[1, c] += np.int32(pp_w[r, c])

    max_abs = 0
    inp = np.empty(2 * hc, dtype=np.int32)
    for p in range(2):
        for i in range(hc):
            a = np.int32(acc[p, i])
            b = np.int32(acc[p, hc + i])
            if a < 0:
                a = 0
            if a > 255:
                a = 255
            if b < 0:
                b = 0
            if b > 255:
                b = 255
            inp[p * hc + i] = (a * b) >> prod_shift
            v = abs(int(acc[p, i]))
            if v > max_abs:
                max_abs = v
            v = abs(int(acc[p, hc + i]))
            if v > max_abs:
                max_abs = v

    # head
    n1 = w1.shape[1]
    n2 = w2.shape[1]
    o1 = np.empty(2 * n1, dtype=np.int32)
    for i in range(n1):
        z = np.int64(b1[head, i])
        for j in range(2 * hc):
            z += np.int64(w1[head, i, j]) * np.int64(inp[j])
        c = z >> hid_shift
        sq64 = (np.int64(c) * np.int64(c)) >> sq_shift
        sq = np.int32(127 if sq64 > 127 else sq64)
        if c < 0:
            c = 0
        elif c > 127:
            c = 127
        o1[i] = c
        o1[n1 + i] = sq
    o2 = np.empty(2 * n2, dtype=np.int32)
    for i in range(n2):
        z = np.int64(b2[head, i])
        for j in range(2 * n1):
            z += np.int64(w2[head, i, j]) * np.int64(o1[j])
        c = z >> hid_shift
        sq64 = (np.int64(c) * np.int64(c)) >> sq_shift
        sq = np.int32(127 if sq64 > 127 else sq64)
        if c < 0:
            c = 0
        elif c > 127:
            c = 127
        o2[i] = c
        o2[n2 + i] = sq
    o = np.empty(2 * n1 + 2 * n2, dtype=np.int32)
    for i in range(2 * n1):
        o[i] = o1[i]
    for i in range(2 * n2):
        o[2 * n1 + i] = o2[i]
    res = np.empty(5, dtype=np.int64)
    for k in range(4):
        z = np.int64(b3[head, k])
        for j in range(o.shape[0]):
            z += np.int64(w3[head, k, j]) * np.int64(o[j])
        res[k] = z
    ps0 = np.int64(0)
    for r in psq0:
        ps0 += np.int64(psqt_w[r, head])
    ps1 = np.int64(0)
    for r in psq1:
        ps1 += np.int64(psqt_w[r, head])
    d = ps0 - ps1
    half = -((-d) // 2) if d < 0 else d // 2
    res[0] += np.int64(psqt_b[head]) + half
    res[4] = max_abs
    return res


class NumbaRuntime:
    """Loads an RXF1 export and evaluates Encoded features."""

    def __init__(self, path: str):
        self.header, self.model = read_export(path)
        empty = np.zeros(0, dtype=np.int32)
        self._evaluate(empty, empty, empty, empty, empty, empty, 0)

    def _evaluate(self, psq0, thr0, pp0, psq1, thr1, pp1, head):
        m = self.model
        return evaluate_nb(
            m.psq_w,
            m.thr_w,
            m.pp_w,
            m.ft_b,
            m.w1,
            m.b1,
            m.w2,
            m.b2,
            m.w3,
            m.b3,
            m.psqt_w,
            m.psqt_b,
            psq0,
            thr0,
            pp0,
            psq1,
            thr1,
            pp1,
            head,
            SPEC.channels,
            SPEC.half_channels,
            SPEC.numeric.paired_product_shift,
            SPEC.numeric.hidden_affine_shift,
            SPEC.numeric.square_activation_shift,
        )

    def evaluate(self, enc: Encoded) -> tuple[int, tuple[int, int, int], int]:
        res = self._evaluate(
            enc.psq[0],
            enc.threats[0],
            enc.pawn_pairs[0],
            enc.psq[1],
            enc.threats[1],
            enc.pawn_pairs[1],
            enc.head,
        )
        if res[4] > SPEC.numeric.accumulator_proven_abs_bound:
            raise ValueError(f"|acc| {res[4]} > {SPEC.numeric.accumulator_proven_abs_bound}")
        return int(res[0]), (int(res[1]), int(res[2]), int(res[3])), int(res[4])
