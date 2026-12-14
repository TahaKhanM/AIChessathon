"""The initial feature transform must activate on ordinary positions."""

from __future__ import annotations

import chess
import numpy as np
import pytest

from training.feature_spec import SPEC
from training.features import FeatureEncoder
from training.model import Batch, F512Model, LossWeights, fq

# kiwipete, startpos, a sparse endgame, a queen-loss regression position
_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r1bqk2r/2ppbnpp/p1n5/8/1p1p4/1B6/PPP2PPP/RNBQR1K1 w kq - 0 12",
]


def _batch(encs) -> Batch:
    n = len(encs)
    return Batch(
        enc=encs,
        u_targets=[[] for _ in range(n)],
        u_bounds=[[] for _ in range(n)],
        wdl_targets=[[] for _ in range(n)],
        result_targets=[None] * n,
        rank_pairs=[],
        head=np.asarray([e.head for e in encs], np.int64),
    )


def test_paired_products_live_at_init_on_real_positions():
    enc = FeatureEncoder()
    encs = [enc.encode(chess.Board(fen)) for fen in _FENS]
    model = F512Model(SPEC, seed=0)
    fwd = model.forward(_batch(encs), need_grad=False)
    acc = fwd["acc"]
    inp = fwd["inp"]
    ops = acc.ravel()

    inp_nz = float((inp != 0).mean())
    clip0 = float((ops <= 0).mean())
    clip255 = float((ops >= 255).mean())
    max_abs = float(np.abs(acc).max())

    assert inp_nz >= 0.5, f"dead paired products at init: inp nonzero frac={inp_nz:.4f} "
    assert clip0 < 0.1, f"too many operands at the clip floor: {clip0:.3f}"
    assert clip255 < 0.05, f"too many operands saturating 255: {clip255:.3f}"
    assert max_abs <= SPEC.numeric.accumulator_proven_abs_bound, (
        f"|acc| {max_abs} exceeds int16 bound {SPEC.numeric.accumulator_proven_abs_bound}"
    )

    b = fq(model.params["ft_b"], SPEC.bias_limit)
    assert float(b.min()) >= 64, f"ft_b min {b.min()} is below the live band"
    assert float(b.max()) <= 192, f"ft_b max {b.max()} crowds the 255 clip"
    assert float(np.abs(b).max()) <= SPEC.bias_limit


def test_mixed_loss_gradients_agree_with_finite_differences():
    # Different label counts expose normalization errors hidden by dense batches.
    model = F512Model.__new__(F512Model)
    model.spec = SPEC
    batch = Batch(
        enc=[None] * 3,
        head=np.zeros(3, dtype=np.int64),
        u_targets=[[0.4, 0.8], [0.1], []],
        u_bounds=[[(0.8, None), (0.4, 0.6)], [], [(None, 0.2)]],
        wdl_targets=[[[0.2, 0.6, 0.2], [0.0, 0.0, 1.0]], [], [[0.9, 0.1, 0.0]]],
        result_targets=[None, 0.3, None],
        rank_pairs=[(0, 2, -0.4)],
    )
    unit = 2.0**SPEC.numeric.scalar_u_log2_divisor
    fwd = {
        "scalar": np.array([0.5, -0.2, 0.8]) * unit,
        "wdl_logits": np.arange(9, dtype=float).reshape(3, 3) * unit / 3,
    }
    weights = LossWeights(value=0.7, wdl=0.4, rank=0.9, result=0.3, consistency=0.5)
    loss, grads = model.losses(fwd, batch, weights)
    assert loss > 0
    h = 1e-5 * unit
    for name, key in (("scalar", "dscalar"), ("wdl_logits", "dlogits")):
        for index in np.ndindex(fwd[name].shape):
            initial = fwd[name][index]
            fwd[name][index] = initial + h
            plus = model.losses(fwd, batch, weights)[0]
            fwd[name][index] = initial - h
            minus = model.losses(fwd, batch, weights)[0]
            fwd[name][index] = initial
            assert grads[key][index] == pytest.approx((plus - minus) / (2 * h), rel=1e-6, abs=1e-12)
    fwd["scalar"] *= 1e6
    fwd["wdl_logits"] *= 1e6
    loss, grads = model.losses(fwd, batch, weights)
    assert np.isfinite(loss) and np.isfinite(grads["dscalar"]).all()
