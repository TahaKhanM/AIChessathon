"""Calibrated labels and the relabeller's reserved skip value."""

import pytest

from training.labels import (
    CALIBRATIONS,
    DEFAULT_CP_CALIBRATION,
    SENTINEL_SKIP,
    SentinelError,
    child_u_to_parent,
    child_wdl_to_parent,
    cp_to_u,
    is_sentinel_skip,
    resolve_observation,
)
from training.records import make_observation


def test_datav2_families_are_registered():
    for name, scale in (("datav2-gen", 275.06), ("datav2-self", 274.88), ("datav2-tb6", 40.0)):
        assert name in CALIBRATIONS
        assert abs(CALIBRATIONS[name].scale - scale) < 1e-6
        # 400 cp is a decisive win under s=275, not ~0.73 under sigmoid-400
        u = cp_to_u(400.0, name)
        u400 = DEFAULT_CP_CALIBRATION.u(400.0)
        if name != "datav2-tb6":
            assert u > 0.75
            assert abs(u - u400) > 0.05


def test_placeholder_still_exists_for_unversioned_cp():
    assert DEFAULT_CP_CALIBRATION.name in CALIBRATIONS
    assert abs(cp_to_u(0.0, None) - 0.5) < 1e-12


def test_sentinel_raises_and_does_not_decode():
    assert SENTINEL_SKIP == 32002
    assert is_sentinel_skip(32002)
    with pytest.raises(SentinelError):
        cp_to_u(SENTINEL_SKIP, None)


@pytest.mark.parametrize("calibration_id", [None, "", "sigmoid-400"])
def test_sentinel_raises_on_every_calibration(calibration_id):
    """The guard must not be bypassable by naming a calibration."""
    with pytest.raises(SentinelError):
        cp_to_u(SENTINEL_SKIP, calibration_id)


def test_real_scores_still_decode():
    """The guard must reject ONLY the sentinel, not scores adjacent to it."""
    assert cp_to_u(0, None) == pytest.approx(0.5)
    assert 0.0 <= cp_to_u(30000, None) <= 1.0
    assert 0.0 <= cp_to_u(32001, None) <= 1.0
    assert 0.0 <= cp_to_u(-30000, None) <= 1.0


def test_batch_rejects_sentinel_rows():
    """A mixed batch must not turn a skipped observation into a win target."""
    import chess

    from training.features import FeatureEncoder
    from training.train import build_batch

    def record(score):
        return {
            "record_id": f"synthetic-score-{score}",
            "position": {"fen4": " ".join(chess.STARTING_FEN.split()[:4])},
            "observations": [
                make_observation(
                    kind="searched", perspective="side_to_move", score_kind="cp", cp=score
                )
            ],
        }

    encoder = FeatureEncoder()
    ordinary = record(0)
    assert build_batch([ordinary], encoder).u_targets == [[0.5]]
    with pytest.raises(SentinelError, match="skip sentinel"):
        build_batch([ordinary, record(SENTINEL_SKIP)], encoder)


def test_labels_conversions():
    assert child_u_to_parent(0.3) == pytest.approx(0.7)
    assert child_wdl_to_parent([0.8, 0.1, 0.1]) == [0.1, 0.1, 0.8]
    # side_to_move searched cp -> u in stm POV via calibration
    obs = make_observation(
        kind="searched",
        perspective="side_to_move",
        score_kind="cp",
        bound_kind="search_exact",
        cp=200.0,
    )
    t = resolve_observation(obs, stm_is_white=True)
    assert t.u is not None and 0.5 < t.u < 1.0
    # white-perspective cp on black-to-move record flips
    obs2 = make_observation(kind="searched", perspective="white", score_kind="cp", cp=200.0)
    t2 = resolve_observation(obs2, stm_is_white=False)
    assert t2.u is not None and t2.u < 0.5
    # lower bound -> one-sided, never a point target
    obs3 = make_observation(
        kind="searched", perspective="side_to_move", score_kind="cp", bound_kind="lower", cp=500.0
    )
    t3 = resolve_observation(obs3, stm_is_white=True)
    assert t3.is_bound and t3.u is None and t3.u_lo is not None and t3.u_hi is None
    # interrupted -> no target
    obs4 = make_observation(
        kind="searched",
        perspective="side_to_move",
        score_kind="cp",
        cp=300.0,
        interrupted=True,
        right_censored=True,
    )
    assert resolve_observation(obs4, stm_is_white=True) is None
    # child action value from parent perspective converts 1-u
    obs5 = make_observation(
        kind="action_searched",
        perspective="parent_side_to_move",
        score_kind="expected_score",
        expected_score=0.4,
    )
    t5 = resolve_observation(obs5, stm_is_white=False)
    assert t5.u == pytest.approx(0.6)
    # mate is decisive one-hot WDL, not clipped cp
    obs6 = make_observation(
        kind="searched", perspective="side_to_move", score_kind="mate", mate_plies=7
    )
    t6 = resolve_observation(obs6, stm_is_white=True)
    assert t6.u == 1.0 and t6.wdl == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("kind", ["wdl", "expected_score", "outcome", "mate"])
def test_utility_and_wdl_flip_together(kind):
    fields = {"mate_plies": 4} if kind == "mate" else {"wdl": [1.0, 0.0, 0.0]}
    obs = make_observation(kind="searched", perspective="white", score_kind=kind, **fields)
    target = resolve_observation(obs, stm_is_white=False)
    assert target.u == 0.0 and target.wdl == [0.0, 0.0, 1.0]


@pytest.mark.parametrize("perspective", ["white", "parent_side_to_move"])
def test_complement_reverses_bound_direction(perspective):
    obs = make_observation(
        kind="searched",
        perspective=perspective,
        score_kind="wdl",
        bound_kind="lower",
        wdl=[0.6, 0.2, 0.2],
    )
    t = resolve_observation(obs, stm_is_white=False)
    assert t.is_bound and t.u is None and t.wdl is None
    assert t.u_lo is None and t.u_hi == pytest.approx(0.3)
    obs.update(score_kind="interval", bound_kind="interval", raw_payload={"u_lo": 0.2, "u_hi": 0.7})
    t = resolve_observation(obs, stm_is_white=False)
    assert (t.u_lo, t.u_hi) == pytest.approx((0.3, 0.8))
    obs["raw_payload"]["u_lo"] = 0.8
    with pytest.raises(ValueError, match="u_lo"):
        resolve_observation(obs, stm_is_white=False)
