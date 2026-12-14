"""Convert typed observations to expected scores for the side to move.

u = P(win) + P(draw)/2. Switching perspective complements u, swaps win
and loss probabilities, and reverses inequalities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# calibrations: cp -> u is per-teacher/per-calibration_id, versioned here.


@dataclass(frozen=True)
class CpCalibration:
    """sigmoid(cp / scale) mapping.  ``scale`` is in centipawns."""

    name: str
    scale: float

    def u(self, cp: float) -> float:
        z = cp / self.scale
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        exp_z = math.exp(z)
        return exp_z / (1.0 + exp_z)


# Default placeholder calibration for unversioned cp sources.  Real teachers
# must register their own entry (teacher manifest resolves calibration_id).
DEFAULT_CP_CALIBRATION = CpCalibration(name="default-sigmoid-400", scale=400.0)

CALIBRATIONS: dict[str, CpCalibration] = {
    DEFAULT_CP_CALIBRATION.name: DEFAULT_CP_CALIBRATION,
    # Historical sigmoid scales fitted to side-to-move outcomes.
    "datav2-gen": CpCalibration(name="datav2-gen", scale=275.06),
    "datav2-self": CpCalibration(name="datav2-self", scale=274.88),
    # Floor-saturated: TB scores are near-decisive (±1400).  Not a
    # collapsed fit — u is ~{0, 0.5, 1}, which is the correct target.
    "datav2-tb6": CpCalibration(name="datav2-tb6", scale=40.0),
}


def register_calibration(cal: CpCalibration) -> None:
    CALIBRATIONS[cal.name] = cal


# ---------------------------------------------------------------------------
# The relabeller uses 32002 for skipped records. Reject it at every public
# decoding boundary: clipping would turn missing supervision into a win label.

SENTINEL_SKIP = 32002


class SentinelError(ValueError):
    """Raised when the relabeller skip sentinel reaches a decode path."""


def is_sentinel_skip(score: float) -> bool:
    return score == SENTINEL_SKIP


def _reject_sentinel(cp: float) -> None:
    if is_sentinel_skip(cp):
        raise SentinelError(
            f"score {SENTINEL_SKIP} is the relabeller skip sentinel, not an "
            "evaluation; the record must be filtered before labelling"
        )


# Score-bearing field names — top-level and inside raw_payload.  A
# sentinel value in ANY of them poisons the observation — the check runs
# before score_kind dispatch so no kind/bound combination can slip it
# past, and a malformed record spelling bounds top-level is caught too.
_PAYLOAD_SCORE_KEYS = (
    "cp",
    "score_i16",
    "raw_score_i16",
    "score",
    "raw_score",
    "raw_cp",
    "bound_lo",
    "bound_hi",
)


def _reject_obs_sentinel(obs: dict) -> None:
    """Raise SentinelError when any score-bearing field carries 32002.

    The sentinel reaches the resolver via ``obs["cp"]`` or via a
    ``raw_payload`` score field.  A sentinel-marked observation carries
    NO supervision, on every declared score_kind/bound_kind — this check
    runs first, before the interrupted/censored early-return, because a
    poisoned value is never "merely provenance".
    """
    for k in _PAYLOAD_SCORE_KEYS:
        v = obs.get(k)
        if isinstance(v, (int, float)):
            _reject_sentinel(float(v))
    pl = obs.get("raw_payload")
    if isinstance(pl, dict):
        for k in _PAYLOAD_SCORE_KEYS:
            v = pl.get(k)
            if isinstance(v, (int, float)):
                _reject_sentinel(float(v))


def _check_u_bound(v: float, field: str) -> float:
    """u-space bounds are probabilities: an out-of-range value is producer
    corruption (e.g. a raw score leaked into a u field), not a bound."""
    v = float(v)
    if not (0.0 <= v <= 1.0):
        raise ValueError(
            f"{field}={v} is outside [0,1] — a u-space bound must be a "
            "probability; a raw score in a u field is producer corruption"
        )
    return v


def cp_to_u(cp: float, calibration_id: str | None) -> float:
    _reject_sentinel(cp)
    if not math.isfinite(cp):
        raise ValueError("centipawn scores must be finite")
    if not calibration_id:
        return DEFAULT_CP_CALIBRATION.u(cp)
    if calibration_id not in CALIBRATIONS:
        raise ValueError(f"unknown centipawn calibration {calibration_id!r}")
    return CALIBRATIONS[calibration_id].u(cp)


def wdl_to_u(wdl: list[float]) -> float:
    w, d, ls = wdl
    return w + 0.5 * d


def child_u_to_parent(u_child: float) -> float:
    return 1.0 - u_child


def child_wdl_to_parent(wdl: list[float]) -> list[float]:
    w, d, ls = wdl
    return [ls, d, w]


def mate_to_u(mate_plies: int) -> float:
    """Decisive mate supervision in plies, side-to-move POV.

    Positive = side to move mates.  Not arbitrarily clipped cp.
    """
    return 1.0 if mate_plies > 0 else 0.0


# ---------------------------------------------------------------------------
# target extraction


@dataclass
class ValueTarget:
    """One resolved supervision signal in record-stm u-space."""

    u: float | None = None  # point target
    u_lo: float | None = None  # one-sided lower bound
    u_hi: float | None = None  # one-sided upper bound
    wdl: list[float] | None = None  # genuine triple only
    is_result: bool = False  # came from a game_outcome observation
    is_bound: bool = False
    parent_record_id: str | None = None
    action_uci: str | None = None
    obs_kind: str = ""


def _opposite_side(perspective: str, stm_is_white: bool) -> bool:
    if perspective == "white":
        return not stm_is_white
    if perspective == "black":
        return stm_is_white
    if perspective == "side_to_move":
        return False
    if perspective == "parent_side_to_move":
        return True
    raise ValueError(f"unknown perspective {perspective!r}")


def resolve_observation(obs: dict, stm_is_white: bool) -> ValueTarget | None:
    """Decode in the source perspective, then convert each target once."""
    _reject_obs_sentinel(obs)
    bk = obs["bound_kind"]
    if obs.get("interrupted") or obs.get("right_censored") or bk == "unknown":
        return None

    sk = obs["score_kind"]
    flip = _opposite_side(obs["perspective"], stm_is_white)
    tgt = ValueTarget(
        is_result=obs["kind"] == "game_outcome",
        parent_record_id=obs.get("parent_record_id"),
        action_uci=obs.get("action_uci"),
        obs_kind=obs["kind"],
    )
    wdl = None
    if sk == "cp":
        u = cp_to_u(float(obs["cp"]), obs.get("calibration_id"))
    elif sk == "mate":
        u = mate_to_u(int(obs["mate_plies"]))
        wdl = [u, 0.0, 1.0 - u]
    elif sk in ("wdl", "expected_score", "outcome"):
        if obs.get("wdl") is not None:
            wdl = list(obs["wdl"])
        if sk != "wdl" and obs.get("expected_score") is not None:
            u = _check_u_bound(obs["expected_score"], "expected_score")
        elif wdl is not None:
            u = wdl_to_u(wdl)
        else:
            return None
    elif sk == "interval":
        u = None
    else:
        return None  # Visits and operation results have no value target.

    if sk == "interval" or bk in ("lower", "upper", "interval"):
        if sk != "interval" and bk != "interval":
            lo = u if bk == "lower" else None
            hi = u if bk == "upper" else None
        else:
            payload = obs.get("raw_payload") or {}
            lo = payload.get("u_lo") if bk != "upper" else None
            hi = payload.get("u_hi") if bk != "lower" else None
            if sk == "interval" and lo is None and bk != "upper" and obs.get("cp") is not None:
                lo = cp_to_u(float(obs["cp"]), obs.get("calibration_id"))
        if (bk != "upper" and lo is None) or (bk != "lower" and hi is None):
            raise ValueError(f"missing interval endpoint for bound_kind={bk}")
        if lo is not None:
            lo = _check_u_bound(lo, "u_lo")
        if hi is not None:
            hi = _check_u_bound(hi, "u_hi")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("u_lo exceeds u_hi")
        if flip:
            lo, hi = (None if hi is None else 1.0 - hi), (None if lo is None else 1.0 - lo)
        tgt.is_bound = True
        tgt.u_lo, tgt.u_hi = lo, hi
        return tgt

    tgt.u = 1.0 - u if flip else u
    if wdl is not None:
        tgt.wdl = child_wdl_to_parent(wdl) if flip else wdl
    return tgt


def record_targets(rec: dict, stm_is_white: bool) -> list[ValueTarget]:
    """All usable supervision on a record, distinct per observation."""
    out = []
    for o in rec["observations"]:
        t = resolve_observation(o, stm_is_white)
        if t is not None:
            out.append(t)
    return out
