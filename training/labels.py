"""Convert typed observations to expected scores for the side to move.

u = P(win) + P(draw)/2. Switching perspective complements u, swaps win
and loss probabilities, and reverses inequalities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from training.records import validate_wdl


@dataclass(frozen=True)
class CpCalibration:
    """Map centipawns to the win expectation with sigmoid(cp / scale)."""

    name: str
    scale: float

    def __post_init__(self) -> None:
        if not 0 < self.scale < math.inf:
            raise ValueError("calibration scale must be positive and finite")

    def u(self, cp: float) -> float:
        z = cp / self.scale
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        exp_z = math.exp(z)
        return exp_z / (1.0 + exp_z)


DEFAULT_CP_CALIBRATION = CpCalibration(name="default-sigmoid-400", scale=400.0)

CALIBRATIONS: dict[str, CpCalibration] = {
    DEFAULT_CP_CALIBRATION.name: DEFAULT_CP_CALIBRATION,
    # Historical sigmoid scales fitted to side-to-move outcomes.
    "datav2-gen": CpCalibration(name="datav2-gen", scale=275.06),
    "datav2-self": CpCalibration(name="datav2-self", scale=274.88),
    # Tablebase results are nearly decisive around ±1400 cp.
    "datav2-tb6": CpCalibration(name="datav2-tb6", scale=40.0),
}


def register_calibration(cal: CpCalibration) -> None:
    CALIBRATIONS[cal.name] = cal


SENTINEL_SKIP = 32002


class SentinelError(ValueError):
    """Raised when the relabeller skip sentinel reaches a decode path."""


def is_sentinel_skip(score: float) -> bool:
    return score == SENTINEL_SKIP


def _reject_sentinel(cp: float) -> None:
    if is_sentinel_skip(cp):
        raise SentinelError(f"filter the relabeller skip sentinel {SENTINEL_SKIP} before labelling")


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
    """Reject skip markers even when a censored observation has no target."""
    for source in (obs, obs.get("raw_payload")):
        if isinstance(source, dict):
            for key in _PAYLOAD_SCORE_KEYS:
                if isinstance(value := source.get(key), (int, float)):
                    _reject_sentinel(value)


def _check_u_bound(v: float, field: str) -> float:
    if type(v) not in (int, float) or not 0.0 <= v <= 1.0:
        raise ValueError(f"{field}={v!r} must be a probability in [0,1]")
    return float(v)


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
    validate_wdl(wdl)
    w, d, _ = wdl
    return w + 0.5 * d


def child_u_to_parent(u_child: float) -> float:
    return 1.0 - u_child


def child_wdl_to_parent(wdl: list[float]) -> list[float]:
    w, d, ls = wdl
    return [ls, d, w]


def mate_to_u(mate_plies: int) -> float:
    """A positive distance means the side to move delivers mate."""
    return 1.0 if mate_plies > 0 else 0.0


@dataclass
class ValueTarget:
    """Point target or probability bounds for the side to move."""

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
            if wdl is not None:
                validate_wdl(wdl)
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
            if not isinstance(payload, dict):
                raise ValueError("interval payload must be an object")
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
