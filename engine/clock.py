"""Monotonic search deadlines and the classical and neural time policies."""

from __future__ import annotations

import time
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass

DEFAULT_CHECK_MASK = 2047
DEFAULT_UNWIND_MARGIN_NS = 8_000_000
DEFAULT_RESERVE_MS = 80.0
DEFAULT_PANIC_MS = 3000.0
MTG_CAP = 38
MTG_FLOOR = 12

# Each breakpoint lowers the historical 40th percentile of remaining
# moves by one. The final breakpoint covers positions beyond the ply cap.
_MOVE_BREAKS = (
    29,
    31,
    33,
    37,
    41,
    46,
    50,
    58,
    66,
    70,
    79,
    168,
    238,
    249,
    253,
    256,
    260,
    263,
    270,
    292,
    381,
    383,
    403,
    406,
    408,
    601,
)


def estimated_moves_to_go(abs_ply: int) -> int:
    return MTG_CAP - bisect_right(_MOVE_BREAKS, abs_ply)


def now_ns() -> int:
    return time.monotonic_ns()


class Deadline:
    """Poll on a node mask and keep a deadline or node-limit stop sticky."""

    __slots__ = (
        "hard_ns",
        "node_limit",
        "nodes",
        "stop",
        "check_mask",
        "clock_reads",
        "overrun_ns",
        "_now",
    )

    def __init__(
        self,
        hard_ns: int = 0,
        node_limit: int = 0,
        check_mask: int = DEFAULT_CHECK_MASK,
        now: Callable[[], int] | None = None,
    ) -> None:
        self.hard_ns = int(hard_ns)
        self.node_limit = int(node_limit)
        self.nodes = 0
        self.stop = False
        self.check_mask = check_mask
        self.clock_reads = 0
        self.overrun_ns = 0
        self._now = now or time.monotonic_ns

    @classmethod
    def after_ms(
        cls,
        ms: float,
        node_limit: int = 0,
        margin_ns: int = DEFAULT_UNWIND_MARGIN_NS,
        now: Callable[[], int] | None = None,
    ) -> Deadline:
        """Deadline ``ms`` from now minus the unwind/validation margin."""
        clock = now or time.monotonic_ns
        hard = hard_deadline_ns(int(ms * 1_000_000), now=clock, unwind_margin_ns=margin_ns)
        deadline = cls(hard, node_limit, now=clock)
        # A synthetic clock can start at zero, the sentinel for unlimited time.
        deadline.stop = hard == 0
        return deadline

    def poll(self) -> bool:
        """Return True once the search must stop. Called once per node."""
        if self.stop:
            return True
        n = self.nodes
        self.nodes = n + 1
        if self.node_limit and n >= self.node_limit:
            self.stop = True
            return True
        if n & self.check_mask:
            return False
        if self.hard_ns:
            self.clock_reads += 1
            t = self._now()
            if t >= self.hard_ns:
                self.stop = True
                self.overrun_ns = t - self.hard_ns
        return self.stop


@dataclass(frozen=True, slots=True)
class Allocation:
    soft_ns: int
    hard_ns: int
    reserve_ms: float
    estimated_moves: int


@dataclass(kw_only=True)
class TimeAllocator:
    """Classical baseline with a linear estimate of remaining plies."""

    reserve_ms: float = DEFAULT_RESERVE_MS
    unwind_margin_ns: int = DEFAULT_UNWIND_MARGIN_NS
    increment_factor: float = 0.75
    soft_fraction: float = 0.55
    hard_multiplier: float = 4.0
    hard_time_fraction: float = 0.35
    min_soft_ms: float = 1.0
    panic_ms: float = DEFAULT_PANIC_MS

    def estimated_moves_to_go(self, abs_ply: int) -> int:
        return max(14, min(40, (174 - abs_ply) // 2))

    def allocate(
        self, time_left_ms: int, increment_ms: int, abs_ply: int, overhead_ms: float = 0.0
    ) -> Allocation:
        usable = max(0.0, time_left_ms - self.reserve_ms - overhead_ms)
        moves = self.estimated_moves_to_go(abs_ply)
        base = usable / moves + max(0, increment_ms) * self.increment_factor
        soft = max(self.min_soft_ms, base * self.soft_fraction)
        hard = min(base * self.hard_multiplier, usable * self.hard_time_fraction)
        hard = min(usable, max(hard, soft * 1.5))
        if time_left_ms < self.panic_ms:
            if increment_ms > 0:
                soft = min(soft, 0.45 * increment_ms)
            hard = min(hard, usable * self.hard_time_fraction)
        return Allocation(int(min(soft, hard) * 1e6), int(hard * 1e6), self.reserve_ms, moves)


@dataclass(kw_only=True)
class SoftAllocator:
    """Neural policy using measured horizons and an explicit unwind reserve."""

    reserve_ms: float = 100.0
    unwind_margin_ns: int = DEFAULT_UNWIND_MARGIN_NS
    soft_fraction: float = 0.90
    hard_multiplier: float = 2.0
    hard_time_fraction: float = 0.28
    min_soft_ms: float = 1.0
    panic_ms: float = DEFAULT_PANIC_MS

    def estimated_moves_to_go(self, abs_ply: int) -> int:
        return estimated_moves_to_go(abs_ply)

    def allocate(
        self, time_left_ms: int, increment_ms: int, abs_ply: int, overhead_ms: float = 0.0
    ) -> Allocation:
        usable = max(0.0, time_left_ms - self.reserve_ms - overhead_ms)
        spendable = max(0.0, usable - self.unwind_margin_ns / 1e6)
        moves = self.estimated_moves_to_go(abs_ply)
        share = usable / moves
        soft = max(self.min_soft_ms, share * self.soft_fraction)
        hard = min(share * self.hard_multiplier, usable * self.hard_time_fraction)
        hard = max(hard, 5.0, soft * 1.15)
        if time_left_ms < self.panic_ms:
            # The increment can cap spending but only arrives after this move.
            cap = min(0.40 * usable, 0.45 * increment_ms) if increment_ms > 0 else 0.40 * usable
            soft = min(soft, max(self.min_soft_ms, cap))
            hard = min(hard, max(5.0, usable * 0.55))
        hard = min(hard, spendable)
        return Allocation(int(min(soft, hard) * 1e6), int(hard * 1e6), self.reserve_ms, moves)


@dataclass(kw_only=True)
class IterationScaler:
    """Adjust the next soft budget using only a completed search iteration."""

    stable_new_x100: int = 135
    stable3_x100: int = 85
    stable6_x100: int = 70
    falling_drop_cp: int = 30
    falling_x100: int = 135
    rising_cp: int = 40
    rising_x100: int = 100
    effort_lo_x100: int = 50
    effort_hi_x100: int = 150
    separation_floor_cp: int = 15
    separation_x100: int = 115
    scale_cap_x100: int | None = None

    def scale(
        self,
        *,
        depth: int,
        stable_iters: int,
        score_drop_cp: int,
        best_move_node_fraction: float | None,
        contender_gap_cp: int | None,
    ) -> float:
        """Soft-budget multiplier for the *next* iteration decision."""
        s = 1.0
        if stable_iters == 0 and depth >= 6:
            s = self.stable_new_x100 / 100.0
        elif stable_iters >= 6:
            s = self.stable6_x100 / 100.0
        elif stable_iters >= 3:
            s = self.stable3_x100 / 100.0
        if depth >= 6 and score_drop_cp >= self.falling_drop_cp:
            s *= self.falling_x100 / 100.0
        elif depth >= 8 and score_drop_cp <= -self.rising_cp:
            s *= self.rising_x100 / 100.0
        if depth >= 8 and best_move_node_fraction is not None and best_move_node_fraction > 0.0:
            frac = min(1.0, best_move_node_fraction)
            effort = 2.0 * (1.0 - frac) + 0.4
            s *= max(
                self.effort_lo_x100 / 100.0,
                min(self.effort_hi_x100 / 100.0, effort),
            )
        if contender_gap_cp is not None and contender_gap_cp < self.separation_floor_cp:
            s *= self.separation_x100 / 100.0
        return s if self.scale_cap_x100 is None else min(s, self.scale_cap_x100 / 100.0)


@dataclass(kw_only=True)
class SoftScaler(IterationScaler):
    stable_new_x100: int = 145
    falling_drop_cp: int = 25
    falling_x100: int = 130
    rising_x100: int = 92
    effort_lo_x100: int = 70
    scale_cap_x100: int = 180


def measure_unwind_ns(unwind_once: Callable[[], None], reps: int = 64) -> int:
    """Return the longest observed unwind time after one warm-up call."""
    unwind_once()
    worst = 0
    for _ in range(reps):
        t0 = time.monotonic_ns()
        unwind_once()
        dt = time.monotonic_ns() - t0
        if dt > worst:
            worst = dt
    return worst


_objmode_clock = None


def make_objmode_clock() -> Callable[[], int]:
    """Reference bridge for comparing Numba objmode and Python timestamps.

    The search kernel uses the native clock in engine.kernels.nclock.
    """
    global _objmode_clock
    if _objmode_clock is None:
        from numba import njit, objmode

        @njit(cache=False)
        def clock_ns():  # type: ignore[misc]
            with objmode(now="int64"):
                now = time.monotonic_ns()
            return now

        _objmode_clock = clock_ns
    return _objmode_clock


def validate_bridge(tolerance_ns: int = 5_000_000) -> bool:
    """Compile the objmode bridge and check it against the direct monotonic read."""
    clock = make_objmode_clock()
    int(clock())  # cold call pays the JIT; measure a warm call
    before = time.monotonic_ns()
    bridged = int(clock())
    after = time.monotonic_ns()
    return before <= bridged <= after and (after - before) <= tolerance_ns


def hard_deadline_ns(
    alloc_hard_ns: int,
    *,
    now: Callable[[], int] | None = None,
    unwind_margin_ns: int = DEFAULT_UNWIND_MARGIN_NS,
) -> int:
    """Absolute monotonic deadline. Increment is not added here."""
    clock = now or time.monotonic_ns
    return int(clock()) + max(0, int(alloc_hard_ns) - int(unwind_margin_ns))
