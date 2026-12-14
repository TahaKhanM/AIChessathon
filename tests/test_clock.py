"""Search budgets and the deadline checked inside recursion."""

from itertools import product
from types import SimpleNamespace

from engine.clock import (
    MTG_CAP,
    MTG_FLOOR,
    Deadline,
    IterationScaler,
    SoftAllocator,
    SoftScaler,
    TimeAllocator,
    estimated_moves_to_go,
    hard_deadline_ns,
    make_objmode_clock,
    measure_unwind_ns,
    now_ns,
)
from engine.kernels.nclock import clock_ns


def test_remaining_moves_decrease_with_ply():
    estimates = [estimated_moves_to_go(ply) for ply in range(601)]
    assert estimates[0] == MTG_CAP == 38
    assert estimates[-1] >= MTG_FLOOR
    assert estimates == sorted(estimates, reverse=True)


def test_neural_budget_does_not_spend_the_next_increment():
    allocator = SoftAllocator()
    opening = allocator.allocate(120_000, 500, 12)
    assert opening == allocator.allocate(120_000, 0, 12)
    assert opening.soft_ns > 1_500_000_000
    assert opening.hard_ns > 2_500_000_000
    panic = allocator.allocate(1_200, 500, 80)
    assert panic.soft_ns <= 250_000_000


def test_clock_reserve_survives_overhead_and_panic():
    # The classical driver subtracts the unwind time after allocation.
    for allocator in (TimeAllocator(), SoftAllocator()):
        unwind = allocator.unwind_margin_ns if isinstance(allocator, SoftAllocator) else 0
        for ply, overhead, increment in product((0, 80, 400), (0, 40), (0, 500)):
            previous = 120_000_000_000
            for left in (120_000, 8000, 1000, 300, 150, 108, 100, 80, 50, 0):
                available = max(0, (left - allocator.reserve_ms - overhead) * 1e6 - unwind)
                budget = allocator.allocate(left, increment, ply, overhead_ms=overhead)
                assert 0 <= budget.soft_ns <= budget.hard_ns <= available
                if available:
                    assert budget.soft_ns > 0
                assert budget.hard_ns <= previous
                previous = budget.hard_ns


def test_scaler_extends_on_instability_and_score_drop():
    for scaler in (IterationScaler(), SoftScaler()):
        unstable = scaler.scale(
            depth=10,
            stable_iters=0,
            score_drop_cp=80,
            best_move_node_fraction=0.15,
            contender_gap_cp=5,
        )
        stable = scaler.scale(
            depth=10,
            stable_iters=8,
            score_drop_cp=-50,
            best_move_node_fraction=0.95,
            contender_gap_cp=200,
        )
        assert unstable > 1.0 > stable


def test_deadline_polls_on_mask_and_stays_expired():
    samples = iter([0, 101])
    deadline = Deadline(hard_ns=100, check_mask=3, now=lambda: next(samples))
    assert not any(deadline.poll() for _ in range(4))
    assert deadline.poll() and deadline.poll()
    assert deadline.clock_reads == 2 and deadline.nodes == 5
    assert deadline.overrun_ns == 1
    assert Deadline.after_ms(0, now=lambda: 0).poll()


def test_deadline_reserves_the_longest_unwind(monkeypatch):
    # One warm-up followed by two measured unwinds lasting 8 and 3 ns.
    times = iter((0, 8, 10, 13))
    monkeypatch.setattr("engine.clock.time", SimpleNamespace(monotonic_ns=times.__next__))
    margin = measure_unwind_ns(lambda: None, reps=2)
    assert margin == 8
    assert hard_deadline_ns(100, now=lambda: 20, unwind_margin_ns=margin) == 112
    assert hard_deadline_ns(5, now=lambda: 20, unwind_margin_ns=margin) == 20


def test_clock_bridges_are_monotonic():
    # The reference bridge must return a timestamp in Python's clock epoch.
    bridge = make_objmode_clock()
    before = now_ns()
    assert before <= bridge() <= now_ns()
    compiled = clock_ns()
    assert clock_ns() >= compiled > 0
