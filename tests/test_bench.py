"""The benchmark times complete deterministic searches on each position."""

import pytest

from tests.benchmark import POSITIONS, measure


def test_per_position_results():
    report = measure(depth=1, repeats=2)
    assert report["summary"]["samples"] == 2 * len(POSITIONS)
    for name in POSITIONS:
        summary = report["summary"]["by_position"][name]
        samples = [s for s in report["samples"] if s["position"] == name]
        assert len(samples) == 2
        assert summary["min_ms"] <= summary["median_ms"] <= summary["max_ms"]
        assert summary["nodes"] == samples[0]["nodes"] == samples[1]["nodes"]
        assert 0 < summary["qnodes"] <= summary["nodes"]
        assert samples[0]["move"] == samples[1]["move"]


def test_rejects_an_empty_measurement():
    with pytest.raises(ValueError, match="repeats"):
        measure(depth=1, repeats=0)
