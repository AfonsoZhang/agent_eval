from __future__ import annotations

from claw_eval.experiment import (
    benjamini_hochberg, paired_bootstrap_delta, wilson_interval,
)


def test_wilson_interval_contains_observed_rate():
    low, high = wilson_interval(7, 10)
    assert round(low, 4) == 0.3968
    assert round(high, 4) == 0.8922
    assert low < 0.7 < high


def test_wilson_interval_rejects_invalid_counts():
    for successes, total in ((1, 0), (-1, 2), (3, 2)):
        try:
            wilson_interval(successes, total)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid binomial counts were accepted")


def test_paired_bootstrap_is_seeded_and_detects_constant_delta():
    first = paired_bootstrap_delta([0.1, 0.2, 0.3], [0.3, 0.4, 0.5],
                                   samples=500, seed=7)
    second = paired_bootstrap_delta([0.1, 0.2, 0.3], [0.3, 0.4, 0.5],
                                    samples=500, seed=7)
    assert first == second
    assert all(abs(value - 0.2) < 1e-12 for value in first)


def test_benjamini_hochberg_preserves_order_and_monotonicity():
    adjusted = benjamini_hochberg([0.04, 0.001, 0.03, 0.8])
    assert adjusted == [0.05333333333333334, 0.004, 0.05333333333333334, 0.8]
    assert benjamini_hochberg([]) == []
