from __future__ import annotations

import random

import pytest

from claw_eval.experiment import (
    benjamini_hochberg, cluster_paired_bootstrap, paired_bootstrap_delta,
    wilson_interval,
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


# ----------------------- cluster_paired_bootstrap -----------------------

def test_cluster_paired_bootstrap_is_deterministic_under_seed():
    deltas = {"c0": [0.1, 0.2], "c1": [0.3, -0.1], "c2": [0.05, 0.4]}
    first = cluster_paired_bootstrap(deltas, samples=500, seed=7)
    second = cluster_paired_bootstrap(deltas, samples=500, seed=7)
    assert first == second


def test_cluster_paired_bootstrap_consistent_positive_deltas_excludes_zero():
    # 5 clusters, each with small per-cluster noise around +0.3 -> CI should
    # clear zero comfortably and the p-value should be small.
    rng = random.Random(3)
    deltas = {
        f"c{i}": [0.3 + rng.uniform(-0.05, 0.05) for _ in range(3)]
        for i in range(5)
    }
    result = cluster_paired_bootstrap(deltas, samples=2000, seed=20260920)
    assert result["n_pairs"] == 15
    assert result["n_clusters"] == 5
    assert result["degenerate"] is False
    assert result["ci_low"] > 0
    assert result["p_value"] is not None
    assert result["p_value"] < 0.01


def test_cluster_paired_bootstrap_symmetric_noise_has_large_p_value():
    rng = random.Random(1)
    deltas = {
        f"c{i}": [rng.uniform(-0.3, 0.3) for _ in range(3)]
        for i in range(6)
    }
    result = cluster_paired_bootstrap(deltas, samples=2000, seed=20260920)
    assert result["degenerate"] is False
    assert result["ci_low"] < 0 < result["ci_high"]
    assert result["p_value"] is not None
    assert result["p_value"] > 0.3


def test_cluster_paired_bootstrap_single_cluster_is_degenerate():
    result = cluster_paired_bootstrap({"c0": [0.5, 0.4, 0.6]},
                                      samples=500, seed=20260920)
    assert result["n_clusters"] == 1
    assert result["degenerate"] is True
    assert result["p_value"] is None
    # point estimate and CI still make sense even though undetermined by test
    assert result["point"] == pytest.approx(0.5)
    assert result["ci_low"] == result["ci_high"] == pytest.approx(0.5)


def test_cluster_paired_bootstrap_rejects_empty_input():
    with pytest.raises(ValueError):
        cluster_paired_bootstrap({})
    with pytest.raises(ValueError):
        cluster_paired_bootstrap({"c0": [], "c1": []})
    with pytest.raises(ValueError):
        cluster_paired_bootstrap({"c0": [0.1]}, samples=0)
    with pytest.raises(ValueError):
        cluster_paired_bootstrap({"c0": [0.1]}, confidence=1.5)


def test_sign_test_p_exact_two_sided():
    from claw_eval.experiment.statistics import sign_test_p

    assert sign_test_p(0, 0) is None
    # 全部同向:2 * 0.5^n
    assert sign_test_p(8, 0) == pytest.approx(2 * 0.5 ** 8)
    assert sign_test_p(0, 8) == pytest.approx(2 * 0.5 ** 8)
    # 对称输入结果相同,且 5/5 这种均分应为 1.0
    assert sign_test_p(5, 5) == pytest.approx(1.0)
    # 6 正 1 负:2 * (C(7,0)+C(7,1)) / 2^7
    assert sign_test_p(6, 1) == pytest.approx(2 * (1 + 7) / 128)
