from pathlib import Path

import pytest

from claw_eval.experiment.compare_plans import compare


TASK = Path(__file__).resolve().parents[1] / "tasks" / "live_upgrade"


def test_equal_budget_uses_same_candidates_and_denominator():
    row = compare(TASK, 5)
    assert row == compare(TASK, 5)
    assert len(row["eligible"]) == 7
    assert row["static"]["total"] == row["coverage-ucb"]["total"] > 0
    for strategy in ("static", "coverage-ucb"):
        result = row[strategy]
        assert len(result["selections"]) == 5
        assert set(result["selections"]) <= set(row["eligible"])
        assert 0 < result["weighted_coverage"] <= 1


def test_declared_paths_saturate_after_all_scripts_are_selected():
    seven, fourteen = compare(TASK, 7), compare(TASK, 14)
    for strategy in ("static", "coverage-ucb"):
        assert set(seven[strategy]["selections"]) == set(seven["eligible"])
        assert seven[strategy]["covered"] == fourteen[strategy]["covered"]
        assert seven[strategy]["weighted_coverage"] == fourteen[strategy]["weighted_coverage"]


def test_reject_unbounded_plan():
    with pytest.raises(ValueError, match="positive"):
        compare(TASK, 0)
