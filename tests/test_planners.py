from __future__ import annotations

from claw_eval.coverage import CoverageAtom, CoverageCatalog
from claw_eval.planners import (
    CoverageStopPolicy, CoverageUCBPlanner, StaticPlanner, replay_ucb_events,
)


def _catalog():
    return CoverageCatalog(atoms=[
        CoverageAtom(kind="interaction", key="a|n1", source="declared"),
        CoverageAtom(kind="interaction", key="b|n2", source="declared", weight=2.0),
    ])


def test_static_planner_preserves_pair_order_across_waves():
    planner = StaticPlanner([("a", 0), ("b", 0), ("a", 1)], "weighted")
    first = planner.propose(2)
    second = planner.propose(2)
    assert [(p.persona_id, p.trial_index) for p in first + second] == [
        ("a", 0), ("b", 0), ("a", 1)]
    assert planner.exhausted


def test_ucb_warmup_explores_distinct_candidates():
    planner = CoverageUCBPlanner({
        "a": {"declared:interaction:a|n1"},
        "b": {"declared:interaction:b|n2"},
    }, _catalog(), budget=4)
    plans = planner.propose(2)
    assert {plan.persona_id for plan in plans} == {"a", "b"}
    assert all(plan.selection_reason == "warmup" for plan in plans)


def test_ucb_prefers_candidate_with_remaining_weighted_target():
    planner = CoverageUCBPlanner({
        "a": {"declared:interaction:a|n1"},
        "b": {"declared:interaction:b|n2"},
    }, _catalog(), budget=4, alpha=0.0, beta=1.0)
    warmup = planner.propose(2)
    for plan in warmup:
        if plan.persona_id == "a":
            planner.observe("a", ["declared:interaction:a|n1"])
        else:
            planner.observe("b", [])
    assert planner.propose(1)[0].persona_id == "b"


def test_ucb_observation_order_does_not_change_next_plan():
    kwargs = dict(candidate_atoms={
        "a": {"declared:interaction:a|n1"},
        "b": {"declared:interaction:b|n2"},
    }, catalog=_catalog(), budget=3, alpha=0.0)
    p1, p2 = CoverageUCBPlanner(**kwargs), CoverageUCBPlanner(**kwargs)
    p1.propose(2); p2.propose(2)
    p1.observe("a", ["declared:interaction:a|n1"]); p1.observe("b", [])
    p2.observe("b", []); p2.observe("a", ["declared:interaction:a|n1"])
    assert p1.propose(1) == p2.propose(1)


def test_ucb_drops_targets_outside_catalog():
    planner = CoverageUCBPlanner(
        {"a": {"declared:interaction:a|n1", "declared:flow_edge:n1->fake"}},
        _catalog(), budget=1)
    plan = planner.propose(1)[0]
    assert plan.target_atoms == ["declared:interaction:a|n1"]


def test_stop_policy_target_and_patience():
    target = CoverageStopPolicy(target=0.8, patience=3)
    assert target.observe(0.7, 1.0) is None
    assert target.observe(0.8, 0.0) == "declared_coverage_target"

    stalled = CoverageStopPolicy(target=1.0, patience=2)
    assert stalled.observe(0.5, 0.0) is None
    assert stalled.observe(0.5, 0.0) == "observed_coverage_patience"
    assert stalled.no_observed_gain_waves == 2


def test_stop_policy_gain_resets_patience():
    policy = CoverageStopPolicy(target=1.0, patience=2)
    assert policy.observe(0.2, 0.0) is None
    assert policy.observe(0.3, 1.0) is None
    assert policy.no_observed_gain_waves == 0


def test_declared_gain_does_not_reset_observed_patience():
    policy = CoverageStopPolicy(target=1.0, patience=2)
    assert policy.observe(0.2, 0.0) is None
    # Declared coverage can increase, but without observed evidence this is
    # still the second stagnant wave.
    assert policy.observe(0.8, 0.0) == "observed_coverage_patience"


def test_stubbed_adaptive_run_stops_after_coverage_target():
    catalog = _catalog()
    tracker_hits: set[str] = set()
    planner = CoverageUCBPlanner({
        "a": {"declared:interaction:a|n1"},
        "b": {"declared:interaction:b|n2"},
    }, catalog, budget=10)
    policy = CoverageStopPolicy(target=1.0, patience=3)

    # Stub runner: each candidate deterministically returns its declared target.
    plans = planner.propose(2)
    wave_gain = 0.0
    for plan in plans:
        new_atoms = sorted(set(plan.target_atoms) - tracker_hits)
        tracker_hits.update(new_atoms)
        wave_gain += planner.observe(plan.persona_id, new_atoms)

    covered_weight = sum(catalog.by_id()[atom].weight for atom in tracker_hits)
    total_weight = sum(atom.weight for atom in catalog.atoms)
    reason = policy.observe(covered_weight / total_weight, wave_gain)
    assert reason == "declared_coverage_target"
    assert planner.planned == 2 < planner.budget


def test_replay_restores_next_plan_exactly():
    candidates = {
        "a": {"declared:interaction:a|n1"},
        "b": {"declared:interaction:b|n2"},
    }
    original = CoverageUCBPlanner(candidates, _catalog(), budget=4)
    first = original.propose(2)
    events = []
    for plan in first:
        new = plan.target_atoms
        original.observe(plan.persona_id, new)
        events.append({"wave": 1, "persona_id": plan.persona_id,
                       "trial_index": plan.trial_index, "new_atoms": new,
                       "status": "succeeded"})

    restored = CoverageUCBPlanner(candidates, _catalog(), budget=4)
    assert replay_ucb_events(restored, events) == 2
    assert restored.propose(2) == original.propose(2)


def test_replay_rejects_divergent_history():
    planner = CoverageUCBPlanner(
        {"a": {"declared:interaction:a|n1"}}, _catalog(), budget=2)
    try:
        replay_ucb_events(planner, [{"wave": 1, "persona_id": "wrong",
                                     "trial_index": 0, "new_atoms": []}])
    except ValueError as exc:
        assert "diverged" in str(exc)
    else:
        raise AssertionError("divergent history was accepted")


def test_replay_ignores_wave_write_ahead_record():
    planner = CoverageUCBPlanner(
        {"a": {"declared:interaction:a|n1"}}, _catalog(), budget=2)
    event = {"event": "wave_planned", "wave": 1,
             "plans": [{"persona_id": "a", "trial_index": 0}]}
    assert replay_ucb_events(planner, [event]) == 0
    assert planner.planned == 0
