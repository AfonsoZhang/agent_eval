import json
import threading

from claw_eval.coverage import (
    CaseCoverage, CoverageAtom, CoverageCatalog, CoverageTracker,
    save_case_coverage,
)
from claw_eval.execution.wave import WaveExecutor
from claw_eval.execution import CancellationToken
from claw_eval.planners import CoverageStopPolicy, TrialPlan


class RecordingPlanner:
    def __init__(self):
        self.planned = 0
        self.observed = []

    @property
    def exhausted(self):
        return self.planned == 2

    def propose(self, count):
        self.planned = 2
        return [TrialPlan(persona_id="a", trial_index=0),
                TrialPlan(persona_id="b", trial_index=0)]

    def observe(self, persona_id, new_atoms):
        self.observed.append(persona_id)
        return float(len(new_atoms))


def test_wave_feedback_uses_plan_order_not_completion_order(tmp_path):
    catalog = CoverageCatalog(atoms=[
        CoverageAtom(kind="probe", key="a"),
        CoverageAtom(kind="probe", key="b"),
    ])
    planner = RecordingPlanner()
    b_finished = threading.Event()
    completion_order = []

    def run_trial(plan):
        if plan.persona_id == "a":
            assert b_finished.wait(timeout=2)
        completion_order.append(plan.persona_id)
        atom = f"observed:probe:{plan.persona_id}"
        save_case_coverage(
            CaseCoverage(trace_id=plan.persona_id, atom_ids=[atom]),
            tmp_path / f"demo_{plan.persona_id}_t1.coverage.json",
        )
        if plan.persona_id == "b":
            b_finished.set()
        return 1.0

    result = WaveExecutor(
        run_id="run", task_id="demo", run_dir=tmp_path,
        planner=planner, coverage_tracker=CoverageTracker(catalog),
        wave_size=2, workers=2, total_cases=2, adaptive=True,
        stop_policy=CoverageStopPolicy(target=1.0, patience=0),
        run_trial=run_trial, scores_by_persona={"a": [], "b": []},
    ).run()

    assert completion_order == ["b", "a"]
    assert planner.observed == ["a", "b"]
    events = [json.loads(line) for line in
              (tmp_path / "planner_events.jsonl").read_text().splitlines()]
    outcomes = [event["persona_id"] for event in events if "persona_id" in event]
    assert outcomes == ["a", "b"]
    outcome_events = [event for event in events if "persona_id" in event]
    assert all(event["observed_gain"] == 1.0 for event in outcome_events)
    assert all("declared_coverage_after" in event for event in outcome_events)
    assert all("observed_coverage_after" in event for event in outcome_events)
    assert result.completed_cases == 2


def test_wave_executor_honors_cancellation_before_next_wave(tmp_path):
    catalog = CoverageCatalog(atoms=[CoverageAtom(kind="probe", key="a")])
    planner = RecordingPlanner()
    token = CancellationToken()
    token.cancel()
    result = WaveExecutor(
        run_id="cancelled", task_id="demo", run_dir=tmp_path,
        planner=planner, coverage_tracker=CoverageTracker(catalog),
        wave_size=2, workers=1, total_cases=2, adaptive=True,
        stop_policy=CoverageStopPolicy(target=1.0, patience=0),
        run_trial=lambda plan: 1.0, scores_by_persona={"a": [], "b": []},
        cancellation=token,
    ).run()
    assert result.stop_reason == "cancelled"
    assert result.completed_cases == 0
    final = json.loads((tmp_path / "planner_events.jsonl").read_text().splitlines()[-1])
    assert final["stop_reason"] == "cancelled"
