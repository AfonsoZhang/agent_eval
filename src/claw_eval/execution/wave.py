"""Concurrent wave execution independent of CLI and HTTP adapters."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..coverage import CoverageTracker, load_case_coverage
from ..experiment import append_jsonl
from ..planners.models import TrialPlan
from .progress import ExecutionEvent, emit_progress
from .control import CancellationToken
from .state import RunStatus, final_run_status


@dataclass
class WaveExecutionResult:
    completed_cases: int
    wave_number: int
    stop_reason: str
    failures: list[str] = field(default_factory=list)
    run_status: RunStatus = RunStatus.RUNNING


class WaveExecutor:
    def __init__(
        self, *, run_id: str, task_id: str, run_dir: str | Path,
        planner: Any, coverage_tracker: CoverageTracker, wave_size: int,
        workers: int, total_cases: int, adaptive: bool, stop_policy: Any,
        run_trial: Callable[[TrialPlan], float],
        scores_by_persona: dict[str, list[float]], resume: bool = False,
        completed_cases: int = 0, wave_number: int = 0,
        pending_plans: list[TrialPlan] | None = None,
        log: Callable[[str], None] | None = None,
        cancellation: CancellationToken | None = None,
    ):
        self.run_id = run_id
        self.task_id = task_id
        self.run_dir = Path(run_dir)
        self.ledger = self.run_dir / "planner_events.jsonl"
        self.planner = planner
        self.coverage_tracker = coverage_tracker
        self.wave_size = wave_size
        self.workers = workers
        self.total_cases = total_cases
        self.adaptive = adaptive
        self.stop_policy = stop_policy
        self.run_trial = run_trial
        self.scores = scores_by_persona
        self.resume = resume
        self.completed_cases = completed_cases
        self.wave_number = wave_number
        self.pending_plans = pending_plans
        self.log = log or (lambda message: None)
        self.cancellation = cancellation or CancellationToken()

    def _paths(self, plan: TrialPlan) -> tuple[Path, Path]:
        stem = f"{self.task_id}_{plan.persona_id}_t{plan.trial_index + 1}"
        return (self.run_dir / f"{stem}.coverage.json",
                self.run_dir / f"{stem}.result.json")

    def run(self) -> WaveExecutionResult:
        failures: list[str] = []
        stop_reason = "budget_exhausted"
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            while self.pending_plans is not None or not self.planner.exhausted:
                if self.cancellation.cancelled:
                    stop_reason = "cancelled"
                    break
                if self.pending_plans is not None:
                    plans = self.pending_plans
                    self.pending_plans = None
                else:
                    self.wave_number += 1
                    plans = self.planner.propose(self.wave_size)
                    append_jsonl(self.ledger, {
                        "event": "wave_planned", "wave": self.wave_number,
                        "plans": [plan.model_dump() for plan in plans],
                    })
                    emit_progress(ExecutionEvent(
                        kind="wave_planned", run_id=self.run_id,
                        wave=self.wave_number, total_cases=self.total_cases,
                        details={"cases": len(plans)},
                    ))
                self.log(f"  wave {self.wave_number}: {len(plans)} cases")
                outcomes: dict[tuple[str, int], tuple[float, Any]] = {}
                futures = {}
                for plan in plans:
                    coverage_path, result_path = self._paths(plan)
                    if self.resume and coverage_path.exists() and result_path.exists():
                        result = json.loads(result_path.read_text(encoding="utf-8"))
                        outcomes[(plan.persona_id, plan.trial_index)] = (
                            float(result["task_score"]),
                            load_case_coverage(coverage_path),
                        )
                        self.completed_cases += 1
                        continue
                    future = executor.submit(self.run_trial, plan)
                    futures[future] = plan

                for future in as_completed(futures):
                    plan = futures[future]
                    key = (plan.persona_id, plan.trial_index)
                    self.completed_cases += 1
                    try:
                        score = future.result()
                        self.scores[plan.persona_id].append(score)
                        coverage_path, _ = self._paths(plan)
                        outcomes[key] = (score, load_case_coverage(coverage_path))
                    except Exception as exc:  # noqa: BLE001
                        failures.append(
                            f"{plan.persona_id} t{plan.trial_index + 1}: {exc}")
                        self.log(
                            f"  ✗ [{plan.persona_id} t{plan.trial_index + 1}] 失败: {exc}")
                    self.log(f"      ({self.completed_cases}/{self.total_cases} 完成)")
                    emit_progress(ExecutionEvent(
                        kind="case_finished", run_id=self.run_id,
                        wave=self.wave_number, persona_id=plan.persona_id,
                        trial_index=plan.trial_index,
                        status="succeeded" if key in outcomes else "failed",
                        completed_cases=self.completed_cases,
                        total_cases=self.total_cases,
                    ))

                wave_gain = 0.0
                observed_wave_gain = 0.0
                catalog = self.coverage_tracker.catalog.by_id()
                for plan in plans:
                    outcome = outcomes.get((plan.persona_id, plan.trial_index))
                    new_atoms = self.coverage_tracker.update(outcome[1]) if outcome else []
                    gain = (self.planner.observe(plan.persona_id, new_atoms)
                            if self.adaptive else None)
                    wave_gain += gain or 0.0
                    observed_gain = sum(
                        catalog[atom_id].weight for atom_id in new_atoms
                        if atom_id in catalog
                        and catalog[atom_id].source == "observed"
                    )
                    observed_wave_gain += observed_gain
                    snapshot = self.coverage_tracker.snapshot()
                    append_jsonl(self.ledger, {
                        "wave": self.wave_number, "persona_id": plan.persona_id,
                        "trial_index": plan.trial_index,
                        "selection_reason": plan.selection_reason,
                        "planner_score": plan.planner_score,
                        "target_atoms": plan.target_atoms, "new_atoms": new_atoms,
                        "gain": gain, "observed_gain": observed_gain,
                        "coverage_after": snapshot.weighted_coverage,
                        "declared_coverage_after":
                            snapshot.declared_weighted_coverage,
                        "observed_coverage_after":
                            snapshot.observed_weighted_coverage,
                        "covered_atoms_after": snapshot.covered_atoms,
                        "status": "succeeded" if outcome else "failed",
                    })

                if self.adaptive:
                    snapshot = self.coverage_tracker.snapshot()
                    reason = self.stop_policy.observe(
                        snapshot.declared_weighted_coverage,
                        observed_wave_gain)
                    if reason:
                        stop_reason = reason
                        break
                if self.cancellation.cancelled:
                    stop_reason = "cancelled"
                    break

        expected = getattr(self.planner, "planned", self.total_cases)
        succeeded = sum(len(scores) for scores in self.scores.values())
        run_status = final_run_status(
            expected=expected, succeeded=succeeded, failures=len(failures),
            stop_reason=stop_reason)
        append_jsonl(self.ledger, {
            "event": "planner_end", "stop_reason": stop_reason,
            "run_status": run_status.value, "planned_cases": expected,
            "completed_cases": self.completed_cases,
            "coverage": self.coverage_tracker.snapshot().model_dump(),
        })
        emit_progress(ExecutionEvent(
            kind="run_finished", run_id=self.run_id,
            status=run_status.value,
            completed_cases=self.completed_cases, total_cases=self.total_cases,
            details={"stop_reason": stop_reason, "failures": len(failures)},
        ))
        return WaveExecutionResult(
            completed_cases=self.completed_cases, wave_number=self.wave_number,
            stop_reason=stop_reason, failures=failures, run_status=run_status,
        )
