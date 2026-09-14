"""Deterministic reconstruction of an interrupted adaptive batch run."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..coverage import CoverageTracker, load_case_coverage
from ..experiment import load_jsonl, rewrite_jsonl
from ..planners import replay_ucb_events
from ..planners.models import TrialPlan


@dataclass
class RecoveryState:
    prior_events: list[dict[str, Any]] = field(default_factory=list)
    restored_cases: int = 0
    completed_cases: int = 0
    wave_number: int = 0
    pending_plans: list[TrialPlan] | None = None
    pending_wave: int | None = None
    scores_by_persona: dict[str, list[float]] = field(default_factory=dict)
    stop_history: list[tuple[float, float]] = field(default_factory=list)
    repaired_partial_wave: bool = False


def _normalize_partial_tail(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Roll a partially committed final wave back to its durable plan record."""
    planned = [event for event in events if event.get("event") == "wave_planned"]
    if not planned:
        return events, False
    latest_wave = max(int(event["wave"]) for event in planned)
    plan_event = next(event for event in reversed(planned)
                      if int(event["wave"]) == latest_wave)
    outcomes = [event for event in events
                if int(event.get("wave", -1)) == latest_wave
                and "persona_id" in event]
    expected = len(plan_event.get("plans", []))
    if not outcomes or len(outcomes) == expected:
        return events, False
    if len(outcomes) > expected:
        raise ValueError(f"wave {latest_wave} has more outcomes than planned")
    outcome_ids = {id(event) for event in outcomes}
    normalized = [event for event in events if id(event) not in outcome_ids]
    return normalized, True


def recover_adaptive_run(
    *, run_dir: str | Path, task_id: str, planner: Any,
    coverage_tracker: CoverageTracker, persona_ids: list[str],
) -> RecoveryState:
    run_dir = Path(run_dir)
    ledger = run_dir / "planner_events.jsonl"
    if not ledger.exists():
        raise ValueError(f"找不到恢复记录: {ledger}")
    events = load_jsonl(ledger)
    if any(event.get("event") == "planner_end" for event in events):
        raise ValueError("该 run 已正常结束，不能 --resume")
    events, repaired = _normalize_partial_tail(events)
    if repaired:
        rewrite_jsonl(ledger, events)

    referenced = set()
    for event in events:
        plans = (event.get("plans", []) if event.get("event") == "wave_planned"
                 else [event] if "persona_id" in event else [])
        referenced.update(
            f"{task_id}_{plan['persona_id']}_t{int(plan['trial_index']) + 1}.coverage.json"
            for plan in plans
        )
    orphaned = sorted(path.name for path in run_dir.glob("*.coverage.json")
                      if path.name not in referenced)
    if orphaned:
        raise ValueError("发现不属于账本计划的 case: " + ", ".join(orphaned[:3]))

    restored = replay_ucb_events(planner, events)
    for event in events:
        if "persona_id" not in event or event.get("status") != "succeeded":
            continue
        case_path = run_dir / (
            f"{task_id}_{event['persona_id']}_t{int(event['trial_index']) + 1}.coverage.json")
        coverage_tracker.update(load_case_coverage(case_path))

    scores = {persona_id: [] for persona_id in persona_ids}
    for result_path in sorted(run_dir.glob("*.result.json")):
        data = json.loads(result_path.read_text(encoding="utf-8"))
        key = data.get("script_id") or data.get("persona_id")
        if key in scores:
            scores[key].append(float(data.get("task_score", 0.0)))

    pending_plans = None
    pending_wave = None
    for planned in reversed([event for event in events
                             if event.get("event") == "wave_planned"]):
        wave = int(planned["wave"])
        outcomes = [event for event in events
                    if int(event.get("wave", -1)) == wave and "persona_id" in event]
        if not outcomes:
            pending_plans = [TrialPlan.model_validate(plan)
                             for plan in planned.get("plans", [])]
            pending_wave = wave
            replayed = planner.propose(len(pending_plans))
            if replayed != pending_plans:
                raise ValueError("未完成 wave 的计划与重放结果不一致")
            break

    history = []
    waves = sorted({int(event["wave"]) for event in events
                    if "wave" in event and "persona_id" in event})
    for wave in waves:
        wave_events = [event for event in events
                       if int(event.get("wave", -1)) == wave
                       and "persona_id" in event]
        history.append((
            float(wave_events[-1].get(
                "declared_coverage_after",
                wave_events[-1].get("coverage_after", 0.0)) or 0.0),
            sum(float(event.get("observed_gain", event.get("gain", 0.0)) or 0.0)
                for event in wave_events),
        ))
    return RecoveryState(
        prior_events=events, restored_cases=restored,
        completed_cases=sum(1 for event in events
                            if event.get("status") == "succeeded"),
        wave_number=max((int(event.get("wave", 0)) for event in events), default=0),
        pending_plans=pending_plans, pending_wave=pending_wave,
        scores_by_persona=scores, stop_history=history,
        repaired_partial_wave=repaired,
    )
