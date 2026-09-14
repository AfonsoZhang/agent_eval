"""Replay persisted adaptive-planner events after an interrupted run."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from .coverage_ucb import CoverageUCBPlanner


def replay_ucb_events(planner: CoverageUCBPlanner,
                      events: list[dict[str, Any]]) -> int:
    """Restore planner state, validating that history matches deterministically."""
    waves: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if ("wave" in event and "persona_id" in event
                and event.get("event") not in {"planner_end", "wave_planned"}):
            waves[int(event["wave"])].append(event)

    restored = 0
    for wave_number in sorted(waves):
        persisted = waves[wave_number]
        plans = planner.propose(len(persisted))
        expected = [(plan.persona_id, plan.trial_index) for plan in plans]
        actual = [(str(event["persona_id"]), int(event["trial_index"]))
                  for event in persisted]
        if expected != actual:
            raise ValueError(
                f"planner history diverged at wave {wave_number}: "
                f"expected {expected}, got {actual}")
        for event in persisted:
            planner.observe(str(event["persona_id"]),
                            list(event.get("new_atoms") or []))
            restored += 1
    return restored
