"""Offline equal-budget comparison of declared script paths, without model calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..coverage import CaseCoverage, CoverageTracker
from ..execution.planning import prepare_batch_plan
from ..execution.session import candidate_coverage_atoms, load_coverage_inputs
from ..planners import CoverageUCBPlanner, StaticPlanner


def compare(task_dir: Path, budget: int) -> dict:
    if budget <= 0:
        raise ValueError("budget must be positive")
    # No rubric observations, simulated actions or invented traces are scored.
    scripts, catalog = load_coverage_inputs(task_dir, [])
    if len({s.id for s in scripts}) != len(scripts):
        raise ValueError("Duplicate persona IDs")
    paths = {s.id: {a for a in candidate_coverage_atoms(s) if a.startswith("declared:")}
             for s in scripts}
    options = dict(task_dir=task_dir, run_id="compare-plans", total=budget)
    fixed = prepare_batch_plan(**options, strategy="static")
    adaptive = prepare_batch_plan(**options, strategy="coverage-ucb")
    if not adaptive.names or set(adaptive.names) - set(paths):
        raise ValueError("Each positive sampling weight needs a corresponding script")
    if not any(a.source == "declared" for a in catalog.atoms):
        raise ValueError("Task has no declared coverage")
    planners = {
        "static": StaticPlanner(fixed.pairs),
        "coverage-ucb": CoverageUCBPlanner(
            {key: paths[key] for key in adaptive.names}, catalog, budget=budget),
    }
    result = {"budget": budget, "eligible": adaptive.names}
    for name, planner in planners.items():
        tracker = CoverageTracker(catalog)
        selections = []
        # Propose one trial at a time so feedback is visible before the next pull.
        for i in range(budget):
            plan, = planner.propose(1)
            selections.append(plan.persona_id)
            gains = tracker.update(CaseCoverage(
                trace_id=f"plan-{i}", atom_ids=sorted(paths[plan.persona_id])))
            if isinstance(planner, CoverageUCBPlanner):
                planner.observe(plan.persona_id, gains)
        snapshot = tracker.snapshot()
        result[name] = {
            "selections": selections,
            "covered": snapshot.declared_covered_atoms,
            "total": snapshot.declared_total_atoms,
            "weighted_coverage": snapshot.declared_weighted_coverage,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_dir", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=[3, 5, 7, 14])
    args = parser.parse_args()
    try:
        rows = [compare(args.task_dir, n) for n in args.budgets]
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
