"""Deterministic UCB planner targeting uncovered declared coverage atoms."""
from __future__ import annotations

import math

from ..coverage.models import CoverageCatalog
from .models import TrialPlan


class CoverageUCBPlanner:
    """Select persona scripts using observed gain, exploration and target relevance.

    The planner only consumes coverage atom IDs. It is independent of model calls,
    thread completion order and trace persistence.
    """

    def __init__(self, candidate_atoms: dict[str, set[str]],
                 catalog: CoverageCatalog, budget: int,
                 alpha: float = 1.0, beta: float = 1.0):
        if budget < 0:
            raise ValueError("budget must be non-negative")
        self.weights = {atom.id: atom.weight for atom in catalog.atoms}
        self.candidate_atoms = {
            key: set(value) & set(self.weights)
            for key, value in sorted(candidate_atoms.items())
        }
        self.budget = budget
        self.alpha = alpha
        self.beta = beta
        self.pulls = {key: 0 for key in self.candidate_atoms}
        self.total_gain = {key: 0.0 for key in self.candidate_atoms}
        self.covered: set[str] = set()
        self.planned = 0

    @property
    def exhausted(self) -> bool:
        return self.planned >= self.budget or not self.candidate_atoms

    def _score(self, candidate: str) -> float:
        pulls = self.pulls[candidate]
        if pulls == 0:
            return float("inf")
        mean_gain = self.total_gain[candidate] / pulls
        exploration = self.alpha * math.sqrt(
            math.log(sum(self.pulls.values()) + 1) / pulls)
        uncovered = self.candidate_atoms[candidate] - self.covered
        relevance = sum(self.weights.get(atom_id, 1.0) for atom_id in uncovered)
        return mean_gain + exploration + self.beta * relevance

    def propose(self, n: int) -> list[TrialPlan]:
        limit = min(max(0, n), self.budget - self.planned)
        plans: list[TrialPlan] = []
        # Reserve pulls inside the wave so a large wave explores distinct arms.
        for _ in range(limit):
            candidate = max(self.candidate_atoms,
                            key=lambda key: (self._score(key), -self.pulls[key], key))
            score = self._score(candidate)
            trial_index = self.pulls[candidate]
            self.pulls[candidate] += 1
            self.planned += 1
            targets = sorted(self.candidate_atoms[candidate] - self.covered)
            plans.append(TrialPlan(
                persona_id=candidate,
                trial_index=trial_index,
                target_atoms=targets,
                selection_reason="warmup" if score == float("inf") else "coverage_ucb",
                planner_score=None if score == float("inf") else round(score, 6),
            ))
        return plans

    def observe(self, persona_id: str, new_atom_ids: list[str]) -> float:
        gain = sum(self.weights.get(atom_id, 1.0) for atom_id in set(new_atom_ids))
        self.total_gain[persona_id] += gain
        self.covered.update(new_atom_ids)
        return gain
