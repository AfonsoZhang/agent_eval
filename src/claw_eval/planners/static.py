"""Adapter that emits an existing allocation in deterministic waves."""
from __future__ import annotations

from collections.abc import Iterable

from .models import TrialPlan


class StaticPlanner:
    def __init__(self, pairs: Iterable[tuple[str, int]], reason: str = "static"):
        self._remaining = list(pairs)
        self.reason = reason

    @property
    def exhausted(self) -> bool:
        return not self._remaining

    def propose(self, n: int) -> list[TrialPlan]:
        n = max(0, n)
        selected, self._remaining = self._remaining[:n], self._remaining[n:]
        return [TrialPlan(persona_id=persona_id, trial_index=trial_index,
                          selection_reason=self.reason)
                for persona_id, trial_index in selected]
