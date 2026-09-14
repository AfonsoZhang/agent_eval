from __future__ import annotations

from pydantic import BaseModel, Field


class TrialPlan(BaseModel):
    persona_id: str
    trial_index: int
    target_atoms: list[str] = Field(default_factory=list)
    selection_reason: str = ""
    planner_score: float | None = None
