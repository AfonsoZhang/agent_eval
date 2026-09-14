"""Canonical run statuses and crash-safe lifecycle state."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from ..experiment import atomic_write_json


class RunStatus(str, Enum):
    RUNNING = "running"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    DONE = "done"


_ALLOWED = {
    RunStatus.RUNNING: {
        RunStatus.RUNNING, RunStatus.PARTIAL, RunStatus.FAILED,
        RunStatus.CANCELLING, RunStatus.CANCELLED, RunStatus.DONE,
    },
    RunStatus.CANCELLING: {
        RunStatus.CANCELLING, RunStatus.PARTIAL, RunStatus.FAILED,
        RunStatus.CANCELLED, RunStatus.DONE,
    },
    RunStatus.PARTIAL: set(),
    RunStatus.FAILED: set(),
    RunStatus.CANCELLED: {RunStatus.RUNNING},  # explicit resume
    RunStatus.DONE: set(),
}


class RunState(BaseModel):
    run_id: str
    status: RunStatus
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    completed_cases: int = 0
    expected_cases: int = 0
    failures: int = 0
    stop_reason: str | None = None


def load_run_state(path: str | Path) -> RunState:
    return RunState.model_validate_json(Path(path).read_text(encoding="utf-8"))


def save_run_state(state: RunState, path: str | Path) -> Path:
    return atomic_write_json(path, state.model_dump(mode="json"))


def transition_run_state(path: str | Path, *, run_id: str, status: RunStatus,
                         completed_cases: int = 0, expected_cases: int = 0,
                         failures: int = 0, stop_reason: str | None = None
                         ) -> RunState:
    path = Path(path)
    if path.exists():
        previous = load_run_state(path)
        if status not in _ALLOWED[previous.status]:
            raise ValueError(
                f"invalid run status transition: {previous.status.value} -> {status.value}")
    state = RunState(
        run_id=run_id, status=status, completed_cases=completed_cases,
        expected_cases=expected_cases, failures=failures,
        stop_reason=stop_reason,
    )
    save_run_state(state, path)
    return state


def final_run_status(*, expected: int, succeeded: int, failures: int,
                     stop_reason: str) -> RunStatus:
    if stop_reason == "cancelled":
        return RunStatus.CANCELLED
    if failures == 0 and expected > 0 and succeeded == expected:
        return RunStatus.DONE
    if succeeded == 0:
        return RunStatus.FAILED
    return RunStatus.PARTIAL
