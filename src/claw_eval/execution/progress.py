"""Structured, adapter-neutral progress events for evaluation runs."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Literal

from pydantic import BaseModel, Field


class ExecutionEvent(BaseModel):
    kind: Literal["run_started", "wave_planned", "case_finished", "run_finished"]
    run_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    wave: int | None = None
    persona_id: str | None = None
    trial_index: int | None = None
    status: str | None = None
    completed_cases: int | None = None
    total_cases: int | None = None
    details: dict[str, Any] = Field(default_factory=dict)


ProgressSink = Callable[[ExecutionEvent], None]
_SINK: ContextVar[ProgressSink | None] = ContextVar("execution_progress_sink", default=None)


def emit_progress(event: ExecutionEvent) -> None:
    sink = _SINK.get()
    if sink is not None:
        sink(event)


@contextmanager
def progress_sink(sink: ProgressSink | None) -> Iterator[None]:
    token = _SINK.set(sink)
    try:
        yield
    finally:
        _SINK.reset(token)
