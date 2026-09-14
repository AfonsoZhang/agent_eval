import json

import pytest
from pydantic import ValidationError

from claw_eval.execution import BatchRunRequest, ExecutionEvent
from claw_eval.execution.progress import emit_progress, progress_sink


def test_batch_request_translates_adapter_values():
    request = BatchRunRequest(
        task="demo", run_id="run-1", total=3, strategy="coverage-ucb",
        batch_size=2, weights={"a": 1.0}, dashboard_out=False,
    )
    kwargs = request.cli_kwargs()
    assert kwargs["label"] == "run-1"
    assert kwargs["strategy"] == "coverage-ucb"
    assert json.loads(kwargs["weights"]) == {"a": 1.0}
    assert kwargs["dimensions"] == ""


def test_batch_request_rejects_invalid_adaptive_combinations():
    with pytest.raises(ValidationError, match="positive total budget"):
        BatchRunRequest(task="demo", run_id="x", strategy="coverage-ucb")
    with pytest.raises(ValidationError, match="dynamic dimensions"):
        BatchRunRequest(
            task="demo", run_id="x", total=1, strategy="coverage-ucb",
            dimensions={"attitude": {"busy": 1}},
        )


def test_progress_sink_is_reset_after_context():
    events = []
    with progress_sink(events.append):
        emit_progress(ExecutionEvent(kind="run_started", run_id="run-1"))
    emit_progress(ExecutionEvent(kind="run_finished", run_id="outside"))
    assert len(events) == 1
