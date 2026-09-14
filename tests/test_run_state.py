import pytest

from claw_eval.execution.state import (
    RunStatus, final_run_status, load_run_state, transition_run_state,
)


def test_run_state_valid_lifecycle_is_persisted(tmp_path):
    path = tmp_path / "run_state.json"
    transition_run_state(path, run_id="r", status=RunStatus.RUNNING,
                         expected_cases=2)
    transition_run_state(path, run_id="r", status=RunStatus.CANCELLING,
                         completed_cases=1, expected_cases=2)
    transition_run_state(path, run_id="r", status=RunStatus.CANCELLED,
                         completed_cases=2, expected_cases=2,
                         stop_reason="cancelled")
    state = load_run_state(path)
    assert state.status is RunStatus.CANCELLED
    assert state.stop_reason == "cancelled"


def test_terminal_state_rejects_accidental_rewrite(tmp_path):
    path = tmp_path / "run_state.json"
    transition_run_state(path, run_id="r", status=RunStatus.RUNNING)
    transition_run_state(path, run_id="r", status=RunStatus.DONE)
    with pytest.raises(ValueError, match="done -> failed"):
        transition_run_state(path, run_id="r", status=RunStatus.FAILED)


def test_final_status_is_canonical():
    assert final_run_status(expected=2, succeeded=2, failures=0,
                            stop_reason="budget_exhausted") is RunStatus.DONE
    assert final_run_status(expected=2, succeeded=1, failures=1,
                            stop_reason="budget_exhausted") is RunStatus.PARTIAL
    assert final_run_status(expected=2, succeeded=0, failures=2,
                            stop_reason="budget_exhausted") is RunStatus.FAILED
    assert final_run_status(expected=2, succeeded=1, failures=0,
                            stop_reason="cancelled") is RunStatus.CANCELLED
