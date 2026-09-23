"""Application-layer execution contracts shared by CLI and API adapters."""

from .batch import BatchRunRequest, BatchRunResult, execute_batch
from .progress import ExecutionEvent, ProgressSink
from .planning import PreparedBatchPlan, prepare_batch_plan, stable_seed
from .recovery import RecoveryState, recover_adaptive_run
from .wave import WaveExecutionResult, WaveExecutor
from .session import (
    RunSession, completion_status, finish_run_history, initialize_run_session,
    start_run_history,
)
from .runtime import (
    configure_provider, load_models_config, make_judge, run_one_trial, step_config,
    step_endpoint_warnings,
)
from .control import CancellationToken
from .state import (
    RunState, RunStatus, final_run_status, load_run_state, transition_run_state,
)

__all__ = [
    "BatchRunRequest", "BatchRunResult", "ExecutionEvent", "ProgressSink",
    "execute_batch",
    "PreparedBatchPlan", "prepare_batch_plan", "stable_seed",
    "RecoveryState", "recover_adaptive_run",
    "WaveExecutionResult", "WaveExecutor",
    "RunSession", "completion_status", "initialize_run_session",
    "start_run_history", "finish_run_history",
    "configure_provider", "load_models_config", "make_judge", "run_one_trial",
    "step_config", "step_endpoint_warnings",
    "CancellationToken",
    "RunState", "RunStatus", "final_run_status", "load_run_state",
    "transition_run_state",
]
