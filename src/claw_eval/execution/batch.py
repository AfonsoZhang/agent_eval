"""Stable application boundary for batch evaluation runs."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from .progress import ProgressSink, progress_sink
from .control import CancellationToken
from .state import RunStatus, transition_run_state


class BatchRunRequest(BaseModel):
    task: str
    run_id: str
    total: int = Field(default=0, ge=0)
    trials: int = Field(default=1, ge=1)
    personas: str = ""
    config: str | None = None
    no_judge: bool = False
    no_judge_cache: bool = False
    concurrency: int = Field(default=0, ge=0)
    batch_size: int = Field(default=0, ge=0)
    strategy: Literal["static", "coverage-ucb"] = "static"
    coverage_target: float = Field(default=1.0, gt=0.0, le=1.0)
    patience: int = Field(default=0, ge=0)
    resume: bool = False
    dashboard_out: bool = True
    weights: dict[str, float] = Field(default_factory=dict)
    dimensions: dict[str, dict[str, float]] = Field(default_factory=dict)
    prompt_variant: str | None = None

    @model_validator(mode="after")
    def validate_strategy_contract(self):
        if self.strategy == "coverage-ucb" and self.total < 1:
            raise ValueError("coverage-ucb requires a positive total budget")
        if self.strategy == "coverage-ucb" and self.dimensions:
            raise ValueError("coverage-ucb does not support dynamic dimensions")
        if self.resume and not self.run_id:
            raise ValueError("resume requires run_id")
        return self

    def cli_kwargs(self) -> dict[str, Any]:
        """Translate the application contract at the legacy CLI-core boundary."""
        return {
            "task": self.task,
            "personas": self.personas,
            "trials": self.trials,
            "total": self.total,
            "config": self.config,
            "no_judge": self.no_judge,
            "no_judge_cache": self.no_judge_cache,
            "concurrency": self.concurrency,
            "batch_size": self.batch_size,
            "strategy": self.strategy,
            "coverage_target": self.coverage_target,
            "patience": self.patience,
            "resume": self.resume,
            "dashboard_out": self.dashboard_out,
            "label": self.run_id,
            "weights": (json.dumps(self.weights, ensure_ascii=False)
                        if self.weights and not self.dimensions else ""),
            "dimensions": (json.dumps(self.dimensions, ensure_ascii=False)
                           if self.dimensions else ""),
        }


class BatchRunResult(BaseModel):
    run_id: str
    run_dir: Path
    completed_cases: int = 0
    covered_atoms: int = 0
    total_atoms: int = 0
    weighted_coverage: float = 0.0
    observed_covered_atoms: int = 0
    observed_total_atoms: int = 0
    observed_coverage: float = 0.0
    declared_covered_atoms: int = 0
    declared_total_atoms: int = 0
    declared_coverage: float = 0.0
    scores_by_persona: dict[str, list[float]] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)
    stop_reason: str = "budget_exhausted"
    status: RunStatus = RunStatus.RUNNING


def execute_batch(
    request: BatchRunRequest,
    *,
    repo_root: str | Path | None = None,
    case_runner: Callable[..., float] | None = None,
    on_event: ProgressSink | None = None,
    log: Callable[[str], None] | None = None,
    cancellation: CancellationToken | None = None,
) -> BatchRunResult:
    """Execute a complete batch without depending on CLI or HTTP adapters."""
    import hashlib
    from datetime import datetime

    from ..coverage import build_run_snapshot, save_run_snapshot
    from ..graders import scoring
    from ..models.rubric import load_rubrics
    from ..models.task import TaskDefinition
    from ..models.variant import apply_prompt_variant, load_prompt_variant
    from ..planners import CoverageStopPolicy
    from .planning import prepare_batch_plan
    from .progress import ExecutionEvent, emit_progress
    from .runtime import (
        configure_provider, default_judge_cache_dir, load_models_config,
        make_judge, run_one_trial,
    )
    from .session import (
        finish_run_history, initialize_run_session, start_run_history,
    )
    from .wave import WaveExecutor

    output = log or (lambda message: None)
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[3]
    repo_root = Path(repo_root)
    task_dir = (Path(request.task) if Path(request.task).is_dir()
                else repo_root / "tasks" / request.task)
    task = TaskDefinition.from_yaml(task_dir / "task.yaml")
    if request.prompt_variant:
        variant = load_prompt_variant(task_dir, request.prompt_variant)
        task = apply_prompt_variant(task, variant)
    # Effective prompt actually handed to the SUT (post variant + variable
    # rendering) — hashed here once so it lands in the manifest regardless of
    # whether a variant was applied (no variant → hash of the full prompt).
    prompt_sha256 = hashlib.sha256(task.rendered_prompt().encode("utf-8")).hexdigest()
    rubrics = load_rubrics(task_dir / "rubrics.yaml")
    cfg = load_models_config(repo_root, request.config)
    warning = configure_provider(cfg)
    if warning:
        output(f"[warning] {warning}")
    judge_cache_dir = (None if request.no_judge_cache
                       else default_judge_cache_dir(repo_root))
    judge = None if request.no_judge else make_judge(cfg, cache_dir=judge_cache_dir)
    workers = request.concurrency or int(cfg.get("concurrency", 4))
    wave_size = request.batch_size or workers
    if wave_size <= 0:
        raise ValueError("batch_size must be positive")

    prepared = prepare_batch_plan(
        task_dir=task_dir, run_id=request.run_id, strategy=request.strategy,
        personas=request.personas, trials=request.trials, total=request.total,
        weights=request.weights, dimensions=request.dimensions,
    )
    if not prepared.pairs:
        raise ValueError("没有可运行的 case，请检查 persona、权重或 total")
    for warning in prepared.warnings:
        output(f"[warning] {warning}")

    with progress_sink(on_event):
        emit_progress(ExecutionEvent(
            kind="run_started", run_id=request.run_id,
            total_cases=len(prepared.pairs),
            details={"strategy": request.strategy, "task_id": task.task_id},
        ))
        session = initialize_run_session(
            repo_root=repo_root, task_dir=task_dir, task_id=task.task_id,
            run_id=request.run_id, strategy=request.strategy, prepared=prepared,
            total=request.total, trials=request.trials, concurrency=workers,
            batch_size=wave_size, coverage_target=request.coverage_target,
            patience=request.patience, cfg=cfg, resume=request.resume,
            rubrics=rubrics, prompt_variant=request.prompt_variant,
            prompt_sha256=prompt_sha256,
        )
        state_path = session.run_dir / "run_state.json"
        transition_run_state(
            state_path, run_id=request.run_id, status=RunStatus.RUNNING,
            expected_cases=len(prepared.pairs),
        )
        history_error = start_run_history(
            run_id=request.run_id, task_id=task.task_id, task_dir=task_dir,
            resume=request.resume, params=request.model_dump(mode="json"))
        if history_error:
            output(f"[warning] DB history unavailable: {history_error}")

        recovery = session.recovery
        if recovery:
            output(f"resume: restored {recovery.restored_cases} cases")
            if recovery.repaired_partial_wave:
                output("resume: repaired partial wave ledger")
        persona_map = {index: persona for index, persona in
                       enumerate(prepared.generated_personas)}

        def execute_case(plan):
            kwargs = dict(
                repo_root=repo_root, task_dir=task_dir, task=task,
                rubrics=rubrics, persona_name=plan.persona_id,
                trial_index=plan.trial_index, total_trials=request.trials,
                cfg=cfg, judge=judge, run_id=request.run_id,
                noise_overlay_kinds=prepared.noise_overlay_for_idx.get(
                    plan.trial_index),
                persona_override=persona_map.get(plan.trial_index), log=output,
                prompt_variant=request.prompt_variant,
            )
            return (case_runner or run_one_trial)(**kwargs)

        stop_policy = CoverageStopPolicy(
            target=request.coverage_target, patience=request.patience)
        if recovery:
            for old_coverage, old_gain in recovery.stop_history:
                stop_policy.observe(old_coverage, old_gain)
        execution = WaveExecutor(
            run_id=request.run_id, task_id=task.task_id,
            run_dir=session.run_dir, planner=session.planner,
            coverage_tracker=session.coverage_tracker, wave_size=wave_size,
            workers=workers, total_cases=len(prepared.pairs),
            adaptive=request.strategy == "coverage-ucb", stop_policy=stop_policy,
            run_trial=execute_case, scores_by_persona=session.scores_by_persona,
            resume=request.resume,
            completed_cases=recovery.completed_cases if recovery else 0,
            wave_number=recovery.wave_number if recovery else 0,
            pending_plans=recovery.pending_plans if recovery else None,
            log=output, cancellation=cancellation,
        ).run()
        all_scores = [score for scores in session.scores_by_persona.values()
                      for score in scores]
        finish_run_history(
            run_id=request.run_id,
            expected=getattr(session.planner, "planned", len(prepared.pairs)),
            scores=all_scores, failures=execution.failures,
            total_cases=len(prepared.pairs), status=execution.run_status,
        )
        snapshot = build_run_snapshot(session.run_dir, session.coverage_catalog)
        save_run_snapshot(snapshot, session.run_dir / "coverage.json")
        transition_run_state(
            state_path, run_id=request.run_id, status=execution.run_status,
            completed_cases=execution.completed_cases,
            expected_cases=getattr(session.planner, "planned", len(prepared.pairs)),
            failures=len(execution.failures), stop_reason=execution.stop_reason,
        )
        if request.dashboard_out:
            try:
                from ..report.builder import build_dashboard_from_dir
                build_dashboard_from_dir(repo_root / "traces", repo_root / "reports")
            except Exception as exc:  # noqa: BLE001
                output(f"[warning] dashboard generation failed: {exc}")

    return BatchRunResult(
        run_id=request.run_id, run_dir=session.run_dir,
        completed_cases=snapshot.completed_cases,
        covered_atoms=snapshot.covered_atoms, total_atoms=snapshot.total_atoms,
        weighted_coverage=snapshot.weighted_coverage,
        observed_covered_atoms=snapshot.observed_covered_atoms,
        observed_total_atoms=snapshot.observed_total_atoms,
        observed_coverage=snapshot.observed_weighted_coverage,
        declared_covered_atoms=snapshot.declared_covered_atoms,
        declared_total_atoms=snapshot.declared_total_atoms,
        declared_coverage=snapshot.declared_weighted_coverage,
        scores_by_persona=session.scores_by_persona,
        failures=execution.failures, stop_reason=execution.stop_reason,
        status=execution.run_status,
    )
