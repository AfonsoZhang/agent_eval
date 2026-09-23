"""Run lifecycle setup and history persistence for batch execution."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..coverage import CoverageCatalog, CoverageTracker, build_catalog
from ..experiment import (
    build_manifest, load_manifest, rewrite_jsonl, save_manifest,
    validate_resume_manifest,
)
from ..models.flow import load_flow
from ..models.persona import PersonaScript
from ..planners import CoverageUCBPlanner, StaticPlanner
from .planning import PreparedBatchPlan
from .recovery import RecoveryState, recover_adaptive_run
from .state import RunStatus


def candidate_coverage_atoms(script: PersonaScript) -> set[str]:
    atoms = {f"declared:flow_node:{node}" for node in script.covers_flow_nodes}
    atoms.update(f"declared:flow_edge:{source}->{target}"
                 for source, target in zip(script.covers_flow_nodes,
                                           script.covers_flow_nodes[1:]))
    atoms.update(f"declared:interaction:{script.id}|{node}"
                 for node in script.covers_flow_nodes)
    atoms.update(f"observed:probe:{probe.id}" for probe in script.probes)
    return atoms


def load_coverage_inputs(task_dir: Path, rubrics: list[Any]
                         ) -> tuple[list[PersonaScript], CoverageCatalog]:
    scripts = [PersonaScript.model_validate(yaml.safe_load(path.read_text()))
               for path in sorted((task_dir / "personas").glob("*.yaml"))]
    return scripts, build_catalog(load_flow(task_dir / "flow.yaml"), rubrics, scripts)


@dataclass
class RunSession:
    run_dir: Path
    planner: Any
    coverage_catalog: CoverageCatalog
    coverage_tracker: CoverageTracker
    scores_by_persona: dict[str, list[float]]
    recovery: RecoveryState | None = None


def initialize_run_session(
    *, repo_root: str | Path, task_dir: str | Path, task_id: str,
    run_id: str, strategy: str, prepared: PreparedBatchPlan,
    total: int, trials: int, concurrency: int, batch_size: int,
    coverage_target: float, patience: int, cfg: dict[str, Any], resume: bool,
    rubrics: list[Any], prompt_variant: str | None = None,
    prompt_sha256: str = "",
) -> RunSession:
    repo_root, task_dir = Path(repo_root), Path(task_dir)
    run_dir = repo_root / "traces" / run_id
    manifest_path = run_dir / "manifest.json"
    manifest = build_manifest(
        repo_root=repo_root, task_dir=task_dir, run_id=run_id, task_id=task_id,
        strategy=strategy, total=total, trials=trials, concurrency=concurrency,
        batch_size=batch_size, coverage_target=coverage_target,
        patience=patience, cfg=cfg, prompt_variant=prompt_variant,
        prompt_sha256=prompt_sha256,
    )
    if resume:
        if not manifest_path.exists():
            raise ValueError(f"找不到实验 manifest: {manifest_path}")
        validate_resume_manifest(load_manifest(manifest_path), manifest)
    else:
        save_manifest(manifest, manifest_path)

    scripts, catalog = load_coverage_inputs(task_dir, rubrics)
    tracker = CoverageTracker(catalog)
    if strategy == "coverage-ucb":
        allowed = set(prepared.names)
        candidates = {script.id: candidate_coverage_atoms(script)
                      for script in scripts if script.id in allowed}
        if not candidates:
            raise ValueError("coverage-ucb 没有可用的 Persona 候选")
        planner = CoverageUCBPlanner(candidates, catalog, budget=total)
    else:
        planner = StaticPlanner(prepared.pairs, reason="static_allocation")

    scores = {name: [] for name in prepared.names}
    recovery = None
    ledger = run_dir / "planner_events.jsonl"
    if resume:
        recovery = recover_adaptive_run(
            run_dir=run_dir, task_id=task_id, planner=planner,
            coverage_tracker=tracker, persona_ids=prepared.names,
        )
        scores = recovery.scores_by_persona
    else:
        rewrite_jsonl(ledger, [])
    return RunSession(
        run_dir=run_dir, planner=planner, coverage_catalog=catalog,
        coverage_tracker=tracker, scores_by_persona=scores, recovery=recovery,
    )


def completion_status(expected: int, succeeded: int) -> str:
    if expected > 0 and succeeded == expected:
        return "done"
    if succeeded == 0:
        return "failed"
    return "partial"


def start_run_history(*, run_id: str, task_id: str, task_dir: Path,
                      params: dict[str, Any], resume: bool) -> str | None:
    """Best-effort history indexing; artifacts remain authoritative on failure."""
    if resume:
        return None
    try:
        from ..db import append_run
        from ..task_gen.versioning import current_version_label
        append_run(run_id, task_id, params,
                   agent_version=current_version_label(task_dir))
    except Exception as exc:  # noqa: BLE001
        return str(exc)
    return None


def finish_run_history(*, run_id: str, expected: int, scores: list[float],
                       failures: list[str], total_cases: int,
                       status: RunStatus | None = None) -> str | None:
    try:
        from ..db import update_run
        from ..graders.scoring import PASS_THRESHOLD
        succeeded = len(scores)
        update_run(
            run_id, status=(status.value if status else
                            completion_status(expected, succeeded)),
            n_results=succeeded,
            pass_rate=(sum(score >= PASS_THRESHOLD for score in scores) / succeeded
                       if succeeded else 0.0),
            task_score_avg=(sum(scores) / succeeded if succeeded else 0.0),
            note=((f"{len(failures)}/{total_cases} cases failed; "
                   + " | ".join(failures[:3]))[:1000] if failures else ""),
        )
    except Exception as exc:  # noqa: BLE001
        return str(exc)
    return None
