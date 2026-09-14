"""Build and validate immutable run metadata without storing API secrets."""
from __future__ import annotations

import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ExperimentManifest(BaseModel):
    schema_version: int = 1
    run_id: str
    task_id: str
    created_at: str
    strategy: str
    budget: dict[str, int | float] = Field(default_factory=dict)
    execution: dict[str, int | float] = Field(default_factory=dict)
    models: dict[str, dict[str, Any]] = Field(default_factory=dict)
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    source_hash: str = ""
    git_commit: str | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def artifact_hashes(task_dir: str | Path) -> dict[str, str]:
    """Hash task inputs in stable relative-path order."""
    task_dir = Path(task_dir)
    paths = []
    for name in ("task.yaml", "flow.yaml", "rubrics.yaml", "sampling.yaml"):
        path = task_dir / name
        if path.is_file():
            paths.append(path)
    persona_dir = task_dir / "personas"
    if persona_dir.is_dir():
        paths.extend(sorted(persona_dir.glob("*.yaml")))
    return {str(path.relative_to(task_dir)): _sha256(path) for path in sorted(paths)}


def _git_commit(repo_root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root,
            capture_output=True, text=True, check=True, timeout=2)
        return proc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def source_hash(repo_root: str | Path) -> str:
    """Fingerprint Python runtime sources, including uncommitted changes."""
    repo_root = Path(repo_root)
    source_root = repo_root / "src" / "claw_eval"
    digest = hashlib.sha256()
    if not source_root.is_dir():
        return ""
    for path in sorted(source_root.rglob("*.py")):
        relative = path.relative_to(repo_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _model_manifest(cfg: dict) -> dict[str, dict[str, Any]]:
    # Provider credentials are deliberately excluded. Only evaluation-affecting
    # model parameters are persisted.
    out = {}
    for role in ("sut", "simulator", "judge"):
        value = cfg.get(role, {})
        out[role] = {
            key: value.get(key) for key in
            ("model", "temperature", "reasoning_effort") if key in value
        }
    return out


def build_manifest(*, repo_root: str | Path, task_dir: str | Path,
                   run_id: str, task_id: str, strategy: str, total: int,
                   trials: int, concurrency: int, batch_size: int,
                   coverage_target: float, patience: int, cfg: dict) -> ExperimentManifest:
    return ExperimentManifest(
        run_id=run_id,
        task_id=task_id,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        strategy=strategy,
        budget={"total": total, "trials": trials},
        execution={
            "concurrency": concurrency, "batch_size": batch_size,
            "coverage_target": coverage_target, "patience": patience,
        },
        models=_model_manifest(cfg),
        artifact_hashes=artifact_hashes(task_dir),
        source_hash=source_hash(repo_root),
        git_commit=_git_commit(Path(repo_root)),
    )


def save_manifest(manifest: ExperimentManifest, path: str | Path) -> Path:
    from .storage import atomic_write_json
    return atomic_write_json(path, manifest.model_dump())


def load_manifest(path: str | Path) -> ExperimentManifest:
    return ExperimentManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))


def validate_resume_manifest(old: ExperimentManifest,
                             current: ExperimentManifest) -> None:
    """Reject changes that would mix incompatible cases in one run."""
    fields = ("run_id", "task_id", "strategy", "budget", "models",
              "artifact_hashes", "source_hash")
    changed = [field for field in fields
               if getattr(old, field) != getattr(current, field)]
    # concurrency and batch size may change safely at a wave boundary. Stopping
    # thresholds may also be deliberately adjusted when resuming.
    if changed:
        raise ValueError("resume manifest mismatch: " + ", ".join(changed))
