"""Persistence helpers for case and run coverage artifacts."""
from __future__ import annotations

from pathlib import Path

from .models import CaseCoverage, CoverageCatalog, CoverageSnapshot
from .tracker import CoverageTracker


def save_case_coverage(case: CaseCoverage, path: str | Path) -> Path:
    from ..experiment.storage import atomic_write_json
    return atomic_write_json(path, case.model_dump())


def load_case_coverage(path: str | Path) -> CaseCoverage:
    return CaseCoverage.model_validate_json(Path(path).read_text(encoding="utf-8"))


def build_run_snapshot(run_dir: str | Path,
                       catalog: CoverageCatalog) -> CoverageSnapshot:
    tracker = CoverageTracker(catalog)
    for path in sorted(Path(run_dir).glob("*.coverage.json")):
        tracker.update(load_case_coverage(path))
    return tracker.snapshot()


def save_run_snapshot(snapshot: CoverageSnapshot, path: str | Path) -> Path:
    from ..experiment.storage import atomic_write_json
    return atomic_write_json(path, snapshot.model_dump())
