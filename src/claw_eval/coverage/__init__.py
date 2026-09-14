"""Coverage accounting for dialogue-agent evaluation runs."""

from .catalog import build_catalog
from .extractor import extract_case_coverage, infer_flow_observations
from .io import build_run_snapshot, load_case_coverage, save_case_coverage, save_run_snapshot
from .models import CoverageAtom, CoverageCatalog, CoverageSnapshot, CaseCoverage
from .tracker import CoverageTracker

__all__ = [
    "CoverageAtom",
    "CoverageCatalog",
    "CoverageSnapshot",
    "CaseCoverage",
    "CoverageTracker",
    "build_catalog",
    "extract_case_coverage", "infer_flow_observations",
    "build_run_snapshot",
    "load_case_coverage",
    "save_case_coverage",
    "save_run_snapshot",
]
