from __future__ import annotations

import json

from claw_eval.coverage import (
    CoverageAtom, CoverageCatalog, CaseCoverage, build_run_snapshot,
    load_case_coverage, save_case_coverage, save_run_snapshot,
)


def test_case_and_run_coverage_round_trip(tmp_path):
    catalog = CoverageCatalog(atoms=[
        CoverageAtom(kind="probe", key="p1", weight=2.0),
        CoverageAtom(kind="rubric_trigger", key="r1", weight=3.0),
    ])
    first = CaseCoverage(
        trace_id="trace-1", atom_ids=["observed:probe:p1"],
        evidence_turns={"observed:probe:p1": [3]},
    )
    second = CaseCoverage(
        trace_id="trace-2", atom_ids=["observed:probe:p1",
                                      "observed:rubric_trigger:r1"],
    )
    save_case_coverage(first, tmp_path / "b.coverage.json")
    save_case_coverage(second, tmp_path / "a.coverage.json")
    assert load_case_coverage(tmp_path / "b.coverage.json") == first

    snapshot = build_run_snapshot(tmp_path, catalog)
    assert snapshot.completed_cases == 2
    assert snapshot.weighted_coverage == 1.0
    assert snapshot.observed_weighted_coverage == 1.0
    assert snapshot.observed_covered_atoms == snapshot.observed_total_atoms == 2
    assert snapshot.declared_total_atoms == 0
    assert snapshot.declared_weighted_coverage == 0.0
    assert snapshot.hit_counts["observed:probe:p1"] == 2

    output = save_run_snapshot(snapshot, tmp_path / "coverage.json")
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["covered_atoms"] == 2
    assert saved["observed_weighted_coverage"] == 1.0


def test_run_snapshot_ignores_aggregate_coverage_file(tmp_path):
    catalog = CoverageCatalog(atoms=[CoverageAtom(kind="probe", key="p1")])
    save_run_snapshot(build_run_snapshot(tmp_path, catalog), tmp_path / "coverage.json")
    snapshot = build_run_snapshot(tmp_path, catalog)
    assert snapshot.completed_cases == 0
