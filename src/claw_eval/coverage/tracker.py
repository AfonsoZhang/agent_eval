"""Accumulate case-level coverage without mutating source results."""
from __future__ import annotations

from .models import CaseCoverage, CoverageCatalog, CoverageSnapshot


class CoverageTracker:
    def __init__(self, catalog: CoverageCatalog):
        self.catalog = catalog
        self._hit_counts: dict[str, int] = {}
        self._first_trace_ids: dict[str, str] = {}
        self._completed_cases = 0

    def update(self, case: CaseCoverage) -> list[str]:
        """Record a case and return catalog atoms covered for the first time."""
        catalog_ids = self.catalog.by_id()
        new_atoms: list[str] = []
        for atom_id in dict.fromkeys(case.atom_ids):
            if atom_id not in catalog_ids:
                continue
            if self._hit_counts.get(atom_id, 0) == 0:
                new_atoms.append(atom_id)
                if case.trace_id:
                    self._first_trace_ids[atom_id] = case.trace_id
            self._hit_counts[atom_id] = self._hit_counts.get(atom_id, 0) + 1
        self._completed_cases += 1
        return sorted(new_atoms)

    def snapshot(self) -> CoverageSnapshot:
        atoms = self.catalog.by_id()
        covered = set(self._hit_counts) & set(atoms)
        total_weight = sum(atom.weight for atom in atoms.values())
        covered_weight = sum(atoms[atom_id].weight for atom_id in covered)
        ratio = covered_weight / total_weight if total_weight else 0.0

        def source_metrics(source: str) -> tuple[int, int, float, list[str]]:
            source_ids = {atom_id for atom_id, atom in atoms.items()
                          if atom.source == source}
            source_covered = covered & source_ids
            source_total_weight = sum(atoms[atom_id].weight for atom_id in source_ids)
            source_covered_weight = sum(
                atoms[atom_id].weight for atom_id in source_covered)
            source_ratio = (source_covered_weight / source_total_weight
                            if source_total_weight else 0.0)
            return (len(source_ids), len(source_covered), round(source_ratio, 6),
                    sorted(source_ids - source_covered))

        observed = source_metrics("observed")
        declared = source_metrics("declared")
        return CoverageSnapshot(
            completed_cases=self._completed_cases,
            total_atoms=len(atoms),
            covered_atoms=len(covered),
            weighted_coverage=round(ratio, 6),
            observed_total_atoms=observed[0],
            observed_covered_atoms=observed[1],
            observed_weighted_coverage=observed[2],
            declared_total_atoms=declared[0],
            declared_covered_atoms=declared[1],
            declared_weighted_coverage=declared[2],
            hit_counts=dict(sorted(self._hit_counts.items())),
            first_trace_ids=dict(sorted(self._first_trace_ids.items())),
            uncovered_atoms=sorted(set(atoms) - covered),
            observed_uncovered_atoms=observed[3],
            declared_uncovered_atoms=declared[3],
        )
