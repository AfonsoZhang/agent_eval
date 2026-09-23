"""Stable, serialisable models used by coverage extraction and planning."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


CoverageKind = Literal[
    "flow_node", "flow_edge", "rubric_trigger", "probe", "interaction",
    "node_opportunity", "node_action",
]
EvidenceSource = Literal["observed", "declared"]


class CoverageAtom(BaseModel):
    """One independently countable coverage target."""

    kind: CoverageKind
    key: str
    weight: float = 1.0
    source: EvidenceSource = "observed"

    @property
    def id(self) -> str:
        return f"{self.source}:{self.kind}:{self.key}"


class CoverageCatalog(BaseModel):
    """The denominator for a coverage measurement."""

    atoms: list[CoverageAtom] = Field(default_factory=list)

    def by_id(self) -> dict[str, CoverageAtom]:
        return {atom.id: atom for atom in self.atoms}


class CaseCoverage(BaseModel):
    """Coverage evidence extracted from one completed case."""

    trace_id: str = ""
    atom_ids: list[str] = Field(default_factory=list)
    evidence_turns: dict[str, list[int]] = Field(default_factory=dict)


class CoverageSnapshot(BaseModel):
    """Cumulative coverage after zero or more cases."""

    completed_cases: int = 0
    total_atoms: int = 0
    covered_atoms: int = 0
    weighted_coverage: float = 0.0
    observed_total_atoms: int = 0
    observed_covered_atoms: int = 0
    observed_weighted_coverage: float = 0.0
    declared_total_atoms: int = 0
    declared_covered_atoms: int = 0
    declared_weighted_coverage: float = 0.0
    hit_counts: dict[str, int] = Field(default_factory=dict)
    first_trace_ids: dict[str, str] = Field(default_factory=dict)
    uncovered_atoms: list[str] = Field(default_factory=list)
    observed_uncovered_atoms: list[str] = Field(default_factory=list)
    declared_uncovered_atoms: list[str] = Field(default_factory=list)
