"""Build a deterministic coverage denominator from reviewed task artifacts."""
from __future__ import annotations

from collections.abc import Iterable

from ..models.flow import FlowDiagram
from ..models.persona import PersonaScript
from ..models.rubric import Rubric
from .models import CoverageAtom, CoverageCatalog
from .node_labeler import NodeDefinitions


def build_catalog(flow: FlowDiagram | None, rubrics: Iterable[Rubric],
                  scripts: Iterable[PersonaScript],
                  node_defs: NodeDefinitions | None = None) -> CoverageCatalog:
    atoms: dict[str, CoverageAtom] = {}
    script_list = list(scripts)
    rubric_list = list(rubrics)
    rubric_ids = {rubric.id for rubric in rubric_list}
    has_state_flow = any(script.states for script in script_list)
    has_declared_flow = any(script.covers_flow_nodes for script in script_list)

    def add(atom: CoverageAtom) -> None:
        atoms.setdefault(atom.id, atom)

    if flow is not None:
        labelled_nodes = ({node.flow_node for node in node_defs.nodes}
                          if node_defs is not None else set())
        observable_nodes = {
            node.id for node in flow.nodes
            if has_state_flow or node.id in labelled_nodes
            or (node_defs is None and node.rubric and node.rubric in rubric_ids)
        }
        for node in flow.nodes:
            # v1 emits simulator state directly; v2 derives observations from
            # rubric evidence. Both modes therefore share the observed denominator.
            if node.id in observable_nodes:
                add(CoverageAtom(kind="flow_node", key=node.id, source="observed"))
            if has_declared_flow:
                add(CoverageAtom(kind="flow_node", key=node.id, source="declared"))
        for edge in flow.edges:
            if len(edge) == 2:
                key = f"{edge[0]}->{edge[1]}"
                if edge[0] in observable_nodes and edge[1] in observable_nodes:
                    add(CoverageAtom(kind="flow_edge", key=key,
                                     source="observed", weight=1.5))
                if has_declared_flow:
                    add(CoverageAtom(kind="flow_edge", key=key,
                                     source="declared", weight=1.5))

    if node_defs is not None:
        for node in node_defs.nodes:
            add(CoverageAtom(kind=f"node_{node.kind}", key=node.flow_node,
                             source="observed"))

    for rubric in rubric_list:
        if rubric.trigger is not None:
            weight = 3.0 if rubric.is_safety else 2.0
            add(CoverageAtom(kind="rubric_trigger", key=rubric.id,
                             weight=weight))

    for script in script_list:
        for probe in script.probes:
            add(CoverageAtom(kind="probe", key=probe.id, weight=2.0))
        for node_id in script.covers_flow_nodes:
            add(CoverageAtom(kind="interaction", key=f"{script.id}|{node_id}",
                             source="declared"))

    return CoverageCatalog(atoms=sorted(atoms.values(), key=lambda atom: atom.id))
