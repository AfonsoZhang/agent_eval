"""Deterministically extract coverage evidence from a trace and its result."""
from __future__ import annotations

from ..models.persona import Persona
from ..models.flow import FlowDiagram
from ..models.trace import GradingResult, TraceMessage
from .models import CaseCoverage


def extract_case_coverage(start: dict, messages: list[TraceMessage],
                          result: GradingResult,
                          persona: Persona | None = None,
                          trigger_rubric_ids: set[str] | None = None,
                          flow: FlowDiagram | None = None) -> CaseCoverage:
    hits: dict[str, set[int]] = {}

    def hit(atom_id: str, turn: int | None = None) -> None:
        turns = hits.setdefault(atom_id, set())
        if turn is not None:
            turns.add(turn)

    user_states: list[tuple[str, int]] = []
    for message in messages:
        if message.role == "user" and message.state and message.state != "scenario":
            user_states.append((message.state, message.turn))
            hit(f"observed:flow_node:{message.state}", message.turn)
        if message.is_probe and message.probe_id:
            hit(f"observed:probe:{message.probe_id}", message.turn)

    for (source, _), (target, turn) in zip(user_states, user_states[1:]):
        hit(f"observed:flow_edge:{source}->{target}", turn)

    for score in result.rubric_scores:
        eligible = (trigger_rubric_ids is None
                    or score.rubric_id in trigger_rubric_ids)
        if score.triggered and eligible:
            hit(f"observed:rubric_trigger:{score.rubric_id}", score.evidence_turn)

    if flow is not None:
        observations = infer_flow_observations(flow, result)
        for observation in observations:
            hit(f"observed:flow_node:{observation['node_id']}",
                observation.get("evidence_turn"))
        evidenced = [item for item in observations
                     if item.get("evidence_turn") is not None]
        allowed_edges = {tuple(edge) for edge in flow.edges if len(edge) == 2}
        for source, target in zip(evidenced, evidenced[1:]):
            edge = (source["node_id"], target["node_id"])
            if edge in allowed_edges:
                hit(f"observed:flow_edge:{edge[0]}->{edge[1]}",
                    target["evidence_turn"])

    # v2 scenarios expose intended path coverage only. Keep it separate from
    # observed evidence so reports and planners cannot accidentally overclaim it.
    if persona is not None:
        script_id = persona.script_id or result.script_id or persona.id
        for node_id in persona.covers_flow_nodes:
            hit(f"declared:flow_node:{node_id}")
            hit(f"declared:interaction:{script_id}|{node_id}")
        declared_nodes = persona.covers_flow_nodes
        for source, target in zip(declared_nodes, declared_nodes[1:]):
            hit(f"declared:flow_edge:{source}->{target}")

    return CaseCoverage(
        trace_id=str(start.get("trace_id", "")),
        atom_ids=sorted(hits),
        evidence_turns={key: sorted(turns) for key, turns in sorted(hits.items())},
    )


def infer_flow_observations(flow: FlowDiagram,
                            result: GradingResult) -> list[dict]:
    """Map positive rubric evidence to flow nodes without inventing order."""
    nodes_by_rubric: dict[str, list[str]] = {}
    for node in flow.nodes:
        if node.rubric:
            nodes_by_rubric.setdefault(node.rubric, []).append(node.id)
    observations = []
    for score in result.rubric_scores:
        if not score.triggered or score.score <= 0:
            continue
        for node_id in nodes_by_rubric.get(score.rubric_id, []):
            observations.append({
                "node_id": node_id, "rubric_id": score.rubric_id,
                "evidence_turn": score.evidence_turn,
                "score": score.score, "method": score.method,
            })
    return sorted(observations, key=lambda item: (
        item["evidence_turn"] is None,
        item["evidence_turn"] if item["evidence_turn"] is not None else 0,
        item["node_id"],
    ))
