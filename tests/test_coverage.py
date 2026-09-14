from __future__ import annotations

from claw_eval.coverage import (
    CaseCoverage, CoverageTracker, build_catalog, extract_case_coverage,
)
from claw_eval.models.flow import FlowDiagram, FlowNode
from claw_eval.models.persona import Persona, PersonaScript, ProbeConfig
from claw_eval.models.rubric import Rubric, TriggerSpec
from claw_eval.models.trace import DimensionScores, GradingResult, RubricScore, TraceMessage


def _result(triggered: bool = True) -> GradingResult:
    return GradingResult(
        task_id="task", persona_id="p", script_id="script",
        dimension_scores=DimensionScores(), task_score=1.0, passed=True,
        rubric_scores=[RubricScore(
            rubric_id="behavior.busy", dimension="robustness", method="keyword",
            weight=1.0, triggered=triggered, score=1.0, evidence_turn=2,
        )],
    )


def _persona() -> Persona:
    return Persona(
        id="p", name="p", personality_id="generic", description="d",
        speaking_style="s", script_id="script", scenario="scenario",
        covers_flow_nodes=["opening", "busy"],
    )


def test_catalog_is_stable_and_deduplicated():
    flow = FlowDiagram(nodes=[FlowNode(id="opening", label="Opening"),
                              FlowNode(id="busy", label="Busy")],
                       edges=[["opening", "busy"]])
    rubric = Rubric(
        id="behavior.busy", dimension="robustness", method="keyword", check="x",
        trigger=TriggerSpec(type="user_keyword", keywords=["busy"]),
    )
    script = PersonaScript(
        id="script", covers_flow_nodes=["opening", "busy"],
        probes=[ProbeConfig(id="busy_probe", inject_at_turn=1, text="busy")],
    )
    first = build_catalog(flow, [rubric], [script])
    second = build_catalog(flow, [rubric], [script])
    assert first.model_dump() == second.model_dump()
    assert len(first.atoms) == len({atom.id for atom in first.atoms})


def test_v2_declared_coverage_is_not_reported_as_observed():
    messages = [TraceMessage(turn=1, role="user", text="busy", state="scenario",
                             is_probe=True, probe_id="busy_probe")]
    case = extract_case_coverage({"trace_id": "t1"}, messages, _result(), _persona())
    assert "declared:flow_node:busy" in case.atom_ids
    assert "observed:flow_node:busy" not in case.atom_ids
    assert "observed:probe:busy_probe" in case.atom_ids
    assert case.evidence_turns["observed:probe:busy_probe"] == [1]


def test_v2_observed_flow_comes_from_positive_rubric_evidence():
    flow = FlowDiagram(
        nodes=[FlowNode(id="opening", label="Opening", rubric="opening.ok"),
               FlowNode(id="busy", label="Busy", rubric="behavior.busy")],
        edges=[["opening", "busy"]],
    )
    result = _result()
    result.rubric_scores.insert(0, RubricScore(
        rubric_id="opening.ok", dimension="completion", method="keyword",
        weight=1.0, triggered=True, score=1.0, evidence_turn=1,
    ))
    case = extract_case_coverage(
        {"trace_id": "t1"}, [], result, _persona(), flow=flow)
    assert "observed:flow_node:opening" in case.atom_ids
    assert "observed:flow_node:busy" in case.atom_ids
    assert "observed:flow_edge:opening->busy" in case.atom_ids
    assert case.evidence_turns["observed:flow_node:busy"] == [2]


def test_zero_score_does_not_claim_observed_flow_node():
    flow = FlowDiagram(
        nodes=[FlowNode(id="busy", label="Busy", rubric="behavior.busy")])
    result = _result()
    result.rubric_scores[0].score = 0.0
    case = extract_case_coverage({"trace_id": "t1"}, [], result, flow=flow)
    assert "observed:flow_node:busy" not in case.atom_ids


def test_v1_extracts_observed_nodes_and_edges():
    messages = [
        TraceMessage(turn=1, role="user", text="a", state="opening"),
        TraceMessage(turn=3, role="user", text="b", state="busy"),
    ]
    case = extract_case_coverage({"trace_id": "t1"}, messages, _result(False))
    assert "observed:flow_node:opening" in case.atom_ids
    assert "observed:flow_edge:opening->busy" in case.atom_ids
    assert "observed:rubric_trigger:behavior.busy" not in case.atom_ids


def test_v1_catalog_accepts_observed_flow_evidence():
    flow = FlowDiagram(nodes=[FlowNode(id="opening", label="Opening"),
                              FlowNode(id="busy", label="Busy")],
                       edges=[["opening", "busy"]])
    script = PersonaScript(id="legacy", states={"opening": "a", "busy": "b"})
    catalog = build_catalog(flow, [], [script])
    ids = catalog.by_id()
    assert "observed:flow_node:opening" in ids
    assert "observed:flow_edge:opening->busy" in ids
    assert "declared:flow_node:opening" not in ids


def test_v2_catalog_includes_observed_and_declared_flow_denominators():
    flow = FlowDiagram(nodes=[FlowNode(
        id="opening", label="Opening", rubric="opening.ok")], edges=[])
    catalog = build_catalog(
        flow, [Rubric(id="opening.ok", dimension="completion",
                      method="keyword", check="x")],
        [PersonaScript(id="v2", scenario="x", covers_flow_nodes=["opening"])])
    ids = catalog.by_id()
    assert "observed:flow_node:opening" in ids
    assert "declared:flow_node:opening" in ids


def test_v2_catalog_excludes_unobservable_flow_nodes():
    flow = FlowDiagram(nodes=[FlowNode(id="unmapped", label="Unmapped")])
    catalog = build_catalog(
        flow, [], [PersonaScript(id="v2", scenario="x",
                                 covers_flow_nodes=["unmapped"])])
    assert "observed:flow_node:unmapped" not in catalog.by_id()


def test_tracker_counts_only_catalog_atoms_and_first_hits():
    catalog = build_catalog(None, [Rubric(
        id="behavior.busy", dimension="robustness", method="keyword", check="x",
        trigger=TriggerSpec(type="user_keyword", keywords=["busy"]),
    )], [])
    case = extract_case_coverage({"trace_id": "t1"}, [], _result())
    tracker = CoverageTracker(catalog)
    assert tracker.update(case) == ["observed:rubric_trigger:behavior.busy"]
    assert tracker.update(case) == []
    snapshot = tracker.snapshot()
    assert snapshot.completed_cases == 2
    assert snapshot.covered_atoms == snapshot.total_atoms == 1
    assert snapshot.hit_counts["observed:rubric_trigger:behavior.busy"] == 2
    assert snapshot.weighted_coverage == 1.0


def test_tracker_reports_observed_and_declared_independently():
    flow = FlowDiagram(nodes=[FlowNode(
        id="opening", label="Opening", rubric="opening.ok")])
    catalog = build_catalog(
        flow,
        [Rubric(id="opening.ok", dimension="completion", method="keyword",
                check="x")],
        [PersonaScript(id="v2", scenario="x", covers_flow_nodes=["opening"])],
    )
    tracker = CoverageTracker(catalog)
    tracker.update(CaseCoverage(
        trace_id="t1", atom_ids=["declared:flow_node:opening"]))

    snapshot = tracker.snapshot()
    assert snapshot.declared_covered_atoms == 1
    assert snapshot.declared_total_atoms == 2  # flow node + script/node interaction
    assert snapshot.declared_weighted_coverage == 0.5
    assert snapshot.observed_covered_atoms == 0
    assert snapshot.observed_total_atoms == 1
    assert snapshot.observed_weighted_coverage == 0.0
    assert snapshot.weighted_coverage < snapshot.declared_weighted_coverage
