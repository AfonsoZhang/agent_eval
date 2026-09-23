"""E4-pilot 汇总(剧本级声明召回率 + 门槛判定)的单测。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claw_eval.coverage import node_labeler as nl  # noqa: F401
from claw_eval.coverage.catalog import build_catalog
from claw_eval.coverage.extractor import extract_case_coverage, measured_flow_nodes
from claw_eval.coverage.node_labeler import (
    NodeDefinition, NodeDefinitions, NodeLabel, NodeLabelSet, NodeLabeler,
    build_messages, load_node_definitions, validate_labels,
)
from claw_eval.experiment.e4_pilot import (
    PilotCase, case_recall, gate, load_pilot_cases, summarize_pilot,
)
from claw_eval.models.flow import FlowDiagram, FlowNode
from claw_eval.models.trace import (
    DimensionScores, GradingResult, RubricScore, TraceMessage,
)
from claw_eval.runner.llm_client import ChatResult

REPO = Path(__file__).resolve().parents[1]


def _defs(status="draft") -> NodeDefinitions:
    return NodeDefinitions(task_id="t", status=status, nodes=[
        NodeDefinition(id="opening.action", flow_node="opening", kind="action",
                       role="assistant", predicate="问身份"),
        NodeDefinition(id="step2.action", flow_node="step2", kind="action",
                       role="assistant", predicate="问是否知情"),
        NodeDefinition(id="drive.opportunity", flow_node="drive",
                       kind="opportunity", role="user", predicate="说在开车"),
        NodeDefinition(id="drive.action", flow_node="drive", kind="action",
                       role="assistant", predicate="说稍后再打并挂断"),
    ])


def _msgs() -> list[TraceMessage]:
    return [
        TraceMessage(turn=1, role="assistant", text="您是负责人吗?"),
        TraceMessage(turn=2, role="user", text="我在开车", state="scenario",
                     is_probe=True, probe_id="SECRET_PROBE"),
        TraceMessage(turn=3, role="assistant", text="那我稍后再打"),
    ]


def _labels(**status) -> NodeLabelSet:
    defs = _defs()
    evidence = {"opening.action": [1], "step2.action": [3],
                "drive.opportunity": [2], "drive.action": [3]}
    return NodeLabelSet(task_id="t", defs_sha256=defs.sha256(), labels=[
        NodeLabel(id=node.id, status=status.get(node.id.replace(".", "_"), "false"),
                  evidence_turns=evidence[node.id]
                  if status.get(node.id.replace(".", "_")) == "true" else [])
        for node in defs.nodes])


class FakeChat:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def __call__(self, model, messages, temperature, **kwargs):
        self.calls.append(messages)
        return ChatResult(text=self.text, usage={"prompt_tokens": 10,
                                                 "completion_tokens": 5},
                          model_id="fake-1", attempts=1, latency_ms=1)


# ------------------------------------------------------------ E4-pilot --

def test_case_recall_unknown_and_undefined():
    labels = _labels(opening_action="true")
    labels.labels[1] = NodeLabel(id="step2.action", status="unknown")
    case = PilotCase("x", "s", ["opening", "step2", "drive", "ghost"], labels)
    r = case_recall(case, _defs())
    assert r.undefined_declared == ["ghost"]
    assert r.recall == pytest.approx(1 / 3)
    assert r.recall_unknown_as_reached == pytest.approx(2 / 3)
    assert r.missed == ["drive", "step2"]
    assert r.unknown == ["step2"]


def test_gate_thresholds():
    assert gate(0.6, 0.9) == "advance"
    assert gate(0.96, 1.0) == "narrow"
    assert gate(0.9, 0.99) == "uncertain"
    assert gate(None, None) == "no-data"


def _case(script, **status):
    return PilotCase(f"{script}-{len(status)}", script,
                     ["opening", "step2", "drive"], _labels(**status))


def test_summarize_pilot_degenerate_uses_wilson_and_is_provisional():
    full = [_case(s, opening_action="true", step2_action="true",
                  drive_opportunity="true") for s in ("a", "b", "c")]
    out = summarize_pilot(full, None, _defs())
    rec = out["full"]["recall"]
    assert rec["point"] == 1.0
    assert rec["interval_method"] == "wilson_pooled_fallback"
    assert rec["ci_low"] < 1.0          # 零宽区间不当作无不确定性
    assert out["provisional"]
    assert out["decision"] in {"uncertain", "narrow"}


def test_summarize_pilot_gap_advances_and_cropped_is_diagnostic():
    full = [_case(s, opening_action="true") for s in "abcdefg" for _ in range(3)]
    cropped = [_case("a", opening_action="true", step2_action="true",
                     drive_opportunity="true")]
    out = summarize_pilot(full, cropped, _defs("frozen"), labeler_validated=True)
    assert out["decision"] == "advance"
    assert not out["provisional"]
    assert out["full"]["missed_nodes"] == {"drive": 21, "step2": 21}
    # 裁剪配置召回再高也不改变判定
    assert out["cropped"]["recall"]["point"] == 1.0


def test_decision_sensitivity_to_unknown_flagged():
    labels = _labels(opening_action="true", step2_action="true")
    labels.labels[2] = NodeLabel(id="drive.opportunity", status="unknown")
    full = [PilotCase(f"{s}{i}", s, ["opening", "step2", "drive"], labels)
            for s in "abcdefg" for i in range(3)]
    out = summarize_pilot(full, None, _defs())
    assert out["decision"] == "advance"
    assert out["decision_if_unknown_reached"] != "advance"
    assert out["decision_sensitive_to_unknown"]


def test_load_pilot_cases_requires_labels(tmp_path):
    trace = tmp_path / "live_upgrade_a_t1.jsonl"
    trace.write_text(json.dumps({"event": "dialogue_start", "trace_id": "x",
                                 "persona_id": "a"}) + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="label-nodes"):
        load_pilot_cases(tmp_path, {"a": ["opening"]})
    nl.save_node_labels(_labels(opening_action="true"),
                        trace.with_suffix(".nodes.json"))
    (tmp_path / "planner_events.jsonl").write_text('{"event": "x"}\n')
    cases = load_pilot_cases(tmp_path, {"a": ["opening"]})
    assert [c.script_id for c in cases] == ["a"]


def test_e4_pilot_cli_reports_provisional(tmp_path):
    from typer.testing import CliRunner
    from claw_eval.cli import app

    defs = load_node_definitions(REPO / "tasks/live_upgrade/node_defs.yaml")
    run = tmp_path / "e4pilot_full"
    run.mkdir()
    for i, persona in enumerate(["happy_path_full", "driving_hangup"]):
        trace = run / f"live_upgrade_{persona}_t1.jsonl"
        trace.write_text(json.dumps({"event": "dialogue_start", "trace_id": str(i),
                                     "task_id": "live_upgrade",
                                     "persona_id": persona}) + "\n", encoding="utf-8")
        nl.save_node_labels(NodeLabelSet(
            task_id="live_upgrade", defs_sha256=defs.sha256(),
            labels=[NodeLabel(id=n.id, status="false") for n in defs.nodes]),
            trace.with_suffix(".nodes.json"))
    out = tmp_path / "summary.json"
    res = CliRunner().invoke(app, ["e4-pilot", "--full", str(run), "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert "provisional" in res.output
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["full"]["recall"]["point"] == 0.0
    assert summary["decision"] == "advance"
