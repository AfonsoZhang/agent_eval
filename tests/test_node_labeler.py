"""#5/#6 节点标注器与覆盖接入的单测(不调真实 API)。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from claw_eval.coverage import node_labeler as nl
from claw_eval.coverage.catalog import build_catalog
from claw_eval.coverage.extractor import extract_case_coverage, measured_flow_nodes
from claw_eval.coverage.node_labeler import (
    NodeDefinition, NodeDefinitions, NodeLabel, NodeLabelSet, NodeLabeler,
    build_messages, load_node_definitions, validate_labels,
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


# ---------------------------------------------------------------- 信息隔离 --

def test_prompt_excludes_state_probe_and_declarations():
    prompt = json.dumps(build_messages(_defs(), _msgs()), ensure_ascii=False)
    assert "SECRET_PROBE" not in prompt
    assert "scenario" not in prompt
    assert "covers_flow_nodes" not in prompt
    assert "[turn 2][用户] 我在开车" in prompt
    assert "[turn 3][客服]" in prompt


# ----------------------------------------------------------------- 校验层 --

def test_validate_fills_missing_as_unknown_and_flags_extra():
    labels, extra = validate_labels(
        [{"id": "opening.action", "status": "true", "evidence_turns": [1]},
         {"id": "bogus", "status": "true"}], _defs(), _msgs())
    by_id = {label.id: label for label in labels}
    assert [label.id for label in labels] == [n.id for n in _defs().nodes]
    assert by_id["opening.action"].status == "true"
    assert by_id["step2.action"].status == "unknown"
    assert by_id["step2.action"].issue == "missing"
    assert extra == ["bogus"]


def test_true_with_wrong_role_or_missing_turn_becomes_unknown():
    labels, _ = validate_labels([
        # turn 2 是用户轮,动作要求客服证据
        {"id": "drive.action", "status": "true", "evidence_turns": [2]},
        {"id": "step2.action", "status": "true", "evidence_turns": [99]},
        {"id": "drive.opportunity", "status": "true", "evidence_turns": [2, 3]},
        {"id": "opening.action", "status": "maybe"},
    ], _defs(), _msgs())
    by_id = {label.id: label for label in labels}
    assert by_id["drive.action"].status == "unknown"
    assert by_id["drive.action"].issue == "invalid_evidence"
    assert by_id["step2.action"].issue == "invalid_evidence"
    # 混合证据:只保留角色相符的轮
    assert by_id["drive.opportunity"].evidence_turns == [2]
    assert by_id["opening.action"].issue == "bad_status"


def test_duplicate_ids_rejected(tmp_path):
    path = tmp_path / "node_defs.yaml"
    path.write_text("task_id: t\nnodes:\n"
                    "  - {id: a, flow_node: x, kind: action, role: user, predicate: p}\n"
                    "  - {id: a, flow_node: y, kind: action, role: user, predicate: p}\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_node_definitions(path)


# ------------------------------------------------------------ 调用与缓存 --

def test_labeler_parses_and_caches(tmp_path, monkeypatch):
    fake = FakeChat(json.dumps({"labels": [
        {"id": "opening.action", "status": "true", "evidence_turns": [1]}]}))
    monkeypatch.setattr(nl.llm_client, "chat_with_usage", fake)
    labeler = NodeLabeler("m", cache_dir=tmp_path)
    first = labeler.label(_defs(), _msgs(), trace_id="x")
    second = labeler.label(_defs(), _msgs(), trace_id="x")
    assert len(fake.calls) == 1
    assert first.parse_ok and first.llm_call["cache_hit"] is False
    assert second.llm_call["cache_hit"] is True
    assert first.labels == second.labels
    assert first.defs_sha256 == _defs().sha256()


def test_unparseable_output_not_cached_and_all_unknown(tmp_path, monkeypatch):
    fake = FakeChat("我觉得都发生了")
    monkeypatch.setattr(nl.llm_client, "chat_with_usage", fake)
    labeler = NodeLabeler("m", cache_dir=tmp_path)
    out = labeler.label(_defs(), _msgs())
    labeler.label(_defs(), _msgs())
    assert len(fake.calls) == 2
    assert not out.parse_ok
    assert {label.status for label in out.labels} == {"unknown"}


def test_no_cache_dir_always_calls(monkeypatch):
    fake = FakeChat(json.dumps({"labels": []}))
    monkeypatch.setattr(nl.llm_client, "chat_with_usage", fake)
    labeler = NodeLabeler("m")
    labeler.label(_defs(), _msgs())
    labeler.label(_defs(), _msgs())
    assert len(fake.calls) == 2


# ------------------------------------------------------------- 覆盖接入 --

def test_tested_nodes_use_opportunity_for_branches():
    # 用户说了开车(机会真),客服没挂断(动作假) → 分支算测到,属于遵守问题
    labels = _labels(opening_action="true", drive_opportunity="true")
    tested = measured_flow_nodes(labels, _defs())
    assert set(tested) == {"opening", "drive"}


def test_extractor_uses_labels_not_scores():
    flow = FlowDiagram(nodes=[FlowNode(id="opening", label="o", rubric="r.open"),
                              FlowNode(id="step2", label="s", rubric="r.s2")])
    # rubric 得分 > 0 却没有标注证据 → 不能算实测到达
    result = GradingResult(
        task_id="t", dimension_scores=DimensionScores(), task_score=1.0,
        passed=True, rubric_scores=[RubricScore(
            rubric_id="r.s2", dimension="completion", method="llm_judge",
            weight=1.0, score=1.0, triggered=True, evidence_turn=3)])
    labels = _labels(opening_action="true")
    cov = extract_case_coverage({"trace_id": "x"}, _msgs(), result, flow=flow,
                                node_defs=_defs(), node_labels=labels)
    assert "observed:flow_node:opening" in cov.atom_ids
    assert "observed:flow_node:step2" not in cov.atom_ids
    assert "observed:node_action:opening" in cov.atom_ids
    # 不带标注时保持旧行为
    old = extract_case_coverage({"trace_id": "x"}, _msgs(), result, flow=flow)
    assert "observed:flow_node:step2" in old.atom_ids


def test_catalog_adds_node_atoms():
    flow = FlowDiagram(nodes=[FlowNode(id="opening", label="o"),
                              FlowNode(id="drive", label="d", optional=True)])
    catalog = build_catalog(flow, [], [], node_defs=_defs())
    ids = {atom.id for atom in catalog.atoms}
    assert "observed:flow_node:opening" in ids   # 无 rubric 也可观测
    assert "observed:node_opportunity:drive" in ids
    assert "observed:node_action:drive" in ids


def test_live_upgrade_node_defs_cover_flow():
    from claw_eval.models.flow import load_flow
    defs = load_node_definitions(REPO / "tasks/live_upgrade/node_defs.yaml")
    flow = load_flow(REPO / "tasks/live_upgrade/flow.yaml")
    assert defs.status == "draft"
    assert {n.flow_node for n in defs.nodes} == {n.id for n in flow.nodes}
    for node in defs.nodes:
        assert node.id.startswith(node.flow_node + ".")
        assert node.id.endswith("." + node.kind)


def test_label_run_writes_labels_and_rewrites_coverage(tmp_path, monkeypatch):
    from claw_eval.coverage.label_run import declared_nodes_by_persona, label_run
    from claw_eval.coverage.io import load_case_coverage

    task_dir = REPO / "tasks/live_upgrade"
    defs = load_node_definitions(task_dir / "node_defs.yaml")
    run = tmp_path / "run"
    run.mkdir()
    trace = run / "live_upgrade_driving_hangup_t1.jsonl"
    events = [
        {"event": "dialogue_start", "trace_id": "abc", "task_id": "live_upgrade",
         "persona_id": "driving_hangup"},
        {"event": "turn", "turn": 1, "role": "assistant", "text": "您是负责人吗?"},
        {"event": "turn", "turn": 2, "role": "user", "text": "我在开车",
         "state": "scenario", "is_probe": True, "probe_id": "p"},
        {"event": "turn", "turn": 3, "role": "assistant", "text": "那我稍后再打"},
        {"event": "dialogue_end"},
    ]
    trace.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events),
                     encoding="utf-8")
    result = GradingResult(task_id="live_upgrade", dimension_scores=DimensionScores(),
                           task_score=1.0, passed=True)
    trace.with_suffix(".result.json").write_text(result.model_dump_json(),
                                                 encoding="utf-8")
    (run / "planner_events.jsonl").write_text('{"event": "x"}\n')

    fake = FakeChat(json.dumps({"labels": [
        {"id": "opening.action", "status": "true", "evidence_turns": [1]},
        {"id": "driving_hangup.opportunity", "status": "true", "evidence_turns": [2]},
        {"id": "driving_hangup.action", "status": "true", "evidence_turns": [3]},
        {"id": "end.action", "status": "true", "evidence_turns": [3]},
    ]}))
    monkeypatch.setattr(nl.llm_client, "chat_with_usage", fake)
    stats = label_run(run, task_dir, defs, NodeLabeler("m"), repo_root=REPO)
    assert stats["labelled"] == 1 and stats["coverage_rewritten"] == 1
    # 未返回的定义补成 unknown
    assert stats["unknown_labels"] == len(defs.nodes) - 4
    cov = load_case_coverage(trace.with_suffix(".coverage.json"))
    assert "observed:flow_node:driving_hangup" in cov.atom_ids
    assert "declared:flow_node:driving_hangup" in cov.atom_ids

    # 同一 defs 再跑:跳过,不再调模型
    again = label_run(run, task_dir, defs, NodeLabeler("m"), repo_root=REPO)
    assert again["skipped"] == 1 and len(fake.calls) == 1

    assert declared_nodes_by_persona(task_dir)["driving_hangup"] == [
        "opening", "driving_hangup", "end"]
