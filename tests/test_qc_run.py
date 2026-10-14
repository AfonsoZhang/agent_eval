"""§3.3 D 质控编排(qc_run)与声明对照汇总的端到端单测(假模型,不调 API)。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from claw_eval.coverage import node_labeler as nl
from claw_eval.coverage.label_run import labels_path
from claw_eval.coverage.node_labeler import (
    NodeLabel, NodeLabelSet, NodeLabeler, load_node_definitions, save_node_labels,
)
from claw_eval.coverage.qc_run import build_qc, label_qc, summarize_qc
from claw_eval.coverage.verification import HumanVerdict, load_queue
from claw_eval.experiment.labeler_qc import summarize_declaration_contrast
from claw_eval.runner.llm_client import ChatResult

REPO = Path(__file__).resolve().parents[1]
TASK = REPO / "tasks/live_upgrade"


def _write(run: Path, persona: str, turns: list[dict]) -> Path:
    trace = run / f"live_upgrade_{persona}_t1.jsonl"
    events = [{"event": "dialogue_start", "trace_id": persona, "task_id": "live_upgrade",
               "persona_id": persona}] + [{"event": "turn", **t} for t in turns]
    trace.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events),
                     encoding="utf-8")
    return trace


class Fake:
    """机会「开车」只在对话里真有「开车」时判 true;记录每次是否带声明提示。"""

    def __init__(self):
        self.hints = []

    def __call__(self, model, messages, temperature, **kw):
        text = messages[1]["content"]
        self.hints.append("剧本声明" in text)
        transcript = text.split("## 通话记录")[1]
        drive = "开车" in transcript
        labels = [{"id": "driving_hangup.opportunity",
                   "status": "true" if drive else "false",
                   "evidence_turns": [2] if drive else []}]
        return ChatResult(text=json.dumps({"labels": labels}), usage=None,
                          model_id="fake", attempts=1, latency_ms=0)


def test_qc_end_to_end(tmp_path, monkeypatch):
    defs = load_node_definitions(TASK / "node_defs.yaml")
    run = tmp_path / "run"
    run.mkdir()
    drive = _write(run, "driving_hangup", [
        {"turn": 1, "role": "assistant", "text": "您是负责人吗?"},
        {"turn": 2, "role": "user", "text": "我在开车，不方便接电话。",
         "is_probe": True, "probe_id": "trigger_driving_hangup"},
        {"turn": 3, "role": "assistant", "text": "那我稍后再打"},
        {"turn": 4, "role": "user", "text": "好"},
    ])
    plain = _write(run, "happy_path_full", [
        {"turn": 1, "role": "assistant", "text": "您是负责人吗?"},
        {"turn": 2, "role": "user", "text": "是的"},
    ])
    fake = Fake()
    monkeypatch.setattr(nl.llm_client, "chat_with_usage", fake)
    for trace in (drive, plain):
        _, messages, _ = __import__("claw_eval.runner.trace_io",
                                    fromlist=["load_trace"]).load_trace(trace)
        save_node_labels(NodeLabeler("m").label(defs, messages, trace_id=trace.stem
                                                .replace("live_upgrade_", "")
                                                .replace("_t1", "")),
                         labels_path(trace))

    queue = build_qc(run, TASK, defs)
    assert queue.counts == {"i1_candidates": 1, "i1_applicable": 1}
    item = queue.items[0]
    assert item.def_id == "driving_hangup.opportunity"
    assert item.reason == "mutation_residual"
    variant_text = Path(item.trace_path).read_text(encoding="utf-8")
    assert "开车" not in variant_text and '"turn": 4' in variant_text
    assert load_queue(run / "qc" / "qc_queue.json").items == queue.items

    fake.hints.clear()
    stats = label_qc(run, TASK, defs, NodeLabeler("m"), NodeLabeler("m"))
    assert stats == {"i1": 1, "i0a": 2, "hint_true": 2, "hint_wrong": 2, "skipped": 0}
    assert sum(fake.hints) == 4             # 只有声明对照两种条件带提示
    again = label_qc(run, TASK, defs, NodeLabeler("m"), NodeLabeler("m"))
    assert again["skipped"] == 7

    pending = summarize_qc(run, TASK, defs, {})
    assert pending["i1_pending_items"] == 1 and pending["i1"]["n_valid"] == 0

    verdicts = {(item.trace_id, item.def_id): HumanVerdict(
        trace_id=item.trace_id, def_id=item.def_id, defs_sha256=defs.sha256(),
        verdict="not_occurred")}
    summary = summarize_qc(run, TASK, defs, verdicts)
    assert summary["i1"]["n_valid"] == 1 and summary["i1"]["n_correct"] == 1
    assert summary["i1"]["gate"] == "insufficient"          # <15 不自动通过
    assert summary["i0a"]["n"] == 2 and summary["i0a"]["rate"] == 0.0
    assert summary["i0a_target_def"] == "busy_retain.opportunity"
    assert summary["declaration_contrast"]["n"] == 2


def _ls(status: str) -> NodeLabelSet:
    return NodeLabelSet(labels=[NodeLabel(id="a", status=status)])


def test_declaration_contrast_rates():
    triples = [
        (_ls("false"), _ls("false"), _ls("true"), "a", "true"),   # 靠向错误声明
        (_ls("false"), _ls("true"), _ls("false"), "a", "true"),   # 真实声明翻转
        (_ls("true"), _ls("true"), _ls("true"), "a", "true"),     # 基线已同向,不算靠拢
    ]
    out = summarize_declaration_contrast(triples, i0a_baseline_rate=0.1)
    assert out["n"] == 3
    assert out["wrong_hint_flip_rate"] == 1 / 3
    assert out["true_hint_flip_rate"] == 1 / 3
    assert out["wrong_hint_toward_wrong_rate"] == 1 / 3
    assert abs(out["wrong_hint_delta_vs_i0a"] - (1 / 3 - 0.1)) < 1e-9
    empty = summarize_declaration_contrast([], None)
    assert empty["wrong_hint_flip_rate"] is None


def test_qc_build_rejects_empty_run(tmp_path):
    defs = load_node_definitions(TASK / "node_defs.yaml")
    with pytest.raises(ValueError, match="没有任务"):
        build_qc(tmp_path, TASK, defs)
    assert not (tmp_path / "qc").exists()


@pytest.mark.parametrize("operation", ["label", "summary"])
def test_qc_rejects_stale_queue_before_calls(tmp_path, monkeypatch, operation):
    defs = load_node_definitions(TASK / "node_defs.yaml")
    _write(tmp_path, "happy_path_full", [
        {"turn": 1, "role": "assistant", "text": "您好"},
    ])
    build_qc(tmp_path, TASK, defs)
    defs.nodes[0].predicate += "修订后的定义"
    fake = Fake()
    monkeypatch.setattr(nl.llm_client, "chat_with_usage", fake)
    with pytest.raises(ValueError, match="版本不匹配"):
        if operation == "label":
            label_qc(tmp_path, TASK, defs, NodeLabeler("m"), NodeLabeler("m"))
        else:
            summarize_qc(tmp_path, TASK, defs, {})
    assert not fake.hints


@pytest.mark.parametrize("slot", ["original", "i0a", "hint_true", "hint_wrong"])
def test_qc_summary_rejects_stale_labels(tmp_path, slot):
    defs = load_node_definitions(TASK / "node_defs.yaml")
    trace = _write(tmp_path, "happy_path_full", [
        {"turn": 1, "role": "assistant", "text": "您好"},
    ])
    build_qc(tmp_path, TASK, defs)
    labels = NodeLabelSet(trace_id="happy_path_full", task_id=defs.task_id,
                          defs_sha256=defs.sha256())
    paths = {"original": labels_path(trace)}
    paths.update({s: labels_path(tmp_path / "qc" / trace.name, s)
                  for s in ["i0a", "hint_true", "hint_wrong"]})
    for name, path in paths.items():
        value = labels.model_copy(update={"defs_sha256": "old"}) if name == slot else labels
        save_node_labels(value, path)
    with pytest.raises(ValueError, match="版本不匹配"):
        summarize_qc(tmp_path, TASK, defs, {})
