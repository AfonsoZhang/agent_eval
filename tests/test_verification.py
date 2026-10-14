"""§3.3 人工核对:探针真值、队列、结论存储、盲核与核对后汇总(不调真实 API)。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from claw_eval.coverage.node_labeler import (
    NodeDefinition, NodeDefinitions, NodeLabel, NodeLabelSet, save_node_labels,
)
from claw_eval.coverage.verification import (
    HumanVerdict, QueueEntry, VerdictStore, build_queue, check_evidence,
    classify, load_probe_texts, load_queue, pending_items, probe_truth,
    render_item, save_queue,
)
from claw_eval.experiment.e4_pilot import PilotCase, summarize_verified
from claw_eval.models.trace import TraceMessage

REPO = Path(__file__).resolve().parents[1]


def _defs(**kw) -> NodeDefinitions:
    return NodeDefinitions(task_id="t", nodes=[
        NodeDefinition(id="opening.action", flow_node="opening", kind="action",
                       role="assistant", predicate="问身份"),
        NodeDefinition(id="step2.action", flow_node="step2", kind="action",
                       role="assistant", predicate="问是否知情"),
        NodeDefinition(id="drive.opportunity", flow_node="drive",
                       kind="opportunity", role="user", predicate="说在开车",
                       probes=["p_drive"]),
        NodeDefinition(id="drive.action", flow_node="drive", kind="action",
                       role="assistant", predicate="挂断"),
    ], **kw)


MSGS = [
    TraceMessage(turn=1, role="assistant", text="您是负责人吗?"),
    TraceMessage(turn=2, role="user", text="我在开车", is_probe=True,
                 probe_id="p_drive"),
    TraceMessage(turn=3, role="assistant", text="那我稍后再打"),
]


def _labels(statuses: dict[str, str]) -> NodeLabelSet:
    defs = _defs()
    return NodeLabelSet(task_id="t", defs_sha256=defs.sha256(), labels=[
        NodeLabel(id=n.id, status=statuses.get(n.id, "false"),
                  evidence_turns=[1] if statuses.get(n.id) == "true" else [])
        for n in defs.nodes])


def _entry(tid, script, primary, secondary=None, probe=None,
           declared=("opening", "step2", "drive")):
    return QueueEntry(trace_id=tid, trace_path=f"/x/{tid}.jsonl", script_id=script,
                      declared=list(declared), primary=_labels(primary),
                      secondary=_labels(secondary) if secondary is not None else None,
                      probe=probe or {})


# ------------------------------------------------------------------ A --

def test_probe_truth_positive_only_and_text_must_match():
    assert probe_truth(_defs(), MSGS, {"p_drive": "我在开车"}) == {
        "drive.opportunity": [2]}
    # 话术与登记不一致 → 不当真值
    assert probe_truth(_defs(), MSGS, {"p_drive": "我在骑车"}) == {}
    plain = [m.model_copy(update={"is_probe": False}) for m in MSGS]
    assert probe_truth(_defs(), plain, {"p_drive": "我在开车"}) == {}


def test_live_upgrade_probe_texts_load_and_map():
    from claw_eval.coverage.node_labeler import load_node_definitions
    texts = load_probe_texts(REPO / "tasks/live_upgrade")
    defs = load_node_definitions(REPO / "tasks/live_upgrade/node_defs.yaml")
    mapped = {p for n in defs.nodes for p in n.probes}
    assert mapped == set(texts)
    assert all(n.kind == "opportunity" for n in defs.nodes if n.probes)
    assert defs.probes_confirmed is False


def test_probes_confirmed_does_not_change_hash():
    assert _defs().sha256() == _defs(probes_confirmed=True).sha256()


def test_probe_text_conflict_rejected(tmp_path):
    (tmp_path / "personas").mkdir()
    for name, text in [("a", "我在开车"), ("b", "我开着车呢")]:
        (tmp_path / "personas" / f"{name}.yaml").write_text(
            f"id: {name}\nprobes:\n  - {{id: p_drive, text: {text}}}\n",
            encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        load_probe_texts(tmp_path)


# ---------------------------------------------------------------- B/C --

def test_classify_routes_items():
    rows = classify([_entry(
        "x", "s", {"opening.action": "true", "drive.opportunity": "false"},
        secondary={"opening.action": "false"},
        probe={"drive.opportunity": [2]})], _defs())
    by = {r["def_id"]: r["class"] for r in rows}
    assert by == {"opening.action": "disagree", "step2.action": "miss",
                  "drive.opportunity": "probe"}


def test_classify_requires_secondary_for_reached():
    with pytest.raises(ValueError, match="secondary"):
        classify([_entry("x", "s", {"opening.action": "true"})], _defs())


@pytest.mark.parametrize("slot", ["primary", "secondary"])
@pytest.mark.parametrize("field,value", [("defs_sha256", "old"), ("task_id", "other")])
def test_queue_rejects_incompatible_label_versions(slot, field, value):
    entry = _entry("x", "s", {}, secondary={})
    setattr(entry, slot, getattr(entry, slot).model_copy(update={field: value}))
    with pytest.raises(ValueError, match="版本不匹配"):
        build_queue([entry], _defs(), task_id="t", dataset="d")


def test_queue_caps_weights_and_determinism():
    entries = [_entry(f"t{i:03d}", f"s{i % 7}", {"opening.action": "true"},
                      secondary={"opening.action": "true"}) for i in range(200)]
    q1 = build_queue(entries, _defs(), task_id="t", dataset="d",
                     miss_cap=50, agree_sample=20)
    q2 = build_queue(entries, _defs(), task_id="t", dataset="d",
                     miss_cap=50, agree_sample=20)
    assert [i.item_id for i in q1.items] == [i.item_id for i in q2.items]
    misses = [i for i in q1.items if i.reason == "miss"]
    agrees = [i for i in q1.items if i.reason == "agree_sample"]
    assert len(misses) == 50 and len(agrees) == 20
    # 权重还原总体规模
    assert sum(i.weight for i in misses) == pytest.approx(q1.counts["miss_total"])
    assert sum(i.weight for i in agrees) == pytest.approx(200)
    # 分层:两个漏测节点(step2、drive)各占一半
    assert {i.flow_node for i in misses} == {"step2", "drive"}


def test_save_queue_refuses_overwrite(tmp_path):
    q = build_queue([_entry("x", "s", {})], _defs(), task_id="t", dataset="d")
    save_queue(q, tmp_path / "q.json")
    with pytest.raises(FileExistsError):
        save_queue(q, tmp_path / "q.json")
    save_queue(q, tmp_path / "q.json", force=True)
    assert load_queue(tmp_path / "q.json").counts == q.counts


# ------------------------------------------------------------------ F --

def test_verdict_store_latest_wins_and_filters_hash(tmp_path):
    store = VerdictStore(tmp_path / "v.jsonl")
    store.append(HumanVerdict(trace_id="x", def_id="a", defs_sha256="h1",
                              verdict="occurred", evidence_turns=[1]))
    store.append(HumanVerdict(trace_id="x", def_id="a", defs_sha256="h1",
                              verdict="not_occurred"))
    store.append(HumanVerdict(trace_id="x", def_id="b", defs_sha256="h2",
                              verdict="occurred"))
    loaded = store.load("h1")
    assert loaded[("x", "a")].verdict == "not_occurred"
    assert ("x", "b") not in loaded


def test_pending_and_blind_render():
    q = build_queue([_entry("x", "s", {})], _defs(), task_id="t", dataset="d")
    done = {("x", "step2.action"): HumanVerdict(
        trace_id="x", def_id="step2.action", defs_sha256="h",
        verdict="not_occurred")}
    todo = pending_items(q, done)
    assert {i.def_id for i in todo} == {"opening.action", "drive.opportunity"}
    text = render_item(_defs().nodes[0], MSGS)
    for leak in ("miss", "agree", "false", "true", "p_drive", "probe"):
        assert leak not in text
    assert "[turn 2][用户] 我在开车" in text


def test_check_evidence():
    node = _defs().nodes[0]
    assert check_evidence("not_occurred", [], node, MSGS) is None
    assert "证据" in check_evidence("occurred", [], node, MSGS)
    assert check_evidence("occurred", [2], node, MSGS)      # 用户轮,角色不符
    assert check_evidence("occurred", [1], node, MSGS) is None


# --------------------------------------------------------- 核对后汇总 --

def _scenario(miss_verdict="not_occurred", agree_errors=0, n_cases=21):
    defs = _defs()
    entries, cases, probe = [], [], {}
    for i in range(n_cases):
        tid = f"t{i:02d}"
        e = _entry(tid, f"s{i % 7}", {"opening.action": "true"},
                   secondary={"opening.action": "true"},
                   probe={"drive.opportunity": [2]})
        entries.append(e)
        probe[tid] = e.probe
        cases.append(PilotCase(tid, e.script_id, e.declared, e.primary))
    queue = build_queue(entries, defs, task_id="t", dataset="d")
    verdicts = {}
    agree_seen = 0
    for item in queue.items:
        if item.reason == "miss":
            v = miss_verdict
        else:
            v = "not_occurred" if agree_seen < agree_errors else "occurred"
            agree_seen += 1
        verdicts[(item.trace_id, item.def_id)] = HumanVerdict(
            trace_id=item.trace_id, def_id=item.def_id,
            defs_sha256=defs.sha256(), verdict=v,
            evidence_turns=[1] if v == "occurred" else [])
    return cases, defs, queue, verdicts, probe


def test_summarize_verified_incomplete_when_pending():
    cases, defs, queue, verdicts, probe = _scenario()
    verdicts.pop(next(iter(verdicts)))
    out = summarize_verified(cases, defs, queue, verdicts, probe)
    assert out["decision"] == "incomplete"
    assert out["pending_items"] == 1


@pytest.mark.parametrize("field,value", [("defs_sha256", "old"), ("task_id", "other")])
def test_verified_summary_rejects_incompatible_queue(field, value):
    cases, defs, queue, verdicts, probe = _scenario()
    queue = queue.model_copy(update={field: value})
    with pytest.raises(ValueError, match="版本不匹配"):
        summarize_verified(cases, defs, queue, verdicts, probe)


def test_summarize_verified_confirmed_gap_advances():
    # 每通:opening 到达(一致+核对)、drive 探针到达、step2 漏测且人工确认
    cases, defs, queue, verdicts, probe = _scenario()
    out = summarize_verified(cases, defs, queue, verdicts, probe)
    assert out["miss_precision"]["point"] == 1.0
    assert out["agree_error"]["point"] == 0.0
    assert out["recall_point"]["point"] == pytest.approx(2 / 3)
    assert (out["recall_low"]["point"] <= out["recall_point"]["point"]
            <= out["recall_high"]["point"])
    assert out["decision"] == "advance"
    assert out["resolution_counts"]["reached"] == 42


def test_summarize_verified_false_misses_flag_and_raise_recall():
    cases, defs, queue, verdicts, probe = _scenario(miss_verdict="occurred")
    out = summarize_verified(cases, defs, queue, verdicts, probe)
    assert out["miss_precision"]["point"] == 0.0
    assert any("精确率" in f for f in out["flags"])
    assert out["recall_point"]["point"] == 1.0


def test_summarize_verified_agree_error_flag():
    cases, defs, queue, verdicts, probe = _scenario(agree_errors=5)
    out = summarize_verified(cases, defs, queue, verdicts, probe)
    assert out["agree_error"]["point"] == pytest.approx(5 / 21)
    assert any("一致条目" in f for f in out["flags"])


# ---------------------------------------------------------------- CLI --

def _cli_run(tmp_path):
    from claw_eval.coverage.node_labeler import load_node_definitions
    task_dir = REPO / "tasks/live_upgrade"
    defs = load_node_definitions(task_dir / "node_defs.yaml")
    run = tmp_path / "e4pilot_full"
    run.mkdir()
    trace = run / "live_upgrade_driving_hangup_t1.jsonl"
    events = [
        {"event": "dialogue_start", "trace_id": "abc", "task_id": "live_upgrade",
         "persona_id": "driving_hangup"},
        {"event": "turn", "turn": 1, "role": "assistant", "text": "您是负责人吗?"},
        {"event": "turn", "turn": 2, "role": "user", "text": "我在开车，不方便接电话。",
         "is_probe": True, "probe_id": "trigger_driving_hangup"},
        {"event": "turn", "turn": 3, "role": "assistant", "text": "那我稍后再打"},
    ]
    trace.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events),
                     encoding="utf-8")
    status = {"opening.action": "true", "end.action": "false"}
    for suffix in (".nodes.json", ".nodes.secondary.json"):
        save_node_labels(NodeLabelSet(
            task_id="live_upgrade", defs_sha256=defs.sha256(),
            labels=[NodeLabel(id=n.id, status=status.get(n.id, "false"),
                              evidence_turns=[1] if status.get(n.id) == "true" else [])
                    for n in defs.nodes]), trace.with_suffix(suffix))
    return run


def test_cli_queue_verify_and_summarize(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from claw_eval import cli

    monkeypatch.setattr(cli, "_ROOT", tmp_path)
    run = _cli_run(tmp_path)
    runner = CliRunner()
    res = runner.invoke(cli.app, ["verify-queue", "--run", str(run),
                                  "--task", str(REPO / "tasks/live_upgrade")])
    assert res.exit_code == 0, res.output
    queue = load_queue(run / "verify_queue.json")
    # driving_hangup 由探针解决;opening 一致抽检;end 漏测
    assert queue.counts["probe_resolved"] == 1
    assert {i.def_id: i.reason for i in queue.items} == {
        "opening.action": "agree_sample", "end.action": "miss"}
    again = runner.invoke(cli.app, ["verify-queue", "--run", str(run),
                                    "--task", str(REPO / "tasks/live_upgrade")])
    assert again.exit_code == 1 and "重抽" in again.output

    # 两条:先给一条错误证据被拒,再按顺序作答
    answers = []
    for item in pending_items(queue, {}):
        if item.def_id == "opening.action":
            answers += ["1", "2", "1", "1", ""]      # 轮2是用户轮→重答;轮1通过
        else:
            answers += ["2", ""]
    res = runner.invoke(cli.app, ["verify-nodes", "--run", str(run),
                                  "--task", str(REPO / "tasks/live_upgrade")],
                        input="\n".join(answers) + "\n")
    assert res.exit_code == 0, res.output
    assert "不是客服说的" in res.output
    store = VerdictStore(tmp_path / "annotations/node_verify/live_upgrade.jsonl")
    assert len(store.load()) == 2

    res = runner.invoke(cli.app, ["e4-pilot", "--full", str(run), "--verified",
                                  "--task", str(REPO / "tasks/live_upgrade"),
                                  "--out", str(tmp_path / "s.json")])
    assert res.exit_code == 0, res.output
    summary = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert summary["verified"]["pending_items"] == 0
    assert summary["verified"]["decision"] != "incomplete"


def test_cli_secondary_rejects_same_model(tmp_path):
    from typer.testing import CliRunner
    from claw_eval.cli import app

    cfg = tmp_path / "models.yaml"
    cfg.write_text("provider: {base_url: http://x, api_key_env: X_KEY}\n"
                   "judge: {model: m1}\nnode_labeler_secondary: {model: m1}\n",
                   encoding="utf-8")
    run = _cli_run(tmp_path)
    res = CliRunner().invoke(app, ["label-nodes", "--run", str(run), "--task",
                                   str(REPO / "tasks/live_upgrade"), "--slot",
                                   "secondary", "--config", str(cfg)])
    assert res.exit_code == 1
    assert "不同模型" in res.output


@pytest.mark.parametrize("exists", [False, True])
def test_cli_queue_rejects_missing_or_empty_run(tmp_path, monkeypatch, exists):
    from typer.testing import CliRunner
    from claw_eval import cli

    monkeypatch.setattr(cli, "_ROOT", tmp_path)
    run = tmp_path / "no_dialogues"
    if exists:
        run.mkdir()
    result = CliRunner().invoke(cli.app, [
        "verify-queue", "--run", str(run), "--task", str(REPO / "tasks/live_upgrade"),
    ])
    assert result.exit_code == 1
    assert "没有任务 live_upgrade 的对话 trace" in result.output
    assert not (run / "verify_queue.json").exists()


def test_cli_verified_rejects_stale_queue_without_writing_report(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from claw_eval import cli

    monkeypatch.setattr(cli, "_ROOT", tmp_path)
    run = _cli_run(tmp_path)
    runner = CliRunner()
    task = str(REPO / "tasks/live_upgrade")
    result = runner.invoke(cli.app, ["verify-queue", "--run", str(run), "--task", task])
    assert result.exit_code == 0, result.output
    queue_path = run / "verify_queue.json"
    queue = load_queue(queue_path).model_copy(update={"defs_sha256": "old"})
    save_queue(queue, queue_path, force=True)
    out = tmp_path / "summary.json"
    result = runner.invoke(cli.app, [
        "e4-pilot", "--full", str(run), "--task", task, "--verified", "--out", str(out),
    ])
    assert result.exit_code == 1
    assert "版本不匹配" in result.output
    assert not out.exists()
