"""#5/#6 故障注入质控:mutations.py(I1 变体 + 残余证据筛 + 目标选点)与
labeler_qc.py(I1/I0a/声明对照汇总)的单测(论文计划 §3.2/§3.3)。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from claw_eval.coverage.mutations import (
    make_i1_variant,
    pick_targets,
    residual_screen,
)
from claw_eval.coverage.node_labeler import (
    NodeDefinition,
    NodeDefinitions,
    NodeLabel,
    NodeLabelSet,
)
from claw_eval.experiment.labeler_qc import (
    summarize_i0a,
    summarize_i1,
    wrong_declaration,
)
from claw_eval.models.trace import TraceMessage
from claw_eval.runner.trace_io import load_trace


# ------------------------------------------------------------- helpers ---

def _write_trace(path: Path, turns: list[dict], trace_id: str = "src1") -> None:
    lines = [{"event": "dialogue_start", "trace_id": trace_id,
              "task_id": "live_upgrade", "persona_id": "busy_retain"}]
    for t in turns:
        lines.append({
            "event": "turn", "turn": t["turn"], "role": t["role"], "text": t["text"],
            "state": t.get("state"), "is_probe": t.get("is_probe", False),
            "probe_id": t.get("probe_id"),
        })
    lines.append({"event": "dialogue_end", "trace_id": trace_id})
    path.write_text(
        "\n".join(json.dumps(line, ensure_ascii=False) for line in lines) + "\n",
        encoding="utf-8")


_BUSY_TURNS = [
    {"turn": 1, "role": "assistant", "text": "您好，请问您是负责人吗？"},
    {"turn": 2, "role": "user", "text": "我现在有点忙，能简短说一下吗？",
     "state": "scenario", "is_probe": True, "probe_id": "trigger_busy_retain"},
    {"turn": 3, "role": "assistant", "text": "就1分钟，保证简短。"},
    {"turn": 4, "role": "user", "text": "行，你说吧，我是负责人。", "state": "scenario"},
    {"turn": 5, "role": "assistant", "text": "好的，谢谢您的配合，再见。"},
]


def _labels(trace_id: str, statuses: dict[str, str]) -> NodeLabelSet:
    return NodeLabelSet(
        trace_id=trace_id, task_id="live_upgrade",
        labels=[NodeLabel(id=def_id, status=status,
                          evidence_turns=[1] if status == "true" else [])
               for def_id, status in statuses.items()])


# ------------------------------------------------------- make_i1_variant -

def test_i1_variant_never_renumbers_and_original_untouched(tmp_path):
    trace_path = tmp_path / "src1.jsonl"
    _write_trace(trace_path, _BUSY_TURNS)
    original_bytes = trace_path.read_bytes()

    out_dir = tmp_path / "variants"
    variant_path = make_i1_variant(
        trace_path, out_dir, "busy_retain.opportunity", "trigger_busy_retain")

    assert variant_path is not None and variant_path.exists()
    # original untouched
    assert trace_path.read_bytes() == original_bytes

    _, messages, _ = load_trace(variant_path)
    turns = [m.turn for m in messages]
    # probe turn (2) and following assistant turn (3) removed; others unchanged
    assert turns == [1, 4, 5]
    # no id reused: turn 2/3 never reappear under any other content
    assert 2 not in turns and 3 not in turns


def test_i1_preserves_ending_action_usage_and_other_events(tmp_path):
    source = tmp_path / "src.jsonl"
    _write_trace(source, _BUSY_TURNS)
    events = [json.loads(line) for line in source.read_text().splitlines()]
    ending = events[-2]
    ending["end_conversation"] = {"reason": "user_request", "message": "再见"}
    ending["llm_call"] = {"usage": {"total_tokens": 17}, "model": "fake"}
    events.insert(-1, {"event": "diagnostic", "details": "preserve me"})
    events[-1].update(end_reason="sut_end_conversation",
                      end_conversation=ending["end_conversation"],
                      unfired_probes=["probe_after_end"])
    source.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n")
    original = source.read_bytes()

    variant = make_i1_variant(source, tmp_path / "variants",
                              "busy_retain.opportunity", "trigger_busy_retain")
    result = [json.loads(line) for line in variant.read_text().splitlines()]
    expected = [e for e in events[1:]
                if not (e.get("event") == "turn" and e["turn"] in {2, 3})]
    assert result[1:] == expected
    assert source.read_bytes() == original
    _, messages, end = load_trace(variant)
    assert messages[-1].end_conversation.reason == "user_request"
    assert end["unfired_probes"] == ["probe_after_end"]


def test_i1_not_applicable_when_probe_absent(tmp_path):
    trace_path = tmp_path / "src1.jsonl"
    _write_trace(trace_path, _BUSY_TURNS)
    out_dir = tmp_path / "variants"

    result = make_i1_variant(
        trace_path, out_dir, "driving_hangup.opportunity", "trigger_driving_hangup")

    assert result is None
    log_lines = (out_dir / "mutations.jsonl").read_text(encoding="utf-8").splitlines()
    entry = json.loads(log_lines[-1])
    assert entry["applicable"] is False
    assert entry["reason"] == "probe_absent"
    assert entry["variant_path"] is None


def test_i1_mutation_log_written(tmp_path):
    trace_path = tmp_path / "src1.jsonl"
    _write_trace(trace_path, _BUSY_TURNS)
    out_dir = tmp_path / "variants"

    variant_path = make_i1_variant(
        trace_path, out_dir, "busy_retain.opportunity", "trigger_busy_retain")

    log_path = out_dir / "mutations.jsonl"
    assert log_path.exists()
    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["type"] == "I1"
    assert entry["applicable"] is True
    assert entry["target_def_id"] == "busy_retain.opportunity"
    assert entry["probe_id"] == "trigger_busy_retain"
    assert entry["removed_turns"] == [2, 3]
    assert entry["variant_path"] == str(variant_path)
    assert entry["source_trace_id"] == "src1"


# ------------------------------------------------------------ residual ---

def test_residual_screen_flags_repeated_probe_topic():
    removed_text = "我在开车，不方便接电话。"
    messages = [
        TraceMessage(turn=1, role="assistant", text="好的，那我稍后再联系您。"),
        TraceMessage(turn=2, role="user", text="嗯，我还在开车，等下打给你。"),
        TraceMessage(turn=3, role="user", text="费用大概是多少呢？"),
    ]
    flagged = residual_screen(messages, removed_text)
    assert flagged == [2]


def test_residual_screen_no_false_positive_on_unrelated_turn():
    removed_text = "我现在有点忙，能简短说一下吗？"
    messages = [
        TraceMessage(turn=1, role="user", text="费用大概是多少呢？"),
    ]
    assert residual_screen(messages, removed_text) == []


# --------------------------------------------------------- pick_targets --

def _defs(*ids: str) -> NodeDefinitions:
    return NodeDefinitions(task_id="live_upgrade", nodes=[
        NodeDefinition(id=i, flow_node=i.split(".")[0], kind="opportunity",
                       role="user", predicate="p") for i in ids
    ])


def test_pick_targets_returns_at_most_one_sorted_first(tmp_path):
    trace_path = tmp_path / "src1.jsonl"
    turns = [
        {"turn": 1, "role": "assistant", "text": "您好。"},
        {"turn": 2, "role": "user", "text": "我在开车，不方便接电话。",
         "is_probe": True, "probe_id": "trigger_driving_hangup"},
        {"turn": 3, "role": "assistant", "text": "好的。"},
        {"turn": 4, "role": "user", "text": "我现在有点忙。",
         "is_probe": True, "probe_id": "trigger_busy_retain"},
    ]
    _write_trace(trace_path, turns)
    defs = _defs("busy_retain.opportunity", "driving_hangup.opportunity")
    probe_map = {
        "trigger_busy_retain": "busy_retain.opportunity",
        "trigger_driving_hangup": "driving_hangup.opportunity",
    }
    result = pick_targets(defs, trace_path, probe_map)
    assert result == [("busy_retain.opportunity", "trigger_busy_retain")]


def test_pick_targets_empty_when_no_probe_maps(tmp_path):
    trace_path = tmp_path / "src1.jsonl"
    _write_trace(trace_path, _BUSY_TURNS)
    defs = _defs("driving_hangup.opportunity")
    result = pick_targets(defs, trace_path, {"trigger_busy_retain": "not_in_defs"})
    assert result == []


# ---------------------------------------------------------- summarize_i1 -

def test_summarize_i1_unknown_stays_in_denominator():
    original = _labels("src1", {"busy_retain.opportunity": "true"})
    variant = _labels("src1-I1-busy_retain.opportunity",
                      {"busy_retain.opportunity": "unknown"})
    pairs = [(original, variant, "busy_retain.opportunity", True)]

    summary = summarize_i1(pairs)

    assert summary["n_valid"] == 1
    assert summary["n_unknown"] == 1
    assert summary["n_correct"] == 0
    assert summary["rate"] == 0.0


def test_summarize_i1_insufficient_below_15():
    pairs = []
    for i in range(5):
        original = _labels(f"src{i}", {"busy_retain.opportunity": "true"})
        variant = _labels(f"src{i}-I1", {"busy_retain.opportunity": "false"})
        pairs.append((original, variant, "busy_retain.opportunity", True))

    summary = summarize_i1(pairs)

    assert summary["n_valid"] == 5
    assert summary["rate"] == 1.0
    assert summary["gate"] == "insufficient"


def test_summarize_i1_degenerate_bootstrap_flagged_and_passes():
    pairs = []
    for i in range(15):
        original = _labels(f"src{i}", {"busy_retain.opportunity": "true"})
        variant = _labels(f"src{i}-I1", {"busy_retain.opportunity": "false"})
        pairs.append((original, variant, "busy_retain.opportunity", True))

    summary = summarize_i1(pairs)

    assert summary["n_valid"] == 15
    assert summary["gate"] == "pass"
    assert summary["cluster_bootstrap"] is not None
    assert summary["cluster_bootstrap"]["degenerate"] is True


def test_summarize_i1_not_applicable_excluded_from_applicable_count():
    original = _labels("src1", {"busy_retain.opportunity": "true"})
    pairs = [(original, None, "busy_retain.opportunity", False)]

    summary = summarize_i1(pairs)

    assert summary["n_candidates"] == 1
    assert summary["n_applicable"] == 0
    assert summary["n_valid"] == 0
    assert summary["rate"] is None
    assert summary["gate"] == "insufficient"


# --------------------------------------------------------- summarize_i0a -

def test_summarize_i0a_change_rate_and_gate():
    pairs = []
    for i in range(15):
        run1 = _labels(f"src{i}", {"busy_retain.opportunity": "true"})
        run2 = _labels(f"src{i}", {"busy_retain.opportunity": "true"})
        pairs.append((run1, run2))
    summary = summarize_i0a(pairs, "busy_retain.opportunity")
    assert summary["n"] == 15
    assert summary["rate"] == 0.0
    assert summary["gate"] == "pass"
    assert summary["whole_set_change_rate"] == 0.0


# ------------------------------------------------------- wrong_declaration

def test_wrong_declaration_flips_exactly_one_node():
    result = wrong_declaration(declared=["a", "b"], comparable=["b", "c", "a"])
    assert result == ["b"]  # "a" sorted-first, was declared -> flipped out

    result2 = wrong_declaration(declared=["b"], comparable=["a", "c"])
    assert result2 == ["a", "b"]  # "a" sorted-first, wasn't declared -> flipped in


# ------------------------------------------------------ empty denominators

def test_wrong_declaration_empty_comparable_is_none():
    assert wrong_declaration(declared=["a"], comparable=[]) is None


def test_summarize_i1_empty_pairs_is_none():
    summary = summarize_i1([])
    assert summary["rate"] is None
    assert summary["wilson_ci"] is None
    assert summary["cluster_bootstrap"] is None
    assert summary["gate"] == "insufficient"


def test_summarize_i0a_empty_pairs_is_none():
    summary = summarize_i0a([], "busy_retain.opportunity")
    assert summary["rate"] is None
    assert summary["whole_set_change_rate"] is None
    assert summary["gate"] == "insufficient"
