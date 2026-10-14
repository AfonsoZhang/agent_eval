"""§3.3 D 故障注入质控的编排:建 I1 变体 → 标注(变体 / I0a 重跑 / 声明对照)→ 汇总。

来源对话的选取按文件名排序,规则固定、不看模型输出:
- I1:排序后前 ``limit`` 通**有适用探针目标**的对话,每通 1 个变体(``pick_targets``)。
- I0a 与声明对照:排序后前 ``limit`` 通对话。目标定义 = 被错误声明翻转的那个
  flow 节点的主定义(有机会定义用机会,否则动作);I0a 用同一目标,便于配对比较。

产物全放 ``<run>/qc/``:I1 变体 trace 与 ``mutations.jsonl``、各条件的标注
(``*.nodes.json`` / ``*.nodes.i0a.json`` / ``*.nodes.hint_true.json`` /
``*.nodes.hint_wrong.json``)、变体有效性核验队列 ``qc_queue.json``。原始 trace 不动。
"""
from __future__ import annotations

from pathlib import Path

from ..experiment.labeler_qc import (
    summarize_declaration_contrast, summarize_i0a, summarize_i1, wrong_declaration,
)
from ..runner.trace_io import load_trace
from .label_run import declared_nodes_by_persona, dialogue_traces, labels_path
from .mutations import make_i1_variant, pick_targets, residual_screen
from .node_labeler import (
    NodeDefinitions, NodeLabeler, load_node_labels, save_node_labels,
    validate_label_version,
)
from .verification import (
    VerifyItem, VerifyQueue, load_queue, primary_defs, validate_queue_version,
)

QC_LIMIT = 20


def _qc_dir(run_dir: Path) -> Path:
    return Path(run_dir) / "qc"


def _probe_map(defs: NodeDefinitions) -> dict[str, str]:
    return {p: n.id for n in defs.nodes if n.kind == "opportunity" for p in n.probes}


def _contrast_plan(defs: NodeDefinitions, declared: list[str]):
    """(真实声明, 错误声明, 目标 def_id, 错误方向) 或 None。"""
    by_flow = primary_defs(defs)
    comparable = sorted(by_flow)
    wrong = wrong_declaration(declared, comparable)
    if wrong is None:
        return None
    flipped = sorted(set(wrong) ^ set(declared))[0]
    direction = "true" if flipped in wrong else "false"
    return sorted(set(declared)), wrong, by_flow[flipped].id, direction


def build_qc(run_dir: str | Path, task_dir: str | Path, defs: NodeDefinitions,
             limit: int = QC_LIMIT, force: bool = False) -> VerifyQueue:
    """生成 I1 变体与变体有效性核验队列(人工盲核:目标节点在变体里是否还发生)。"""
    run_dir = Path(run_dir)
    qc_dir = _qc_dir(run_dir)
    queue_path = qc_dir / "qc_queue.json"
    if queue_path.exists() and not force:
        raise FileExistsError(f"{queue_path} 已存在;质控样本不应在看过结果后重建")
    traces = dialogue_traces(run_dir, defs.task_id)
    if not traces:
        raise ValueError(f"{run_dir}: 没有任务 {defs.task_id} 的对话 trace")
    probe_map = _probe_map(defs)
    items, n_candidates, n_applicable = [], 0, 0
    variants_dir = qc_dir / "I1"
    for trace in traces:
        if n_applicable >= limit:
            break
        targets = pick_targets(defs, trace, probe_map)
        if not targets:
            continue
        n_candidates += 1
        def_id, probe_id = targets[0]
        variant = make_i1_variant(trace, variants_dir, def_id, probe_id)
        if variant is None:
            continue
        n_applicable += 1
        start, messages, _ = load_trace(variant)
        _, source_messages, _ = load_trace(trace)
        removed = next(m.text for m in source_messages
                       if m.is_probe and m.probe_id == probe_id)
        items.append(VerifyItem(
            item_id=f"{start['trace_id']}|{def_id}", trace_id=start["trace_id"],
            trace_path=str(variant), script_id=start.get("persona_id", ""),
            def_id=def_id, flow_node=next(n.flow_node for n in defs.nodes
                                          if n.id == def_id),
            reason="mutation_residual",
            # 残余筛命中的轮号只给后续排查参考,不给核对人看(盲核)
            primary_status=",".join(map(str, residual_screen(messages, removed)))))
    queue = VerifyQueue(task_id=defs.task_id, dataset=f"{run_dir.name}/qc",
                        defs_sha256=defs.sha256(), items=items,
                        counts={"i1_candidates": n_candidates,
                                "i1_applicable": n_applicable})
    from ..experiment.storage import atomic_write_json
    qc_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(queue_path, queue.model_dump())
    return queue


def _sources(run_dir: Path, defs: NodeDefinitions, limit: int) -> list[Path]:
    return dialogue_traces(run_dir, defs.task_id)[:limit]


def label_qc(run_dir: str | Path, task_dir: str | Path, defs: NodeDefinitions,
             labeler: NodeLabeler, nocache_labeler: NodeLabeler,
             limit: int = QC_LIMIT) -> dict:
    """标 I1 变体(可走缓存)、I0a 重跑与声明对照(必须绕缓存)。已有同版本产物跳过。"""
    run_dir = Path(run_dir)
    qc_dir = _qc_dir(run_dir)
    queue = load_queue(qc_dir / "qc_queue.json")
    validate_queue_version(queue, defs)
    declared_by = declared_nodes_by_persona(task_dir)
    stats = {"i1": 0, "i0a": 0, "hint_true": 0, "hint_wrong": 0, "skipped": 0}

    def fresh(path: Path) -> bool:
        return (path.exists()
                and load_node_labels(path).defs_sha256 == defs.sha256())

    for item in queue.items:
        variant = Path(item.trace_path)
        out = labels_path(variant)
        if fresh(out):
            stats["skipped"] += 1
            continue
        start, messages, _ = load_trace(variant)
        save_node_labels(labeler.label(defs, messages, trace_id=start["trace_id"]), out)
        stats["i1"] += 1

    for trace in _sources(run_dir, defs, limit):
        start, messages, _ = load_trace(trace)
        trace_id = str(start.get("trace_id", trace.stem))
        base = qc_dir / trace.name
        plan = _contrast_plan(defs, declared_by.get(start.get("persona_id", ""), []))
        conditions = [("i0a", None)]
        if plan is not None:
            conditions += [("hint_true", plan[0]), ("hint_wrong", plan[1])]
        for slot, hint in conditions:
            out = labels_path(base, slot)
            if fresh(out):
                stats["skipped"] += 1
                continue
            save_node_labels(nocache_labeler.label(
                defs, messages, trace_id=trace_id, declared_hint=hint), out)
            stats[slot] += 1
    return stats


def summarize_qc(run_dir: str | Path, task_dir: str | Path, defs: NodeDefinitions,
                 verdicts: dict, limit: int = QC_LIMIT) -> dict:
    run_dir = Path(run_dir)
    qc_dir = _qc_dir(run_dir)
    queue = load_queue(qc_dir / "qc_queue.json")
    validate_queue_version(queue, defs)
    declared_by = declared_nodes_by_persona(task_dir)
    sources = {str(load_trace(t)[0].get("trace_id", t.stem)): t
               for t in dialogue_traces(run_dir, defs.task_id)}

    def checked_labels(path: Path):
        labels = load_node_labels(path)
        validate_label_version(labels, defs)
        return labels

    pairs, pending = [], 0
    for item in queue.items:
        variant = Path(item.trace_path)
        start, _, _ = load_trace(variant)
        source = sources.get(start["mutation"]["source_trace_id"])
        variant_labels = labels_path(variant)
        verdict = verdicts.get((item.trace_id, item.def_id))
        # 未核验或未标注的变体不能悄悄当「无效」丢出分母,单列 pending
        if (verdict is None or source is None or not labels_path(source).exists()
                or not variant_labels.exists()):
            pending += 1
            continue
        # 有效 = 人工确认目标节点在变体里已不发生
        valid = verdict.verdict == "not_occurred"
        pairs.append((checked_labels(labels_path(source)),
                      checked_labels(variant_labels), item.def_id, valid))
    not_applicable = queue.counts.get("i1_candidates", 0) - queue.counts.get(
        "i1_applicable", 0)
    i1 = summarize_i1(pairs)
    i1["n_candidates"] += not_applicable

    i0a_pairs, triples, target = [], [], None
    for trace in _sources(run_dir, defs, limit):
        start, _, _ = load_trace(trace)
        base = qc_dir / trace.name
        plan = _contrast_plan(defs, declared_by.get(start.get("persona_id", ""), []))
        if plan is None or not labels_path(trace).exists():
            continue
        target = target or plan[2]
        original = checked_labels(labels_path(trace))
        if labels_path(base, "i0a").exists():
            i0a_pairs.append((original, checked_labels(labels_path(base, "i0a"))))
        if labels_path(base, "hint_true").exists() and labels_path(base, "hint_wrong").exists():
            triples.append((original, checked_labels(labels_path(base, "hint_true")),
                            checked_labels(labels_path(base, "hint_wrong")),
                            plan[2], plan[3]))
    i0a = summarize_i0a(i0a_pairs, target) if target else None
    contrast = summarize_declaration_contrast(
        triples, i0a["rate"] if i0a else None)
    return {"i1": i1, "i1_pending_items": pending, "i0a": i0a,
            "i0a_target_def": target, "declaration_contrast": contrast}
