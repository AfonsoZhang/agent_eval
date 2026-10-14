"""E4-pilot 汇总:剧本级声明召回率 |D∩O|/|D| 的分布、聚类 bootstrap CI 与门槛判定。

口径(论文计划 §3 E4-pilot、§3.1):
- D = 剧本 `covers_flow_nodes`(去重);O = 节点标注器判「测到了」的 flow 节点
  (`measured_flow_nodes`:分支看机会,主线看动作)。另按 opportunity / action
  各报一份,只在同类型内比较。
- 标注为 unknown 的节点主口径按「未到达」计;另报 unknown 按到达计的上界,
  判定若因此翻转就明确标出,不悄悄取有利的一侧。
- D 里没有节点定义的 flow 节点不进分母,单列 `undefined_declared`。
- 聚类 = 剧本;bootstrap 2000 次、seed=20260920、95% CI。bootstrap 退化(所有
  重采样值相同,例如全部召回 1.0)时不把零宽区间当作无不确定性,改用按节点
  合并的 Wilson 区间并标 `interval_method=wilson_pooled_fallback`。
- 只有完整 prompt 配置决定门槛:CI 上界 < 0.95 → advance(缺口明确);
  下界 ≥ 0.95 → narrow(缺口小,收窄/转路线);跨 0.95 → uncertain。
  裁剪配置只作诊断。节点定义未冻结或标注器未过校验时,判定一律标 provisional。
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..coverage.extractor import measured_flow_nodes
from ..coverage.node_labeler import (
    NodeDefinitions, NodeLabelSet, load_node_labels, reached_flow_nodes,
    validate_label_version,
)
from .statistics import cluster_paired_bootstrap, wilson_interval

THRESHOLD = 0.95
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20260920


@dataclass
class PilotCase:
    trace_id: str
    script_id: str
    declared: list[str]
    labels: NodeLabelSet


@dataclass
class CaseRecall:
    trace_id: str
    script_id: str
    declared: list[str]
    tested: list[str]
    missed: list[str]
    unexpected: list[str]
    unknown: list[str]
    undefined_declared: list[str]
    recall: float | None
    recall_unknown_as_reached: float | None
    by_kind: dict[str, float | None] = field(default_factory=dict)


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def case_recall(case: PilotCase, defs: NodeDefinitions) -> CaseRecall:
    defined = {node.flow_node for node in defs.nodes}
    kinds: dict[str, set[str]] = {}
    for node in defs.nodes:
        kinds.setdefault(node.flow_node, set()).add(node.kind)
    declared = sorted(set(case.declared))
    in_scope = [n for n in declared if n in defined]
    undefined = [n for n in declared if n not in defined]

    tested = set(measured_flow_nodes(case.labels, defs))
    # 「测到了」所依据那条定义被判 unknown 的 flow 节点
    by_id = case.labels.by_id()
    unknown = set()
    for node in defs.nodes:
        primary = "opportunity" if "opportunity" in kinds[node.flow_node] else "action"
        if node.kind == primary:
            label = by_id.get(node.id)
            if label is None or label.status == "unknown":
                unknown.add(node.flow_node)

    hit = [n for n in in_scope if n in tested]
    upper = [n for n in in_scope if n in tested or n in unknown]
    by_kind: dict[str, float | None] = {}
    for kind in ("opportunity", "action"):
        denom = [n for n in in_scope if kind in kinds[n]]
        reached = reached_flow_nodes(case.labels, defs, kind)
        by_kind[kind] = _ratio(sum(1 for n in denom if n in reached), len(denom))
    return CaseRecall(
        trace_id=case.trace_id, script_id=case.script_id, declared=declared,
        tested=sorted(tested), missed=[n for n in in_scope if n not in tested],
        unexpected=sorted(tested - set(declared)),
        unknown=sorted(unknown & set(in_scope)), undefined_declared=undefined,
        recall=_ratio(len(hit), len(in_scope)),
        recall_unknown_as_reached=_ratio(len(upper), len(in_scope)),
        by_kind=by_kind)


def _interval(values_by_script: dict[str, list[float]],
              hits: int, total: int) -> dict[str, Any]:
    values_by_script = {k: v for k, v in values_by_script.items() if v}
    if not values_by_script:
        return {"point": None, "ci_low": None, "ci_high": None,
                "n_cases": 0, "n_scripts": 0, "interval_method": None}
    boot = cluster_paired_bootstrap(values_by_script, samples=BOOTSTRAP_SAMPLES,
                                    seed=BOOTSTRAP_SEED)
    out = {"point": boot["point"], "ci_low": boot["ci_low"],
           "ci_high": boot["ci_high"], "n_cases": boot["n_pairs"],
           "n_scripts": boot["n_clusters"],
           "interval_method": "cluster_bootstrap"}
    if boot["degenerate"] or boot["n_clusters"] < 2:
        lo, hi = wilson_interval(hits, total) if total else (None, None)
        out.update(ci_low=lo, ci_high=hi,
                   interval_method="wilson_pooled_fallback")
    return out


def gate(ci_low: float | None, ci_high: float | None,
         threshold: float = THRESHOLD) -> str:
    if ci_low is None or ci_high is None:
        return "no-data"
    if ci_high < threshold:
        return "advance"
    if ci_low >= threshold:
        return "narrow"
    return "uncertain"


def summarize_config(cases: Iterable[PilotCase],
                     defs: NodeDefinitions) -> dict[str, Any]:
    recalls = [case_recall(case, defs) for case in cases]

    def collect(attr: str, kind: str | None = None):
        by_script: dict[str, list[float]] = {}
        for r in recalls:
            value = r.by_kind.get(kind) if kind else getattr(r, attr)
            if value is not None:
                by_script.setdefault(r.script_id, []).append(value)
        return by_script

    in_scope_total = sum(len(r.declared) - len(r.undefined_declared) for r in recalls)
    hits = sum(len(r.declared) - len(r.undefined_declared) - len(r.missed)
               for r in recalls)
    upper_hits = hits + sum(len(set(r.missed) & set(r.unknown)) for r in recalls)
    primary = _interval(collect("recall"), hits, in_scope_total)
    upper = _interval(collect("recall_unknown_as_reached"), upper_hits,
                      in_scope_total)

    per_script: dict[str, dict[str, Any]] = {}
    for r in recalls:
        entry = per_script.setdefault(r.script_id, {
            "declared": r.declared, "recalls": [], "missed": {}, "unexpected": {}})
        entry["recalls"].append(r.recall)
        for node in r.missed:
            entry["missed"][node] = entry["missed"].get(node, 0) + 1
        for node in r.unexpected:
            entry["unexpected"][node] = entry["unexpected"].get(node, 0) + 1

    missed_nodes: dict[str, int] = {}
    for r in recalls:
        for node in r.missed:
            missed_nodes[node] = missed_nodes.get(node, 0) + 1
    return {
        "n_cases": len(recalls),
        "recall": primary,
        "recall_unknown_as_reached": upper,
        "by_kind": {kind: _interval(collect("", kind), 0, 0)
                    for kind in ("opportunity", "action")},
        "cases_fully_recalled": sum(1 for r in recalls if r.recall == 1.0),
        "missed_nodes": dict(sorted(missed_nodes.items(),
                                    key=lambda kv: (-kv[1], kv[0]))),
        "unknown_labels": sum(len(r.unknown) for r in recalls),
        "undefined_declared": sorted({n for r in recalls
                                      for n in r.undefined_declared}),
        "per_script": per_script,
        "cases": [r.__dict__ for r in recalls],
    }


def summarize_pilot(full: list[PilotCase], cropped: list[PilotCase] | None,
                    defs: NodeDefinitions, labeler_validated: bool = False,
                    threshold: float = THRESHOLD) -> dict[str, Any]:
    full_summary = summarize_config(full, defs)
    decision = gate(full_summary["recall"]["ci_low"],
                    full_summary["recall"]["ci_high"], threshold)
    decision_upper = gate(full_summary["recall_unknown_as_reached"]["ci_low"],
                          full_summary["recall_unknown_as_reached"]["ci_high"],
                          threshold)
    provisional_reasons = []
    if defs.status != "frozen":
        provisional_reasons.append("node_defs 未冻结")
    if not labeler_validated:
        provisional_reasons.append("标注器未过冻结检验集校验(§3 E4 标注器校验)")
    label_defs = {c.labels.defs_sha256 for c in full + (cropped or [])}
    if label_defs - {defs.sha256()}:
        provisional_reasons.append("部分标注基于与当前不同的 node_defs 版本")
    return {
        "threshold": threshold,
        "decision": decision,
        "decision_if_unknown_reached": decision_upper,
        "decision_sensitive_to_unknown": decision != decision_upper,
        "provisional": bool(provisional_reasons),
        "provisional_reasons": provisional_reasons,
        "defs_sha256": defs.sha256(),
        "defs_status": defs.status,
        "full": full_summary,
        "cropped": summarize_config(cropped, defs) if cropped else None,
    }


def load_pilot_cases(run_dir: str | Path,
                     declared_by_persona: dict[str, list[str]]) -> list[PilotCase]:
    """读 `traces/<label>/` 下每通对话的 `.nodes.json`;缺标注直接报错。"""
    import json
    run_dir = Path(run_dir)
    cases, missing = [], []
    for trace in sorted(run_dir.glob("*.jsonl")):
        with open(trace, encoding="utf-8") as f:
            first = json.loads(f.readline() or "{}")
        if first.get("event") != "dialogue_start":
            continue
        persona_id = first.get("persona_id", "")
        labels_path = trace.with_suffix(".nodes.json")
        if not labels_path.exists():
            missing.append(trace.name)
            continue
        if persona_id not in declared_by_persona:
            raise ValueError(f"{trace.name}: 找不到剧本 {persona_id} 的声明节点")
        cases.append(PilotCase(
            trace_id=str(first.get("trace_id", trace.stem)),
            script_id=persona_id, declared=declared_by_persona[persona_id],
            labels=load_node_labels(labels_path)))
    if missing:
        raise FileNotFoundError(
            f"{run_dir} 有 {len(missing)} 通缺节点标注,先跑 label-nodes: "
            + ", ".join(missing[:5]))
    return cases


# ================================================== §3.3 核对后的汇总 ==

def _weighted_ratio_ci(rows: list[tuple[str, float, int]]) -> dict[str, Any]:
    """rows = (cluster=trace_id, weight, y∈{0,1});加权比例 + 按对话聚类 bootstrap。"""
    import random as _random
    if not rows:
        return {"point": None, "ci_low": None, "ci_high": None, "n": 0,
                "degenerate": None}
    clusters: dict[str, list[tuple[float, int]]] = {}
    for cluster, w, y in rows:
        clusters.setdefault(cluster, []).append((w, y))
    keys = sorted(clusters)

    def ratio(groups):
        num = sum(w * y for g in groups for w, y in g)
        den = sum(w for g in groups for w, _ in g)
        return num / den if den else 0.0

    point = ratio(clusters.values())
    rng = _random.Random(BOOTSTRAP_SEED)
    boot = sorted(ratio([clusters[keys[rng.randrange(len(keys))]] for _ in keys])
                  for _ in range(BOOTSTRAP_SAMPLES))
    lo = boot[int(0.025 * BOOTSTRAP_SAMPLES)]
    hi = boot[min(BOOTSTRAP_SAMPLES - 1, int(0.975 * BOOTSTRAP_SAMPLES) - 1)]
    degenerate = boot[0] == boot[-1]
    if degenerate:
        # 零宽区间不代表没有不确定性;退回未加权 Wilson(忽略聚类与权重)
        n = len(rows)
        lo, hi = wilson_interval(sum(y for _, _, y in rows), n)
    return {"point": point, "ci_low": lo, "ci_high": hi, "n": len(rows),
            "degenerate": degenerate}


def summarize_verified(cases: list[PilotCase], defs: NodeDefinitions, queue,
                       verdicts: dict, probe: dict[str, dict[str, list[int]]],
                       threshold: float = THRESHOLD,
                       precision_gate: float = 0.85,
                       agree_error_gate: float = 0.10) -> dict[str, Any]:
    """§3.3 B/C:用人工结论与探针真值修正召回率,并给出 R 的区间与门槛判定。

    ``queue`` 为 VerifyQueue;``verdicts`` 为 (trace_id, def_id) → HumanVerdict
    (已按 defs 哈希过滤);``probe`` 为 trace_id → 探针真值(def_id → 轮)。
    """
    from ..coverage.verification import primary_defs, validate_queue_version

    validate_queue_version(queue, defs)
    for case in cases:
        validate_label_version(case.labels, defs)
    by_flow = primary_defs(defs)
    selected = {i.item_id: i for i in queue.items}
    classes = {row["item_id"]: row["class"] for row in queue.population}

    # --- 漏测判定精确率 p 与一致条目错误率 e ---------------------------------
    miss_rows, agree_rows = [], []
    undeterminable = {"miss": 0, "agree_sample": 0, "disagree": 0}
    pending = 0
    for item in queue.items:
        v = verdicts.get((item.trace_id, item.def_id))
        if v is None:
            pending += 1
            continue
        if v.verdict == "undeterminable":
            undeterminable[item.reason] = undeterminable.get(item.reason, 0) + 1
            continue
        if item.reason == "miss":
            miss_rows.append((item.trace_id, item.weight,
                              int(v.verdict == "not_occurred")))
        elif item.reason == "agree_sample":
            agree_rows.append((item.trace_id, item.weight,
                               int(v.verdict == "not_occurred")))
    precision = _weighted_ratio_ci(miss_rows)
    n_agree = len(agree_rows)
    errors = sum(y for _, _, y in agree_rows)
    e_hat = errors / n_agree if n_agree else None
    e_lo, e_hi = wilson_interval(errors, n_agree) if n_agree else (None, None)

    # --- 每通召回率,按 (e, p) 参数化 -----------------------------------------
    p_hat, p_lo, p_hi = precision["point"], precision["ci_low"], precision["ci_high"]
    status_counts: dict[str, int] = {}

    def case_parts(case: PilotCase) -> dict[str, float] | None:
        parts = {"reached": 0, "missed": 0, "undet": 0,
                 "agree_unverified": 0, "miss_unverified": 0, "total": 0}
        for flow_node in sorted(set(case.declared)):
            node = by_flow.get(flow_node)
            if node is None:
                continue
            parts["total"] += 1
            item_id = f"{case.trace_id}|{node.id}"
            if node.id in probe.get(case.trace_id, {}):
                key = "reached"
            elif (case.trace_id, node.id) in verdicts:
                verdict = verdicts[(case.trace_id, node.id)].verdict
                key = {"occurred": "reached", "not_occurred": "missed",
                       "undeterminable": "undet"}[verdict]
            elif item_id in selected:
                key = "pending"
            else:
                klass = classes.get(item_id)
                key = {"agree": "agree_unverified", "miss": "miss_unverified"}.get(
                    klass, "pending")
            if key == "pending":
                return None
            parts[key] += 1
            status_counts[key] = status_counts.get(key, 0) + 1
        return parts if parts["total"] else None

    parts_by_case = [(c, case_parts(c)) for c in cases]
    complete = all(parts is not None for _, parts in parts_by_case)

    def recall_at(e: float | None, p: float | None, undet_reached: bool):
        by_script: dict[str, list[float]] = {}
        hits_total = total = 0.0
        for case, parts in parts_by_case:
            if parts is None:
                continue
            hits = (parts["reached"]
                    + (1 - (e or 0.0)) * parts["agree_unverified"]
                    + (1 - (p if p is not None else 1.0)) * parts["miss_unverified"]
                    + (parts["undet"] if undet_reached else 0))
            by_script.setdefault(case.script_id, []).append(hits / parts["total"])
            hits_total += hits
            total += parts["total"]
        return _interval(by_script, round(hits_total), int(total))

    r_point = recall_at(e_hat, p_hat, undet_reached=False)
    r_low = recall_at(e_hi, p_hi, undet_reached=False)
    r_high = recall_at(e_lo, p_lo, undet_reached=True)
    if not complete or pending:
        decision = "incomplete"
    else:
        low_gate = gate(r_low["ci_low"], r_low["ci_high"], threshold)
        high_gate = gate(r_high["ci_low"], r_high["ci_high"], threshold)
        decision = low_gate if low_gate == high_gate else "uncertain"

    flags = []
    if p_hat is not None and p_hat < precision_gate:
        flags.append(f"漏测判定精确率 {p_hat:.3f} < {precision_gate}:先修节点定义或"
                     "标注器,本数据集改作开发集(§3.3 B)")
    if e_hat is not None and e_hat > agree_error_gate:
        flags.append(f"一致条目错误率 {e_hat:.3f} > {agree_error_gate}:一致条目改为"
                     "全量核对(§3.3 C)")
    if not defs.probes_confirmed:
        flags.append("探针话术未经人工确认(probes_confirmed=false)")
    if defs.status != "frozen":
        flags.append("node_defs 未冻结")
    return {
        "decision": decision,
        "pending_items": pending,
        "queue_counts": queue.counts,
        "miss_precision": precision,
        "agree_error": {"point": e_hat, "ci_low": e_lo, "ci_high": e_hi,
                        "n": n_agree},
        "undeterminable": undeterminable,
        "recall_point": r_point,
        "recall_low": r_low,
        "recall_high": r_high,
        "resolution_counts": status_counts,
        "flags": flags,
    }
