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
