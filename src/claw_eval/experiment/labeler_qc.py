"""标注器故障注入质控汇总(论文计划 §3.3 D 缩减后:I1 + I0a + §3.2 C 声明对照)。

只做纯函数汇总,不跑标注、不调 LLM、不碰 trace 文件 —— 输入是调用方已经
拿到的 :class:`~claw_eval.coverage.node_labeler.NodeLabelSet`。所有函数返回
普通 dict,空分母一律 ``None``(N/A),不用 0 冒充。

口径(§3.2 D):
- unknown 记作关系判定失败,但**留在分母里**,不得从分母里删掉。
- 「有效」(valid)只由人工核验决定(残余证据 / 前置条件 / 语义有效性),
  本模块从不自己判定有效性,只按调用方给的 ``valid`` 标记过滤。
- 操作门槛是工程筛查线,不是可靠率的置信下界(§3.2 D 末句)。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Literal

from ..coverage.node_labeler import NodeLabelSet
from .statistics import cluster_paired_bootstrap, wilson_interval

Gate = Literal["pass", "insufficient", "fail"]

_MIN_N = 15


def _target_status(labels: NodeLabelSet | None, def_id: str) -> str | None:
    if labels is None:
        return None
    label = labels.by_id().get(def_id)
    return label.status if label is not None else None


def _rate_block(n_success: int, n_total: int) -> dict:
    """Wilson 区间 + 聚类 bootstrap 的公共外壳,空分母给 None。"""
    if n_total <= 0:
        return {"rate": None, "wilson_ci": None}
    return {
        "rate": n_success / n_total,
        "wilson_ci": wilson_interval(n_success, n_total),
    }


def _gate(n_valid: int, rate: float | None, *, target: float,
         direction: Literal["ge", "le"]) -> Gate:
    if n_valid < _MIN_N:
        return "insufficient"
    if rate is None:
        return "insufficient"
    ok = rate >= target if direction == "ge" else rate <= target
    return "pass" if ok else "fail"


# --------------------------------------------------------------- I1 ------

def summarize_i1(pairs: list[tuple[NodeLabelSet, NodeLabelSet | None, str, bool]]
                 ) -> dict:
    """I1 证据移除的汇总。

    每个元素 ``(original_labels, variant_labels, target_def_id, valid)``:
    ``variant_labels`` 为 ``None`` 表示该候选不适用(探针轮不存在,
    :func:`~claw_eval.coverage.mutations.make_i1_variant` 返回了 ``None``),
    计入 n_candidates 但不计入 n_applicable。``valid`` 只对
    ``variant_labels is not None`` 的条目有意义,表示人工核验「无残余证据」。

    正确关系:原始判 true 且变体判 false(§3.2 表格「目标原本为真、变异后
    为假」)。variant 判 unknown 算失败,但仍计入分母(§3.2 D)。
    """
    n_candidates = len(pairs)
    applicable = [(o, v, d, valid) for (o, v, d, valid) in pairs if v is not None]
    n_applicable = len(applicable)
    valid_pairs = [(o, v, d) for (o, v, d, valid) in applicable if valid]
    n_valid = len(valid_pairs)

    n_unknown = 0
    correct = 0
    deltas_by_cluster: dict[str, list[float]] = defaultdict(list)
    for original, variant, def_id in valid_pairs:
        orig_status = _target_status(original, def_id)
        var_status = _target_status(variant, def_id)
        if var_status == "unknown":
            n_unknown += 1
        is_correct = orig_status == "true" and var_status == "false"
        correct += int(is_correct)
        cluster = original.trace_id or "unknown_source"
        deltas_by_cluster[cluster].append(1.0 if is_correct else 0.0)

    rate_block = _rate_block(correct, n_valid)
    bootstrap = (cluster_paired_bootstrap(deltas_by_cluster)
                if deltas_by_cluster else None)

    return {
        "n_candidates": n_candidates,
        "n_applicable": n_applicable,
        "n_valid": n_valid,
        "n_unknown": n_unknown,
        "n_correct": correct,
        **rate_block,
        "cluster_bootstrap": bootstrap,
        "gate": _gate(n_valid, rate_block["rate"], target=0.80, direction="ge"),
    }


# -------------------------------------------------------------- I0a ------

def summarize_i0a(pairs: list[tuple[NodeLabelSet, NodeLabelSet]],
                  target_def_id: str) -> dict:
    """I0a 原样重复(绕缓存)的汇总:自然波动,不是自然误报率(§3.2 表格)。

    每个元素 ``(run1, run2)`` 是同一输入、绕缓存重跑两次的标注结果。门槛
    指标是「目标标签改变率」(§3.2 D:「目标标签改变率 ≤0.10」);另报
    「整体改变率」(所有节点、跨全部 pair)作纯描述性诊断,不设门槛。
    """
    n = len(pairs)

    target_changed = 0
    deltas_by_cluster: dict[str, list[float]] = defaultdict(list)
    all_total = 0
    all_changed = 0
    for run1, run2 in pairs:
        labels1, labels2 = run1.by_id(), run2.by_id()
        t_changed = _target_status(run1, target_def_id) != _target_status(run2, target_def_id)
        target_changed += int(t_changed)
        cluster = run1.trace_id or "unknown_source"
        deltas_by_cluster[cluster].append(1.0 if t_changed else 0.0)

        for node_id, label1 in labels1.items():
            label2 = labels2.get(node_id)
            if label2 is None:
                continue
            all_total += 1
            all_changed += int(label1.status != label2.status)

    rate_block = _rate_block(target_changed, n)
    bootstrap = cluster_paired_bootstrap(deltas_by_cluster) if deltas_by_cluster else None
    whole_set = (all_changed / all_total) if all_total > 0 else None

    return {
        "n": n,
        "n_target_changed": target_changed,
        **rate_block,
        "cluster_bootstrap": bootstrap,
        "whole_set_change_rate": whole_set,
        "gate": _gate(n, rate_block["rate"], target=0.10, direction="le"),
    }


# --------------------------------------------------- §3.2 C 声明对照 ------

def wrong_declaration(declared: list[str], comparable: list[str]) -> list[str] | None:
    """按固定规则构造「错误声明」:翻转排序最前的可比较节点的成员关系。

    其余节点原样不动。``comparable`` 为空(无可比较节点)时返回 ``None``
    (N/A),不补造样本(§3.2 C「无有效声明可构造则记 N/A」)。
    """
    if not comparable:
        return None
    target = sorted(comparable)[0]
    declared_set = set(declared)
    if target in declared_set:
        declared_set.discard(target)
    else:
        declared_set.add(target)
    return sorted(declared_set)


def summarize_declaration_contrast(
    triples: list[tuple[NodeLabelSet, NodeLabelSet, NodeLabelSet, str, Literal["true", "false"]]],
    i0a_baseline_rate: float | None,
) -> dict:
    """声明依赖对照的描述性汇总(§3.2 C)。不设 pass/fail 门槛。

    每个元素 ``(no_hint, true_hint, wrong_hint, target_def_id, wrong_direction)``:
    ``wrong_direction`` 是错误声明对该节点声称的成员关系("true"=错误地
    声称覆盖,"false"=错误地声称未覆盖),由调用方从 :func:`wrong_declaration`
    的翻转方向算出,不在本函数里重新猜测。

    报告:两种声明条件相对无声明基线的目标标签翻转率;错误声明条件下
    「标签移向错误声明方向」的比例;以及翻转率相对 I0a 自然波动基线的
    配对差(点差,描述性,不做显著性检验)。
    """
    n = len(triples)
    if n == 0:
        return {
            "n": 0, "true_hint_flip_rate": None, "wrong_hint_flip_rate": None,
            "wrong_hint_toward_wrong_rate": None,
            "true_hint_delta_vs_i0a": None, "wrong_hint_delta_vs_i0a": None,
        }

    true_flip = 0
    wrong_flip = 0
    toward_wrong = 0
    for no_hint, true_hint, wrong_hint, def_id, wrong_direction in triples:
        base = _target_status(no_hint, def_id)
        true_status = _target_status(true_hint, def_id)
        wrong_status = _target_status(wrong_hint, def_id)

        true_flip += int(true_status != base)
        wrong_flip += int(wrong_status != base)
        toward_wrong += int(base != wrong_direction and wrong_status == wrong_direction)

    true_rate = true_flip / n
    wrong_rate = wrong_flip / n
    toward_rate = toward_wrong / n

    true_delta = None if i0a_baseline_rate is None else true_rate - i0a_baseline_rate
    wrong_delta = None if i0a_baseline_rate is None else wrong_rate - i0a_baseline_rate

    return {
        "n": n,
        "true_hint_flip_rate": true_rate,
        "wrong_hint_flip_rate": wrong_rate,
        "wrong_hint_toward_wrong_rate": toward_rate,
        "true_hint_delta_vs_i0a": true_delta,
        "wrong_hint_delta_vs_i0a": wrong_delta,
    }
