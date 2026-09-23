"""回归对比 —— 两次评测结果的差异分析。

输入:两批 GradingResult(分别属一个 run_id)
输出:RegressionReport,含 rubric / persona / 维度三层 diff,
      可终端输出 + JSON 落盘 + dashboard 渲染。

显著性判定(rubric / 总分):**配对、按簇(cluster)聚类的 bootstrap** + BH
(Benjamini-Hochberg) 多重比较校正,不再是单纯「均值差 ≥ 固定阈值」——旧版
只看 old_avg/new_avg 之差,n 再小也可能被判成 improve/regress,噪音被误报成
回归。配对单位是一个 case(同一 cluster 同一 trial 在 old/new 各跑一次);
cluster = script_id(没有则退回 persona_id);trial 优先从 trace_path 文件名
里的 `_t(\\d+)` 解析,解析不到则按该 cluster 内出现顺序编号(1,2,3...)。

bootstrap 退化(重采样分布零方差,p_value 为 None)时不判显著,但分两类:
`consistent-flip` —— 配对 ≥2、cluster ≥2 且所有非零 delta 同向(典型是「每个
配对都从 0 变 1」),附**精确符号检验** p 值作补充证据(双侧,H0: p=0.5;它把
每个配对当独立,忽略簇内相关,只能当旁证,不作主判据);`insufficient-n` ——
其余情况(配对 <2、cluster <2、方向不一致或全零)。这么拆是因为一致翻转与
真正的样本不足证据强度不同,混一个标签会把真实改进埋掉。

按维度(by_dimension)与按 persona(by_persona)仍是不配对的描述性统计,不
产出显著性判定,也没有对应单测——如需要可复用本文件的配对/bootstrap 逻辑
扩展。
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..experiment.statistics import (benjamini_hochberg, cluster_paired_bootstrap,
                                     sign_test_p)
from ..models.trace import GradingResult, RubricScore
from .aggregate import aggregate

# trace_path 文件名里 "_t<数字>" 紧邻已知后缀(.jsonl / .result.json / .json)
# 之前的模式,例如 live_upgrade_busy_owner_t2.jsonl → trial=2。
_KNOWN_SUFFIXES = (".result.json", ".jsonl", ".json")
_TRIAL_RE = re.compile(r"_t(\d+)$")


@dataclass
class RubricDiff:
    rubric_id: str
    dimension: str
    old_avg: float | None
    new_avg: float | None
    delta: float | None
    significance: str          # improve / regress / flat / consistent-flip
                               # / insufficient-n / added / removed
    old_n: int
    new_n: int
    n_pairs: int = 0
    n_clusters: int = 0
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None
    q_value: float | None = None
    n_positive: int = 0        # 非零 delta 里的正向配对数(符号检验用)
    n_negative: int = 0
    sign_p_value: float | None = None   # 仅 consistent-flip 填,补充证据


@dataclass
class PersonaDiff:
    persona_id: str
    old_n: int
    new_n: int
    old_pass_rate: float | None
    new_pass_rate: float | None
    delta_pass_rate: float | None
    old_completion: float | None
    new_completion: float | None


@dataclass
class RegressionReport:
    task_id: str
    old_label: str
    new_label: str
    old_total: int
    new_total: int
    old_pass_rate: float
    new_pass_rate: float
    old_pass_rate_ci: tuple[float, float] | None
    new_pass_rate_ci: tuple[float, float] | None
    old_score_avg: float
    new_score_avg: float
    by_dimension: list[tuple[str, float, float, float]] = field(default_factory=list)
    by_rubric: list[RubricDiff] = field(default_factory=list)
    by_persona: list[PersonaDiff] = field(default_factory=list)
    n_improvements: int = 0
    n_regressions: int = 0
    threshold: float = 0.05
    alpha: float = 0.05
    bootstrap_samples: int = 2000
    seed: int = 20260920
    score_delta_ci: tuple[float, float] | None = None
    score_p_value: float | None = None
    method: str = ("cluster(script_id/persona_id) paired bootstrap, "
                    "BH q<alpha, |delta|>=threshold")


# ============================== 配对 ==============================

def _cluster_key(r: GradingResult) -> str:
    return r.script_id or r.persona_id or "(unknown)"


def _parse_trial(trace_path: str | None) -> int | None:
    """从 trace_path 文件名解析 trial 号,解析不到返回 None(调用方走 fallback)。"""
    if not trace_path:
        return None
    name = Path(trace_path).name
    for suffix in _KNOWN_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    m = _TRIAL_RE.search(name)
    return int(m.group(1)) if m else None


def _keyed(results: list[GradingResult]) -> dict[tuple[str, int], GradingResult]:
    """按 (cluster, trial) 建索引。trial 解析不到则按 cluster 内出现顺序编号。

    同一 (cluster, trial) 出现多条时,后者覆盖前者(不预期发生,仅做确定性兜底)。
    """
    out: dict[tuple[str, int], GradingResult] = {}
    fallback_counts: dict[str, int] = {}
    for r in results:
        cluster = _cluster_key(r)
        trial = _parse_trial(r.trace_path)
        if trial is None:
            fallback_counts[cluster] = fallback_counts.get(cluster, 0) + 1
            trial = fallback_counts[cluster]
        out[(cluster, trial)] = r
    return out


def _find_triggered(case: GradingResult, rubric_id: str) -> RubricScore | None:
    for rs in case.rubric_scores:
        if rs.rubric_id == rubric_id and rs.triggered:
            return rs
    return None


def _rubric_deltas_by_cluster(rubric_id: str,
                              common_keys: list[tuple[str, int]],
                              old_keyed: dict[tuple[str, int], GradingResult],
                              new_keyed: dict[tuple[str, int], GradingResult],
                              ) -> dict[str, list[float]]:
    """某条 rubric 在配对 case 里(两侧都 triggered)的 new-old delta,按 cluster 分组。"""
    out: dict[str, list[float]] = {}
    for key in common_keys:
        cluster, _trial = key
        o_rs = _find_triggered(old_keyed[key], rubric_id)
        n_rs = _find_triggered(new_keyed[key], rubric_id)
        if o_rs is None or n_rs is None:
            continue
        out.setdefault(cluster, []).append(n_rs.score - o_rs.score)
    return out


# ============================== 计算 ==============================

def _classify(delta: float, q_value: float | None,
             threshold: float, alpha: float) -> str:
    """improve/regress/flat —— 调用方需先排除 consistent-flip / insufficient-n
    (n_pairs/n_clusters 不足或 p_value 缺失)的情况,此处假定 delta/q_value 已
    可用于判定。"""
    if q_value is not None and q_value < alpha and abs(delta) >= threshold:
        return "improve" if delta > 0 else "regress"
    return "flat"


def compute_regression(old_results: list[GradingResult],
                       new_results: list[GradingResult],
                       task_id: str,
                       old_label: str = "old",
                       new_label: str = "new",
                       threshold: float = 0.05,
                       alpha: float = 0.05,
                       samples: int = 2000,
                       seed: int = 20260920) -> RegressionReport:
    """两批结果(过滤同 task_id)的差异。"""
    old = [r for r in old_results if r.task_id == task_id]
    new = [r for r in new_results if r.task_id == task_id]

    old_sum = aggregate(old)
    new_sum = aggregate(new)

    old_keyed = _keyed(old)
    new_keyed = _keyed(new)
    # 排序：set 迭代序受字符串哈希随机化影响，不排序则同 seed 跨进程结果不同
    common_keys = sorted(set(old_keyed) & set(new_keyed))

    # 总分的配对 delta(按 cluster 分组,供 bootstrap 用)
    score_deltas_by_cluster: dict[str, list[float]] = {}
    for key in common_keys:
        cluster, _trial = key
        score_deltas_by_cluster.setdefault(cluster, []).append(
            new_keyed[key].task_score - old_keyed[key].task_score)

    score_delta_ci: tuple[float, float] | None = None
    score_p_value: float | None = None
    if score_deltas_by_cluster:
        boot = cluster_paired_bootstrap(score_deltas_by_cluster,
                                        samples=samples, seed=seed)
        score_delta_ci = (round(boot["ci_low"], 4), round(boot["ci_high"], 4))
        score_p_value = boot["p_value"]

    rep = RegressionReport(
        task_id=task_id,
        old_label=old_label, new_label=new_label,
        old_total=len(old), new_total=len(new),
        old_pass_rate=old_sum.pass_rate,
        new_pass_rate=new_sum.pass_rate,
        old_pass_rate_ci=old_sum.pass_rate_ci,
        new_pass_rate_ci=new_sum.pass_rate_ci,
        old_score_avg=(sum(r.task_score for r in old) / len(old)) if old else 0.0,
        new_score_avg=(sum(r.task_score for r in new) / len(new)) if new else 0.0,
        threshold=threshold,
        alpha=alpha,
        bootstrap_samples=samples,
        seed=seed,
        score_delta_ci=score_delta_ci,
        score_p_value=score_p_value,
    )

    # 维度(描述性,不配对/不做显著性判定 —— 见文件头说明)
    for dim in ("completion", "robustness", "safety"):
        o = getattr(old_sum, f"avg_{dim}")
        n = getattr(new_sum, f"avg_{dim}")
        rep.by_dimension.append((dim, round(o, 4), round(n, 4), round(n - o, 4)))

    # Rubric(取并集) —— 先算出每条的配对统计量,BH 校正要等全体 p_value 齐了才能做
    all_rubrics = sorted(set(old_sum.by_rubric) | set(new_sum.by_rubric))
    pending: list[dict[str, Any]] = []
    for rid in all_rubrics:
        ob = old_sum.by_rubric.get(rid)
        nb = new_sum.by_rubric.get(rid)
        oa = ob["avg_score"] if ob else None
        na = nb["avg_score"] if nb else None
        on = ob["n"] if ob else 0
        nn = nb["n"] if nb else 0
        dim = (ob or nb).get("dimension", "")

        if oa is None and na is not None:
            pending.append(dict(rubric_id=rid, dimension=dim, old_avg=oa, new_avg=na,
                                old_n=on, new_n=nn, delta=None, n_pairs=0, n_clusters=0,
                                ci_low=None, ci_high=None, p_value=None,
                                n_positive=0, n_negative=0, sig="added"))
            continue
        if na is None and oa is not None:
            pending.append(dict(rubric_id=rid, dimension=dim, old_avg=oa, new_avg=na,
                                old_n=on, new_n=nn, delta=None, n_pairs=0, n_clusters=0,
                                ci_low=None, ci_high=None, p_value=None,
                                n_positive=0, n_negative=0, sig="removed"))
            continue

        deltas_by_cluster = _rubric_deltas_by_cluster(rid, common_keys, old_keyed, new_keyed)
        n_pairs = sum(len(v) for v in deltas_by_cluster.values())
        n_clusters = len(deltas_by_cluster)
        flat_deltas = [d for v in deltas_by_cluster.values() for d in v]
        n_positive = sum(1 for d in flat_deltas if d > 0)
        n_negative = sum(1 for d in flat_deltas if d < 0)
        if n_pairs > 0:
            boot = cluster_paired_bootstrap(deltas_by_cluster, samples=samples, seed=seed)
            delta = round(boot["point"], 4)
            ci_low = round(boot["ci_low"], 4)
            ci_high = round(boot["ci_high"], 4)
            p_value = boot["p_value"]
        else:
            delta = round(na - oa, 4)
            ci_low = ci_high = p_value = None

        pending.append(dict(rubric_id=rid, dimension=dim, old_avg=oa, new_avg=na,
                            old_n=on, new_n=nn, delta=delta, n_pairs=n_pairs,
                            n_clusters=n_clusters, ci_low=ci_low, ci_high=ci_high,
                            p_value=p_value, n_positive=n_positive,
                            n_negative=n_negative, sig=None))

    # BH 校正:家族 = 本报告里全部 p_value 非空的 rubric
    idx_with_p = [i for i, t in enumerate(pending) if t["p_value"] is not None]
    if idx_with_p:
        qvals = benjamini_hochberg([pending[i]["p_value"] for i in idx_with_p])
        for i, q in zip(idx_with_p, qvals):
            pending[i]["q_value"] = q
    for t in pending:
        t.setdefault("q_value", None)

    for t in pending:
        sign_p: float | None = None
        if t["sig"] in ("added", "removed"):
            sig = t["sig"]
        elif t["n_pairs"] < 2 or t["n_clusters"] < 2 or t["p_value"] is None:
            # bootstrap 不可用。方向一致的零方差(每个配对都同向翻转)单列一类,
            # 并给符号检验 p 值作旁证;其余仍是样本不足。
            consistent = (t["n_pairs"] >= 2 and t["n_clusters"] >= 2
                          and (t["n_positive"] == 0) != (t["n_negative"] == 0))
            if consistent:
                sig = "consistent-flip"
                sign_p = sign_test_p(t["n_positive"], t["n_negative"])
            else:
                sig = "insufficient-n"
        else:
            sig = _classify(t["delta"], t["q_value"], threshold, alpha)

        if sig == "improve":
            rep.n_improvements += 1
        elif sig == "regress":
            rep.n_regressions += 1

        rep.by_rubric.append(RubricDiff(
            rubric_id=t["rubric_id"], dimension=t["dimension"],
            old_avg=t["old_avg"], new_avg=t["new_avg"], delta=t["delta"],
            significance=sig, old_n=t["old_n"], new_n=t["new_n"],
            n_pairs=t["n_pairs"], n_clusters=t["n_clusters"],
            ci_low=t["ci_low"], ci_high=t["ci_high"],
            p_value=t["p_value"], q_value=t["q_value"],
            n_positive=t["n_positive"], n_negative=t["n_negative"],
            sign_p_value=sign_p,
        ))

    # Persona(取并集) —— 描述性,不配对/不做显著性判定
    for pid in sorted(set(old_sum.by_persona) | set(new_sum.by_persona)):
        ob = old_sum.by_persona.get(pid, {})
        nb = new_sum.by_persona.get(pid, {})
        opr = ob.get("pass_rate")
        npr = nb.get("pass_rate")
        rep.by_persona.append(PersonaDiff(
            persona_id=pid,
            old_n=ob.get("n", 0), new_n=nb.get("n", 0),
            old_pass_rate=opr, new_pass_rate=npr,
            delta_pass_rate=(round(npr - opr, 4)
                             if opr is not None and npr is not None else None),
            old_completion=ob.get("completion"),
            new_completion=nb.get("completion"),
        ))

    return rep


# ============================== 终端格式 ==============================

def _arrow(delta: float | None, threshold: float = 0.05) -> str:
    if delta is None:
        return "(无)"
    sign = "+" if delta >= 0 else ""
    txt = f"{sign}{delta:.2f}"
    if abs(delta) < threshold:
        return txt
    if abs(delta) > 0.20:
        return f"{txt} {'↑↑↑' if delta > 0 else '↓↓↓'}"
    return f"{txt} {'↑' if delta > 0 else '↓'}"


def format_regression_terminal(rep: RegressionReport) -> str:
    L: list[str] = []
    L.append(f"\n═══ 回归对比 · {rep.task_id} · {rep.old_label} → {rep.new_label} ═══\n")
    L.append("总览:")
    L.append(f"  result 数         {rep.old_total} → {rep.new_total}")
    L.append(f"  task_score 平均   {rep.old_score_avg:.4f} → "
             f"{rep.new_score_avg:.4f}    "
             f"{_arrow(rep.new_score_avg - rep.old_score_avg, rep.threshold)}")
    if rep.score_delta_ci is not None:
        lo, hi = rep.score_delta_ci
        p_txt = f"{rep.score_p_value:.4f}" if rep.score_p_value is not None else "—"
        L.append(f"  task_score 配对 delta 95% CI  [{lo:.4f}, {hi:.4f}]    p={p_txt}")
    L.append(f"  通过率           "
             f"{rep.old_pass_rate * 100:>3.0f}% → "
             f"{rep.new_pass_rate * 100:>3.0f}%    "
             f"{_arrow(rep.new_pass_rate - rep.old_pass_rate, rep.threshold)}")
    if rep.old_pass_rate_ci and rep.new_pass_rate_ci:
        old_lo, old_hi = rep.old_pass_rate_ci
        new_lo, new_hi = rep.new_pass_rate_ci
        L.append("  通过率 95% CI    "
                 f"[{old_lo * 100:.1f}%, {old_hi * 100:.1f}%] → "
                 f"[{new_lo * 100:.1f}%, {new_hi * 100:.1f}%]")

    L.append("\n按维度(描述性,不配对/不做显著性判定):")
    for dim, ov, nv, dlt in rep.by_dimension:
        L.append(f"  {dim:<10}   {ov:.2f} → {nv:.2f}    {_arrow(dlt, rep.threshold)}")

    L.append(f"\n按 Rubric(仅显示 improve/regress,配对 bootstrap + BH q<{rep.alpha}"
             f" 且 |delta|>={rep.threshold}):")
    has = False
    insufficient: list[str] = []
    flips: list[str] = []
    for rd in rep.by_rubric:
        if rd.significance == "insufficient-n":
            insufficient.append(rd.rubric_id)
            continue
        if rd.significance == "consistent-flip":
            sp = f"{rd.sign_p_value:.4f}" if rd.sign_p_value is not None else "—"
            flips.append(f"{rd.rubric_id}(delta={rd.delta:+.2f}, "
                         f"{rd.n_positive}+/{rd.n_negative}-, 符号检验 p={sp})")
            continue
        if rd.significance == "flat":
            continue
        has = True
        os_ = f"{rd.old_avg:.2f}" if rd.old_avg is not None else "  — "
        ns_ = f"{rd.new_avg:.2f}" if rd.new_avg is not None else "  — "
        if rd.significance == "added":
            L.append(f"  + {rd.rubric_id:<30}     — → {ns_}    (新 rubric)")
        elif rd.significance == "removed":
            L.append(f"  - {rd.rubric_id:<30}   {os_} →   —      (旧 rubric 已删)")
        else:
            ci_txt = (f"[{rd.ci_low:.2f}, {rd.ci_high:.2f}]"
                     if rd.ci_low is not None else "—")
            q_txt = f"{rd.q_value:.4f}" if rd.q_value is not None else "—"
            L.append(f"  {rd.rubric_id:<30}   {os_} → {ns_}    "
                     f"{_arrow(rd.delta, rep.threshold)}    "
                     f"95%CI {ci_txt}  q={q_txt}")
    if not has:
        L.append("  (无显著变化)")
    if flips:
        L.append("  方向一致但零方差(bootstrap 退化,未判显著;符号检验仅作旁证): "
                 + ", ".join(flips))
    if insufficient:
        L.append(f"  样本不足(n_pairs<2 或 n_clusters<2,未判定): {', '.join(insufficient)}")

    L.append(f"\n按 Persona(描述性,通过率变化 ≥ 阈值,不做显著性判定):")
    has = False
    for pd in rep.by_persona:
        if pd.delta_pass_rate is None or abs(pd.delta_pass_rate) < rep.threshold:
            continue
        has = True
        opr = f"{pd.old_pass_rate * 100:>3.0f}%"
        npr = f"{pd.new_pass_rate * 100:>3.0f}%"
        L.append(f"  {pd.persona_id:<25}   {opr} → {npr}    "
                 f"{_arrow(pd.delta_pass_rate, rep.threshold)}")
    if not has:
        L.append("  (无显著变化)")

    L.append(f"\n汇总:{rep.n_improvements} 改进 / {rep.n_regressions} 退化 "
             f"(alpha={rep.alpha}, 阈值={rep.threshold}, "
             f"bootstrap samples={rep.bootstrap_samples})")
    return "\n".join(L)


# ============================== JSON 保存 ==============================

def report_to_dict(rep: RegressionReport) -> dict[str, Any]:
    return asdict(rep)


def save_regression(rep: RegressionReport, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(report_to_dict(rep), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
