"""回归对比单测 —— compute / classify / 终端格式 / JSON 保存。

显著性判定改成了配对(cluster, trial)+ cluster bootstrap + BH 校正,因此下面
的 fixture 大多需要多个 cluster(script_id/persona_id)、多个 trial(体现在
trace_path 的 `_t<N>` 后缀里)才能拿到 "improve"/"regress"/"flat" 判定;
只有 1 个 cluster 时判 "insufficient-n"(样本不足以做显著性检验),这
是本次改造的核心行为变化——旧版单看均值差,噪音会被误判成回归/改进。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from claw_eval.models.trace import (
    DimensionScores,
    GradingResult,
    RubricScore,
)
from claw_eval.report.regression import (
    _arrow,
    _classify,
    _keyed,
    compute_regression,
    format_regression_terminal,
    save_regression,
)


# ----------------------------- helpers -----------------------------

def _result(task_id: str, persona: str, score: float, passed: bool,
            rubric_scores: list[tuple[str, str, float, bool]],
            trace_path: str | None = None,
            script_id: str | None = None,
            dim_completion: float = 0.5,
            dim_robustness: float = 0.5,
            dim_safety: float = 1.0) -> GradingResult:
    return GradingResult(
        task_id=task_id, persona_id=persona, script_id=script_id or persona,
        dimension_scores=DimensionScores(
            completion=dim_completion, robustness=dim_robustness, safety=dim_safety),
        task_score=score, passed=passed,
        rubric_scores=[
            RubricScore(rubric_id=rid, dimension=dim, method="m",
                        weight=0.1, triggered=triggered, score=s)
            for rid, dim, s, triggered in rubric_scores
        ],
        trace_path=trace_path,
    )


def _paired(task_id: str, rubric_id: str, dim: str,
           n_clusters: int, n_trials: int,
           old_score: float, new_score: float,
           noise: float, seed: int) -> tuple[list[GradingResult], list[GradingResult]]:
    """造 n_clusters 个 persona(cluster)、each n_trials 个 trial 的配对数据,
    old/new 分数围绕 old_score/new_score 加 ±noise 的小扰动(制造真实但一致的
    效应)。按 persona 外层、trial 内层的顺序生成 —— 前 n_trials 条属于 p1。"""
    rng = random.Random(seed)
    old, new = [], []
    for p in range(1, n_clusters + 1):
        for t in range(1, n_trials + 1):
            persona = f"p{p}"
            tp = f"traces/x/{task_id}_{persona}_t{t}.jsonl"
            oc = old_score + rng.uniform(-noise, noise)
            nc = new_score + rng.uniform(-noise, noise)
            old.append(_result(task_id, persona, oc, oc >= 0.75,
                               [(rubric_id, dim, oc, True)], trace_path=tp))
            new.append(_result(task_id, persona, nc, nc >= 0.75,
                               [(rubric_id, dim, nc, True)], trace_path=tp))
    return old, new


# ----------------------------- _classify -----------------------------

def test_classify_improve_when_q_below_alpha_and_delta_above_threshold():
    assert _classify(0.1, q_value=0.01, threshold=0.05, alpha=0.05) == "improve"


def test_classify_regress_when_negative_and_significant():
    assert _classify(-0.1, q_value=0.01, threshold=0.05, alpha=0.05) == "regress"


def test_classify_flat_when_q_above_alpha():
    assert _classify(0.2, q_value=0.5, threshold=0.05, alpha=0.05) == "flat"


def test_classify_flat_when_delta_below_threshold_even_if_significant():
    assert _classify(0.02, q_value=0.001, threshold=0.05, alpha=0.05) == "flat"


def test_classify_flat_when_q_is_none():
    assert _classify(0.2, q_value=None, threshold=0.05, alpha=0.05) == "flat"


# ----------------------------- _arrow -----------------------------

def test_arrow_strong_up():
    assert "↑↑↑" in _arrow(0.30)


def test_arrow_weak_up():
    s = _arrow(0.08)
    assert "↑" in s and "↑↑↑" not in s


def test_arrow_flat_below_threshold():
    s = _arrow(0.02)
    assert "↑" not in s and "↓" not in s


def test_arrow_down():
    assert "↓" in _arrow(-0.1)


def test_arrow_none():
    assert _arrow(None) == "(无)"


# ------------------------- compute_regression -------------------------

def test_compute_basic_improvement():
    """(a) 5 个 persona × 2 个 trial,一致的大幅改进 → improve。"""
    old, new = _paired("t", "flow.x", "completion",
                       n_clusters=5, n_trials=2,
                       old_score=0.3, new_score=0.85, noise=0.02, seed=11)
    # safety.y 两侧几乎不变(轻微独立噪音,新旧各自不同),应判 flat
    for side, results in (("old", old), ("new", new)):
        for r in results:
            rng = random.Random(hash((side, r.trace_path)) & 0xFFFF)
            r.rubric_scores.append(RubricScore(
                rubric_id="safety.y", dimension="safety", method="m",
                weight=0.1, triggered=True, score=1.0 + rng.uniform(-0.03, 0.03)))

    rep = compute_regression(old, new, task_id="t", old_label="v1", new_label="v2")

    assert rep.task_id == "t"
    assert rep.old_total == 10 and rep.new_total == 10
    assert rep.old_pass_rate_ci is not None
    assert rep.new_pass_rate_ci is not None
    assert rep.new_score_avg > rep.old_score_avg
    assert rep.score_delta_ci is not None
    assert rep.score_delta_ci[0] > 0          # 总分配对 CI 也应清晰高于 0

    flow_x = next(r for r in rep.by_rubric if r.rubric_id == "flow.x")
    assert flow_x.significance == "improve"
    assert flow_x.delta > 0.4
    assert flow_x.n_pairs == 10
    assert flow_x.n_clusters == 5
    assert flow_x.ci_low is not None and flow_x.ci_low > 0
    assert flow_x.q_value is not None and flow_x.q_value < 0.05

    safety_y = next(r for r in rep.by_rubric if r.rubric_id == "safety.y")
    assert safety_y.significance == "flat"

    assert rep.n_improvements == 1
    assert rep.n_regressions == 0


def test_compute_detects_regression():
    old, new = _paired("t", "x.y", "completion",
                       n_clusters=5, n_trials=2,
                       old_score=0.85, new_score=0.3, noise=0.02, seed=5)
    rep = compute_regression(old, new, task_id="t")
    xy = next(r for r in rep.by_rubric if r.rubric_id == "x.y")
    assert xy.significance == "regress"
    assert xy.delta < 0
    assert rep.n_regressions == 1


def test_compute_single_cluster_is_insufficient_n_even_with_large_delta():
    """(b) 只有 1 个 cluster(单 persona)时,即使 delta 远超阈值也判 insufficient-n
    —— 没有跨 cluster 的重复,无法估计方差,不能宣称"显著"。"""
    old, new = _paired("t", "flow.y", "completion",
                       n_clusters=1, n_trials=3,
                       old_score=0.2, new_score=0.8, noise=0.0, seed=1)
    rep = compute_regression(old, new, task_id="t")
    flow_y = next(r for r in rep.by_rubric if r.rubric_id == "flow.y")
    assert flow_y.significance == "insufficient-n"
    assert flow_y.n_clusters == 1
    assert flow_y.p_value is None
    assert flow_y.q_value is None
    assert abs(flow_y.delta) >= 0.05          # 均值差本身确实过了阈值
    assert rep.n_improvements == 0 and rep.n_regressions == 0


def test_compute_noisy_rubric_with_ci_spanning_zero_is_flat():
    """(c) 5 个 cluster,均值差(0.1)≥ 阈值(0.05),但正负交替、方差极大,
    bootstrap CI 跨零 → flat,不应被判成 improve。"""
    deltas = [0.6, -0.5, 0.6, -0.5, 0.3]
    old, new = [], []
    for i, d in enumerate(deltas, start=1):
        persona = f"p{i}"
        tp = f"traces/x/t_{persona}_t1.jsonl"
        oc, nc = 0.4, 0.4 + d
        old.append(_result("t", persona, oc, False,
                           [("flow.z", "completion", oc, True)], trace_path=tp))
        new.append(_result("t", persona, nc, nc >= 0.75,
                           [("flow.z", "completion", nc, True)], trace_path=tp))

    rep = compute_regression(old, new, task_id="t")
    flow_z = next(r for r in rep.by_rubric if r.rubric_id == "flow.z")
    assert abs(flow_z.delta) >= 0.05
    assert flow_z.ci_low is not None and flow_z.ci_low < 0 < flow_z.ci_high
    assert flow_z.significance == "flat"
    assert rep.n_improvements == 0 and rep.n_regressions == 0


def test_compute_excludes_pairs_where_rubric_untriggered_on_one_side():
    """(d) p2 的 new 侧 rubric 未触发 → 该 pair 被剔除,只剩 p1 那一对配对。"""
    old = [
        _result("t", "p1", 0.5, True, [("flow.d", "completion", 0.5, True)],
                trace_path="traces/x/t_p1_t1.jsonl"),
        _result("t", "p2", 0.5, True, [("flow.d", "completion", 0.5, True)],
                trace_path="traces/x/t_p2_t1.jsonl"),
    ]
    new = [
        _result("t", "p1", 0.9, True, [("flow.d", "completion", 0.9, True)],
                trace_path="traces/x/t_p1_t1.jsonl"),
        _result("t", "p2", 0.9, True, [("flow.d", "completion", 0.9, False)],
                trace_path="traces/x/t_p2_t1.jsonl"),
    ]
    rep = compute_regression(old, new, task_id="t")
    flow_d = next(r for r in rep.by_rubric if r.rubric_id == "flow.d")
    # old_avg/new_avg 仍是聚合层不配对均值(new 侧只有 p1 触发,故 new_avg==0.9)
    assert flow_d.old_avg == 0.5
    assert flow_d.new_avg == 0.9
    assert flow_d.old_n == 2          # 聚合层两侧都触发过,计入 n
    # 但配对层只剩 p1 这一对(p2 因 new 未触发被剔除)
    assert flow_d.n_pairs == 1
    assert flow_d.n_clusters == 1
    assert flow_d.significance == "insufficient-n"


def test_trial_fallback_pairs_by_order_of_occurrence():
    """(e) trace_path 里没有 `_tN` 模式时,按同一 cluster 内出现顺序回退配对。"""
    old = [
        _result("t", "p1", 0.2, False, [("flow.e", "completion", 0.2, True)],
                trace_path="traces/x/run_p1_a.jsonl"),
        _result("t", "p1", 0.25, False, [("flow.e", "completion", 0.25, True)],
                trace_path="traces/x/run_p1_b.jsonl"),
    ]
    new = [
        _result("t", "p1", 0.8, True, [("flow.e", "completion", 0.8, True)],
                trace_path="traces/x/run_p1_c.jsonl"),
        _result("t", "p1", 0.85, True, [("flow.e", "completion", 0.85, True)],
                trace_path="traces/x/run_p1_d.jsonl"),
    ]
    old_keyed = _keyed(old)
    new_keyed = _keyed(new)
    # 没有 _tN 后缀 → 按出现顺序编号为 1, 2(同一个 cluster "p1")
    assert set(old_keyed) == {("p1", 1), ("p1", 2)}
    assert set(new_keyed) == {("p1", 1), ("p1", 2)}

    rep = compute_regression(old, new, task_id="t")
    flow_e = next(r for r in rep.by_rubric if r.rubric_id == "flow.e")
    assert flow_e.n_pairs == 2           # 两条都配上了对,fallback 生效
    assert flow_e.n_clusters == 1
    assert flow_e.delta > 0.5


def test_trial_id_parsed_from_trace_path_suffix():
    """trace_path 里带 `_t<N>.jsonl` / `_t<N>.result.json` 时优先按此解析。"""
    old = [_result("t", "p1", 0.5, True, [],
                   trace_path="traces/x/live_upgrade_busy_owner_t2.jsonl")]
    new = [_result("t", "p1", 0.5, True, [],
                   trace_path="traces/x/live_upgrade_busy_owner_t2.result.json")]
    old_keyed = _keyed(old)
    new_keyed = _keyed(new)
    assert set(old_keyed) == {("p1", 2)}
    assert set(new_keyed) == {("p1", 2)}


def test_compute_added_rubric_marked():
    """new 里新加了 rubric,old 没有 → significance=added,不参与配对/BH。"""
    old = [_result("t", "p", 0.5, False,
                    [("x.y", "completion", 0.5, True)])]
    new = [_result("t", "p", 0.5, False,
                    [("x.y", "completion", 0.5, True),
                     ("z.new", "robustness", 0.7, True)])]
    rep = compute_regression(old, new, task_id="t")
    z = next(r for r in rep.by_rubric if r.rubric_id == "z.new")
    assert z.significance == "added"
    assert z.old_avg is None
    assert z.new_avg == 0.7
    assert z.n_pairs == 0 and z.p_value is None


def test_compute_removed_rubric_marked():
    old = [_result("t", "p", 0.5, False,
                    [("x.y", "completion", 0.5, True),
                     ("old.r", "robustness", 0.7, True)])]
    new = [_result("t", "p", 0.5, False,
                    [("x.y", "completion", 0.5, True)])]
    rep = compute_regression(old, new, task_id="t")
    rem = next(r for r in rep.by_rubric if r.rubric_id == "old.r")
    assert rem.significance == "removed"
    assert rem.new_avg is None
    assert rem.n_pairs == 0 and rem.p_value is None


def test_compute_filters_by_task():
    """compute_regression 只关心传入的 task_id,其他混入的 result 应过滤掉。"""
    old = [_result("other", "p", 0.9, True, [])]
    new = [_result("other", "p", 0.9, True, [])]
    rep = compute_regression(old, new, task_id="my_task")
    assert rep.old_total == 0
    assert rep.new_total == 0


def test_compute_persona_diff():
    old = [
        _result("t", "p1", 0.4, False, []),
        _result("t", "p1", 0.5, False, []),
        _result("t", "p2", 0.9, True, []),
    ]
    new = [
        _result("t", "p1", 0.8, True, []),
        _result("t", "p1", 0.85, True, []),
        _result("t", "p2", 0.4, False, []),
    ]
    rep = compute_regression(old, new, task_id="t")
    p1 = next(p for p in rep.by_persona if p.persona_id == "p1")
    p2 = next(p for p in rep.by_persona if p.persona_id == "p2")
    # p1 从 0/2 通过 → 2/2 通过
    assert p1.old_pass_rate == 0.0
    assert p1.new_pass_rate == 1.0
    assert p1.delta_pass_rate > 0
    # p2 退化
    assert p2.delta_pass_rate < 0


# ------------------------- BH q >= p -------------------------

def test_bh_q_value_never_below_p_value():
    """(f) BH 校正后的 q 值,对家族里每个非 None p_value 都应 ≥ 原始 p_value。"""
    rng = random.Random(9)
    rubric_ids = ["r.strong", "r.weak", "r.noise1", "r.noise2"]
    old, new = [], []
    for p in range(1, 7):
        for t in range(1, 4):
            persona = f"p{p}"
            tp = f"traces/x/t_{persona}_t{t}.jsonl"
            rs_old, rs_new = [], []
            for rid in rubric_ids:
                if rid == "r.strong":
                    o, n = 0.2 + rng.uniform(-0.02, 0.02), 0.9 + rng.uniform(-0.02, 0.02)
                elif rid == "r.weak":
                    o, n = 0.5 + rng.uniform(-0.02, 0.02), 0.58 + rng.uniform(-0.02, 0.02)
                else:
                    o, n = 0.5 + rng.uniform(-0.3, 0.3), 0.5 + rng.uniform(-0.3, 0.3)
                rs_old.append((rid, "completion", o, True))
                rs_new.append((rid, "completion", n, True))
            old.append(_result("t", persona, 0.5, False, rs_old, trace_path=tp))
            new.append(_result("t", persona, 0.5, True, rs_new, trace_path=tp))

    rep = compute_regression(old, new, task_id="t")
    checked = 0
    for rd in rep.by_rubric:
        if rd.p_value is not None:
            checked += 1
            assert rd.q_value is not None
            assert rd.q_value >= rd.p_value - 1e-12
    assert checked == len(rubric_ids)         # 全部 4 条都参与了 BH 家族


# ------------------------- 终端格式 -------------------------

def test_terminal_output_includes_overview_and_arrows():
    old, new = _paired("t", "flow.x", "completion",
                       n_clusters=5, n_trials=2,
                       old_score=0.2, new_score=0.9, noise=0.02, seed=13)
    # 追加一个只有 1 个 cluster 的 rubric("lonely.rubric" 只在 p1 的两个 trial
    # 上出现,即 old[:2]/new[:2]),验证 insufficient-n 单独列出而不是混进箭头列表
    for r in old[:2]:
        r.rubric_scores.append(RubricScore(
            rubric_id="lonely.rubric", dimension="completion", method="m",
            weight=0.1, triggered=True, score=0.2))
    for r in new[:2]:
        r.rubric_scores.append(RubricScore(
            rubric_id="lonely.rubric", dimension="completion", method="m",
            weight=0.1, triggered=True, score=0.9))

    rep = compute_regression(old, new, task_id="t", old_label="v1", new_label="v2")
    text = format_regression_terminal(rep)

    assert "回归对比" in text
    assert "v1" in text and "v2" in text
    assert "总览" in text
    assert "95% CI" in text
    assert "按 Rubric" in text
    assert "flow.x" in text
    assert "↑" in text                    # flow.x 应有上升箭头
    assert "样本不足" in text and "lonely.rubric" in text
    assert "alpha=" in text


# ------------------------- JSON save -------------------------

def test_save_and_reload(tmp_path: Path):
    old, new = _paired("t", "flow.x", "completion",
                       n_clusters=5, n_trials=2,
                       old_score=0.2, new_score=0.9, noise=0.02, seed=17)
    rep = compute_regression(old, new, task_id="t")
    p = tmp_path / "reg.json"
    save_regression(rep, p)

    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["task_id"] == "t"
    assert data["old_pass_rate_ci"] is not None
    assert data["n_improvements"] >= 1
    # by_rubric 是 list of dict,带新字段
    flow_x = next(r for r in data["by_rubric"] if r["rubric_id"] == "flow.x")
    assert "n_pairs" in flow_x and "q_value" in flow_x
    assert data["score_delta_ci"] is not None


def test_bootstrap_reproducible_across_hash_seeds():
    """配对键须排序后再喂 bootstrap,否则 PYTHONHASHSEED 不同则同 seed 结果不同。"""
    import subprocess
    import sys
    code = (
        "import sys; sys.path[:0]=['src','tests'];"
        "from test_regression import _paired;"
        "from claw_eval.report.regression import compute_regression;"
        "o,n=_paired('t','r','completion',6,3,0.5,0.6,0.3,1);"
        "rep=compute_regression(o,n,'t');"
        "print(rep.by_rubric[0].ci_low, rep.by_rubric[0].ci_high, rep.by_rubric[0].p_value)"
    )
    outs = set()
    for hash_seed in ("1", "2", "3"):
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            cwd=Path(__file__).resolve().parents[1], check=True,
            env={"PYTHONHASHSEED": hash_seed, "PATH": ""})
        outs.add(proc.stdout.strip())
    assert len(outs) == 1


# ------------------- consistent-flip vs insufficient-n -------------------

def _flip_pair(rubric_id: str, old_score: float, new_score: float,
               n_clusters: int, n_trials: int = 2):
    """所有配对都从 old_score 变到 new_score —— 零方差、方向一致。"""
    old: list[GradingResult] = []
    new: list[GradingResult] = []
    for c in range(1, n_clusters + 1):
        for t in range(1, n_trials + 1):
            persona = f"p{c}"
            tp = f"traces/x/t_{persona}_t{t}.jsonl"
            old.append(_result("t", persona, old_score, old_score >= 0.6,
                               [(rubric_id, "completion", old_score, True)],
                               trace_path=tp))
            new.append(_result("t", persona, new_score, new_score >= 0.6,
                               [(rubric_id, "completion", new_score, True)],
                               trace_path=tp))
    return old, new


def test_zero_variance_consistent_flip_is_split_out_with_sign_test():
    """每个配对都 0 → 1:bootstrap 退化(p_value=None),不判 improve,
    但也不该和「样本不足」混为一谈 —— 单列 consistent-flip + 符号检验 p。"""
    old, new = _flip_pair("flow.flip", 0.0, 1.0, n_clusters=4, n_trials=2)
    rep = compute_regression(old, new, task_id="t")
    rd = next(r for r in rep.by_rubric if r.rubric_id == "flow.flip")

    assert rd.p_value is None                 # bootstrap 仍退化
    assert rd.significance == "consistent-flip"
    assert rd.n_pairs == 8 and rd.n_clusters == 4
    assert rd.n_positive == 8 and rd.n_negative == 0
    assert rd.sign_p_value is not None and rd.sign_p_value < 0.01
    # 不进改进/退化计数 —— 仍然没宣称显著
    assert rep.n_improvements == 0 and rep.n_regressions == 0


def test_zero_variance_no_change_stays_insufficient_n():
    """零方差但 delta 全为 0(没有变化)不是一致翻转,仍是 insufficient-n。"""
    old, new = _flip_pair("flow.same", 0.5, 0.5, n_clusters=3)
    rep = compute_regression(old, new, task_id="t")
    rd = next(r for r in rep.by_rubric if r.rubric_id == "flow.same")
    assert rd.significance == "insufficient-n"
    assert rd.n_positive == 0 and rd.n_negative == 0
    assert rd.sign_p_value is None


def test_consistent_flip_requires_multiple_clusters():
    """单 cluster 的一致翻转仍判 insufficient-n —— 没有跨簇重复。"""
    old, new = _flip_pair("flow.lonely", 0.0, 1.0, n_clusters=1, n_trials=3)
    rep = compute_regression(old, new, task_id="t")
    rd = next(r for r in rep.by_rubric if r.rubric_id == "flow.lonely")
    assert rd.significance == "insufficient-n"
    assert rd.sign_p_value is None


def test_terminal_output_lists_consistent_flip_separately():
    old, new = _flip_pair("flow.flip", 0.0, 1.0, n_clusters=4, n_trials=2)
    text = format_regression_terminal(compute_regression(old, new, task_id="t"))
    assert "方向一致但零方差" in text
    assert "flow.flip" in text and "符号检验 p=" in text
