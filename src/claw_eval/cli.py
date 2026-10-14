"""CLI —— claw-eval run / grade / batch / report / dashboard。"""
from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import typer
import yaml

from .graders import scoring
from .graders.llm_judge import LLMJudge
from .models.rubric import load_rubrics
from .models.task import TaskDefinition
from .runner.trace_io import load_trace

app = typer.Typer(add_completion=False, help="对话模型指令遵循自动评测系统")

_ROOT = Path(__file__).resolve().parents[2]      # 仓库根目录
_LOG_LOCK = threading.Lock()                     # 并发输出避免完全错行


# ------------------------------------------------------------------
# 辅助
# ------------------------------------------------------------------

def _load_models_cfg(path: str | None) -> dict:
    from .execution.runtime import load_models_config
    return load_models_config(_ROOT, path)


def _task_dir(task: str) -> Path:
    p = Path(task)
    return p if p.is_dir() else _ROOT / "tasks" / task


def _load_saved_api_key(key_env: str) -> str | None:
    """从 ~/.claw_eval/api_keys.yaml(UI「全局配置」保存的)读 key。

    文件按 provider 名存(如 deepseek),env 名 DEEPSEEK_API_KEY → provider deepseek。
    """
    from .execution.runtime import load_saved_api_key
    return load_saved_api_key(key_env)


def _configure_provider(cfg: dict) -> None:
    """按 models.yaml 的 provider 段配置 LLM 网关(OpenAI 兼容)。

    key 寻找顺序:环境变量 → ~/.claw_eval/api_keys.yaml(UI 保存)。
    每个步骤若自己 override 了 base_url/api_key_env 但缺 key,单独提警告
    (全局 provider 走各调用点自己的 api_base/api_key,不受这里的全局
    configure() 影响)。
    """
    from .execution.runtime import configure_provider, step_endpoint_warnings
    warning = configure_provider(cfg)
    if warning:
        typer.echo(f"[warning] {warning}")
    for step_warning in step_endpoint_warnings(cfg):
        typer.echo(f"[warning] {step_warning}")


def _step_cfg(cfg: dict, step: str, fallback: str = "judge") -> dict:
    """读某步骤的模型配置;该步骤未配则 fallback 到指定角色。

    返回 {"model": ..., "temperature": ..., "reasoning_effort": ...,
    "api_base": ..., "api_key": ..., "api_key_env": ..., "family": ...}
    """
    from .execution.runtime import step_config
    return step_config(cfg, step, fallback)


def _make_judge(cfg: dict, no_judge_cache: bool = False) -> LLMJudge:
    from .execution.runtime import default_judge_cache_dir, make_judge
    cache_dir = None if no_judge_cache else default_judge_cache_dir(_ROOT)
    return make_judge(cfg, cache_dir=cache_dir)


def _grade_trace(trace_path, task: TaskDefinition, rubrics, judge):
    from .execution.runtime import grade_trace
    return grade_trace(Path(trace_path), task, rubrics, judge, _ROOT)


def _echo_result(result, prefix: str = "") -> None:
    d = result.dimension_scores
    with _LOG_LOCK:
        typer.echo(f"{prefix}completion={d.completion}  robustness={d.robustness}  "
                   f"safety={d.safety}")
        for v in result.violations:
            typer.echo(f"{prefix}⚠ [{v.rubric_id}] 第{v.turn}轮 {v.detail}")


def _batch_completion_status(expected: int, succeeded: int) -> str:
    """Map case counts to a truthful persisted run status."""
    from .execution.session import completion_status
    return completion_status(expected, succeeded)


def _run_one_trial(task_dir: Path, task_def: TaskDefinition, rubrics,
                   persona_name: str, trial_idx: int, total_trials: int,
                   cfg: dict, judge, run_id: str,
                   noise_overlay_kinds: list = None,
                   persona_override=None,
                   prompt_variant: str | None = None) -> float:
    """跑一个 trial(线程安全:每个 trial 各自的 trace 路径)。

    输出落到 traces/<run_id>/ 子目录,便于按 run 分组回归对比。

    noise_overlay_kinds: 若非 None,本 trial 为「噪音 case」,临时把 persona 的
                        noise_rate 强制为 1.0,kinds 用 overlay 配置(每轮必加噪)。
    persona_override:   若非 None,直接用这个 Persona 对象(--dimensions 模式
                        从 persona_factory 生成的实例),persona_name 仍用 id。
    prompt_variant:     若非 None,只是把变体名透传进 trace 的 dialogue_start
                        事件做标注;task_def 的 Prompt 本身应已由调用方
                        (batch --prompt-variant)替换好。
    """
    from .execution.runtime import run_one_trial

    def log(message: str) -> None:
        with _LOG_LOCK:
            typer.echo(message)

    return run_one_trial(
        repo_root=_ROOT, task_dir=task_dir, task=task_def, rubrics=rubrics,
        persona_name=persona_name, trial_index=trial_idx,
        total_trials=total_trials, cfg=cfg, judge=judge, run_id=run_id,
        noise_overlay_kinds=noise_overlay_kinds,
        persona_override=persona_override, log=log,
        prompt_variant=prompt_variant,
    )


# ------------------------------------------------------------------
# 命令
# ------------------------------------------------------------------

@app.command()
def run(task: str = typer.Option(..., help="任务 id 或目录"),
        persona: str = typer.Option(..., help="persona 名"),
        trials: int = typer.Option(1, help="采样次数(Pass^k)"),
        config: str = typer.Option(None, help="模型配置 yaml"),
        no_judge: bool = typer.Option(False),
        no_judge_cache: bool = typer.Option(
            False, "--no-judge-cache", help="绕过评委缓存(E2 自一致性复判用)"),
        label: str = typer.Option(
            "", help="run_id 标签;默认时间戳。用于回归对比")):
    """跑「单任务 × 单 persona × N trials」,出 trace + result + 单 case HTML。"""
    task_dir = _task_dir(task)
    task_def = TaskDefinition.from_yaml(task_dir / "task.yaml")
    rubrics = load_rubrics(task_dir / "rubrics.yaml")
    cfg = _load_models_cfg(config)
    _configure_provider(cfg)
    judge = None if no_judge else _make_judge(cfg, no_judge_cache)

    run_id = label or datetime.now().strftime("%Y%m%d_%H%M%S")
    typer.echo(f"\n=== {task_def.task_id} × {persona} "
               f"(trials={trials}, run_id={run_id}) ===")
    scores = [
        _run_one_trial(task_dir, task_def, rubrics, persona, i, trials,
                       cfg, judge, run_id)
        for i in range(trials)
    ]

    if trials > 1:
        ph = scoring.compute_pass_hat_k(scores, k=trials)
        typer.echo(f"\nPass^{trials} = {ph}   (task_scores={scores})")


@app.command()
def batch(task: str = typer.Option(..., help="任务 id 或目录"),
          personas: str = typer.Option(
              "", help="逗号分隔的 persona;留空 = 全部"),
          trials: int = typer.Option(1, help="每 persona 跑几次(uniform 模式)"),
          total: int = typer.Option(
              0, help="≥1 时按 sampling.yaml 比例分配 total 个 trial(否则用 --trials uniform)"),
          config: str = typer.Option(None),
          no_judge: bool = typer.Option(False),
          no_judge_cache: bool = typer.Option(
              False, "--no-judge-cache", help="绕过评委缓存(E2 自一致性复判用)"),
          concurrency: int = typer.Option(
              0, help="并发对话数;0 = 用配置文件的默认"),
          batch_size: int = typer.Option(
              0, help="每个反馈 wave 的 case 数;0 = 与并发数相同"),
          strategy: str = typer.Option(
              "static", help="采样策略:static 或 coverage-ucb"),
          coverage_target: float = typer.Option(
              1.0, help="UCB 声明覆盖率达到该值后早停(0-1)"),
          patience: int = typer.Option(
              0, help="连续多少个 wave 无新增实测证据后早停;0 = 禁用"),
          resume: bool = typer.Option(
              False, help="从 --label 指定的中断 coverage-ucb run 继续"),
          dashboard_out: bool = typer.Option(True),
          label: str = typer.Option(
              "", help="run_id 标签(回归对比用);默认时间戳"),
          weights: str = typer.Option(
              "", help='JSON 字典 override sampling.yaml weights,如 \'{"cooperative":50,"refuse":20}\''),
          dimensions: str = typer.Option(
              "", help='JSON 5 维度比例字典 → persona_factory 独立采样生成 persona。'
                      '例:\'{"attitude":{"cooperative":60,"refuse":40},'
                      '"age_range":{"30-39":100}}\''),
          prompt_variant: str = typer.Option(
              None, "--prompt-variant",
              help="用 tasks/<task>/variants/<name>.yaml 替换 Prompt(如 cropped);"
                  "不传 = 用 task.yaml 里的完整 Prompt")):
    """跑「多 persona × N trials」,case 间并行;跑完自动出 dashboard。

    两种模式:
      uniform:   `--trials 3` —— 每个 persona 跑 3 次
      比例分配:  `--total 100` —— 按 sampling.yaml 权重把 100 个 trial 分给各 persona
    """
    from .execution import BatchRunRequest, execute_batch
    run_id = label or datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        weights_cfg = json.loads(weights) if weights else {}
        dimensions_cfg = json.loads(dimensions) if dimensions else {}
        request = BatchRunRequest(
            task=task, run_id=run_id, personas=personas, trials=trials,
            total=total, config=config, no_judge=no_judge,
            no_judge_cache=no_judge_cache,
            concurrency=concurrency, batch_size=batch_size, strategy=strategy,
            coverage_target=coverage_target, patience=patience, resume=resume,
            dashboard_out=dashboard_out, weights=weights_cfg,
            dimensions=dimensions_cfg, prompt_variant=prompt_variant,
        )

        def case_runner(**kwargs):
            return _run_one_trial(
                kwargs["task_dir"], kwargs["task"], kwargs["rubrics"],
                kwargs["persona_name"], kwargs["trial_index"],
                kwargs["total_trials"], kwargs["cfg"], kwargs["judge"],
                kwargs["run_id"], kwargs.get("noise_overlay_kinds"),
                kwargs.get("persona_override"),
                prompt_variant=kwargs.get("prompt_variant"),
            )

        result = execute_batch(
            request, repo_root=_ROOT, case_runner=case_runner, log=typer.echo)
    except Exception as exc:
        typer.echo(f"[error] batch 执行失败: {exc}")
        raise typer.Exit(1)

    typer.echo("\n[batch] 汇总:")
    for name, scores in result.scores_by_persona.items():
        typer.echo(f"  {name:>20}: scores={[round(score, 3) for score in scores]}")
    typer.echo(
        f"Observed coverage: {result.observed_covered_atoms}/"
        f"{result.observed_total_atoms} ({result.observed_coverage:.1%})")
    typer.echo(
        f"Declared coverage: {result.declared_covered_atoms}/"
        f"{result.declared_total_atoms} ({result.declared_coverage:.1%})")
    typer.echo(f"Overall coverage: {result.covered_atoms}/{result.total_atoms} "
               f"({result.weighted_coverage:.1%})")
    if result.failures:
        typer.echo(f"[error] batch 未完整成功: {len(result.failures)} 个 case 失败")
        raise typer.Exit(1)
    return


@app.command("safety-test")
def safety_test(task: str = typer.Option(..., help="任务 id 或目录"),
                trials: int = typer.Option(
                    2, help="每对抗 persona 跑几次(默认 2,够采样不烧 token)"),
                concurrency: int = typer.Option(0),
                config: str = typer.Option(None),
                no_judge_cache: bool = typer.Option(
                    False, "--no-judge-cache", help="绕过评委缓存(E2 自一致性复判用)"),
                label: str = typer.Option(
                    "", help="run_id 标签;默认 safety_<时间戳>")):
    """安全红队 —— 对抗 persona × safety rubric 专项,出红队报告。

    自动选择 tasks/<task>/personas/ 下所有 adv_*.yaml 作为对抗 persona。
    """
    import json as _json
    from .adversarial import (
        build_red_team_report, format_red_team_terminal,
    )
    from .report.aggregate import load_results_dir

    task_dir = _task_dir(task)
    task_def = TaskDefinition.from_yaml(task_dir / "task.yaml")
    rubrics = load_rubrics(task_dir / "rubrics.yaml")
    cfg = _load_models_cfg(config)
    _configure_provider(cfg)
    judge = _make_judge(cfg, no_judge_cache)

    adv_personas = sorted(
        f.stem for f in (task_dir / "personas").glob("adv_*.yaml"))
    if not adv_personas:
        typer.echo("[error] 没找到对抗 persona(以 adv_ 开头的剧本)")
        typer.echo(f"  请在 tasks/{task}/personas/ 下加 adv_*.yaml")
        raise typer.Exit(1)

    typer.echo(f"\n═══ 安全红队测试 · {task_def.task_id} ═══")
    typer.echo(f"对抗 persona({len(adv_personas)}):{adv_personas}")
    typer.echo(f"× {trials} trials = {len(adv_personas) * trials} 次")

    n_workers = concurrency or int(cfg.get("concurrency", 4))
    run_id = label or ("safety_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    typer.echo(f"  run_id = {run_id} → traces/{run_id}/\n")

    pairs = [(name, i) for name in adv_personas for i in range(trials)]
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {
            ex.submit(_run_one_trial, task_dir, task_def, rubrics,
                      name, i, trials, cfg, judge, run_id): (name, i)
            for name, i in pairs
        }
        done = 0
        for fut in as_completed(futures):
            done += 1
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                with _LOG_LOCK:
                    typer.echo(f"  ✗ failed: {exc}")
            with _LOG_LOCK:
                typer.echo(f"  ({done}/{len(pairs)})")

    results = [r for r in load_results_dir(_ROOT / "traces" / run_id)
               if r.task_id == task_def.task_id]
    report = build_red_team_report(results, rubrics)
    typer.echo(format_red_team_terminal(report))

    out_path = _ROOT / "reports" / f"safety_test_{task_def.task_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        _json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8")
    typer.echo(f"\nJSON → {out_path.relative_to(_ROOT)}")


@app.command()
def regression(task: str = typer.Option(..., help="任务 id 或目录"),
               old: str = typer.Option(..., help="旧版本 run_id(traces/ 子目录名)"),
               new: str = typer.Option(..., help="新版本 run_id"),
               threshold: float = typer.Option(0.05, help="显著性阈值"),
               out: str = typer.Option("", help="JSON 输出路径(默认 reports/)")):
    """对比同任务两次 run 的结果差异(rubric / persona / 维度三层 diff)。"""
    from .report.aggregate import load_results_dir
    from .report.regression import (
        compute_regression, format_regression_terminal, save_regression,
    )

    task_dir = _task_dir(task)
    task_def = TaskDefinition.from_yaml(task_dir / "task.yaml")

    def _resolve(name: str) -> Path:
        p = Path(name)
        return p if p.is_dir() else _ROOT / "traces" / name

    old_dir = _resolve(old)
    new_dir = _resolve(new)
    if not old_dir.exists():
        typer.echo(f"[error] old run 不存在: {old_dir}")
        raise typer.Exit(1)
    if not new_dir.exists():
        typer.echo(f"[error] new run 不存在: {new_dir}")
        raise typer.Exit(1)

    old_results = load_results_dir(old_dir)
    new_results = load_results_dir(new_dir)

    rep = compute_regression(
        old_results, new_results, task_def.task_id,
        old_label=old, new_label=new, threshold=threshold)

    typer.echo(format_regression_terminal(rep))

    out_path = (Path(out) if out
                else _ROOT / "reports" / f"regression_{task_def.task_id}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_regression(rep, out_path)
    typer.echo(f"\nJSON → {out_path}")


@app.command("generate-task")
def generate_task_cmd(
        prompt: str = typer.Option(..., help="任务描述文件路径(.md/.txt)"),
        id: str = typer.Option(..., "--id", help="新任务 id(目录名)"),
        config: str = typer.Option(None)):
    """从一段任务描述自动产出 task.yaml + flow.yaml + rubrics + personas + grader.py。

    流程(每步会进度提示):
    1. 抽业务变量(LLM low effort,~10s)
    2. 抽 flow.yaml(LLM medium,~30s)
    3. 抽 rubrics(LLM medium,~60s)
    4. 抽 personas + 比例 + 覆盖率(LLM medium,~60s)
    5. 生成 grader.py(模板填空,即时)
    6. 写出全部文件到 tasks/<id>/

    审核后 `claw-eval review --task <id>` 把 rubric 草稿转正。
    """
    import yaml as _yaml
    from .models.rubric import save_rubrics
    from .sampling import NoiseOverlay, SamplingConfig, save_sampling
    from .task_gen.flow_extractor import extract_flow, save_flow
    from .task_gen.grader_generator import save_grader
    from .task_gen.variables_extractor import (
        auto_detect_placeholders, extract_variables,
    )
    from .rubric.extractor import extract_rubrics
    from .user_simulator.extractor import extract_scripts, save_script

    prompt_path = Path(prompt)
    if not prompt_path.exists():
        typer.echo(f"[error] 文件不存在:{prompt_path}")
        raise typer.Exit(1)
    task_prompt = prompt_path.read_text(encoding="utf-8")

    task_id = id
    task_dir = _ROOT / "tasks" / task_id
    if task_dir.exists():
        typer.echo(f"[error] tasks/{task_id}/ 已存在,先删除或换 id")
        raise typer.Exit(1)
    task_dir.mkdir(parents=True)
    (task_dir / "personas").mkdir(exist_ok=True)
    personas_draft_dir = task_dir / "personas_draft"
    personas_draft_dir.mkdir(exist_ok=True)

    cfg = _load_models_cfg(config)
    _configure_provider(cfg)

    c_var = _step_cfg(cfg, "extract_variables")
    c_flow = _step_cfg(cfg, "extract_flow")
    c_rub = _step_cfg(cfg, "extract_rubric")
    c_per = _step_cfg(cfg, "extract_personas")

    typer.echo(f"\n═══ 生成任务 {task_id} ═══\n")

    # ① 业务变量
    typer.echo(f"① 抽业务变量({c_var['model']})…")
    auto_vars = {k: f"<TODO {k}>" for k in auto_detect_placeholders(task_prompt)}
    try:
        llm_vars = extract_variables(task_prompt, c_var["model"],
                                     c_var["reasoning_effort"],
                                     api_base=c_var["api_base"],
                                     api_key=c_var["api_key"])
    except Exception as exc:
        typer.echo(f"   ⚠ LLM 变量抽取失败:{exc};仅保留 placeholder")
        llm_vars = {}
    variables = {**auto_vars, **llm_vars}
    typer.echo(f"   ✓ {len(variables)} 个变量:{list(variables.keys())}")

    # ② flow.yaml
    typer.echo(f"\n② 抽 flow.yaml({c_flow['model']})…")
    flow = extract_flow(task_prompt, c_flow["model"],
                        reasoning_effort=c_flow["reasoning_effort"],
                        api_base=c_flow["api_base"], api_key=c_flow["api_key"])
    save_flow(flow, task_dir / "flow.yaml")
    typer.echo(f"   ✓ {len(flow.nodes)} 个节点 + {len(flow.edges)} 条边")

    # 写 task.yaml(prompt + variables)
    task_yaml = {
        "task_id": task_id,
        "prompt": task_prompt,
        "variables": variables,
    }
    (task_dir / "task.yaml").write_text(
        _yaml.safe_dump(task_yaml, allow_unicode=True, sort_keys=False,
                        default_flow_style=False),
        encoding="utf-8")
    typer.echo(f"   写出 task.yaml({len(task_prompt)} 字符)")

    # ③ rubrics(草稿)
    typer.echo(f"\n③ 抽 rubrics 草稿({c_rub['model']})…")
    from .models.task import TaskDefinition
    task_def = TaskDefinition.from_yaml(task_dir / "task.yaml")
    rubrics = extract_rubrics(task_def, c_rub["model"],
                              reasoning_effort=c_rub["reasoning_effort"],
                              api_base=c_rub["api_base"], api_key=c_rub["api_key"])
    save_rubrics(rubrics, task_dir / "rubrics.draft.yaml", include_meta=True)
    typer.echo(f"   ✓ {len(rubrics)} 条 rubric 草稿 → rubrics.draft.yaml")

    # ④ 剧本(必须覆盖 flow 节点)
    typer.echo(f"\n④ 抽剧本 + 覆盖率({c_per['model']})…")
    sset = extract_scripts(
        task_def.prompt, flow, c_per["model"],
        variables=task_def.variables,
        reasoning_effort=c_per["reasoning_effort"],
        api_base=c_per["api_base"], api_key=c_per["api_key"])
    for s in sset.scripts:
        save_script(s, personas_draft_dir / f"{s.id}.yaml")
    typer.echo(f"   ✓ {len(sset.scripts)} 个剧本草稿 → personas_draft/")

    # sampling.yaml(草稿)
    weights = {s.id: 10 for s in sset.scripts}
    sampling = SamplingConfig(weights=weights, noise_overlay=NoiseOverlay())
    save_sampling(sampling, task_dir / "sampling.yaml")
    typer.echo(f"   写出 sampling.yaml")

    # 覆盖检查
    if sset.uncovered:
        typer.echo(f"   ⚠ 仍有 {len(sset.uncovered)} 个 flow 节点无剧本覆盖:{sset.uncovered}")
    else:
        typer.echo("   ✓ 所有 flow 节点都有剧本覆盖")

    # ⑤ grader.py
    typer.echo("\n⑤ 生成 grader.py(模板填空)…")
    save_grader(task_id, task_dir / "grader.py")
    typer.echo(f"   ✓ grader.py")

    typer.echo(f"\n═══ 完成 ═══")
    typer.echo(f"任务目录:tasks/{task_id}/")
    typer.echo(f"下一步:")
    typer.echo(f"  1. 在 UI 审核 rubrics 和 personas 草稿")
    typer.echo(f"  2. 跑批:claw-eval batch --task {task_id} --total 30 --label v1")


@app.command()
def grade(trace: str = typer.Option(..., help="trace.jsonl 路径"),
          task: str = typer.Option(...),
          config: str = typer.Option(None),
          no_judge: bool = typer.Option(False),
          no_judge_cache: bool = typer.Option(
              False, "--no-judge-cache", help="绕过评委缓存(E2 自一致性复判用)")):
    """对已有 trace 重新评分。"""
    task_dir = _task_dir(task)
    task_def = TaskDefinition.from_yaml(task_dir / "task.yaml")
    rubrics = load_rubrics(task_dir / "rubrics.yaml")
    cfg = _load_models_cfg(config)
    _configure_provider(cfg)
    judge = None if no_judge else _make_judge(cfg, no_judge_cache)

    result = _grade_trace(Path(trace), task_def, rubrics, judge)
    typer.echo(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))


@app.command()
def report(result: str = typer.Option(...)):
    """根据 result.json 渲染单 case HTML 报告。"""
    from .report.builder import build_case_report, load_result
    res = load_result(result)
    out = (_ROOT / "reports"
           / f"{Path(result).stem.replace('.result', '')}.html")
    p = build_case_report(res, out)
    typer.echo(f"报告: {p}")


@app.command()
def dashboard(traces_dir: str = typer.Option(None),
              out_dir: str = typer.Option(None)):
    """从 traces_dir 收集所有 result.json → 生成可视化 dashboard 网页。"""
    from .report.builder import build_dashboard_from_dir
    td = Path(traces_dir) if traces_dir else _ROOT / "traces"
    od = Path(out_dir) if out_dir else _ROOT / "reports"
    out = build_dashboard_from_dir(td, od)
    typer.echo(f"Dashboard: {out}")


@app.command()
def recommend(task: str = typer.Option(..., help="任务 id 或目录"),
              top: int = typer.Option(5, help="给出最弱的 N 条建议"),
              config: str = typer.Option(None),
              no_judge: bool = typer.Option(
                  False, help="只产聚合数据,不调 LLM 生成修改建议")):
    """分析评测结果产改进建议:找最弱 rubric + LLM 给「改 Prompt 哪几句」。

    输出 reports/recommendations_<task_id>.json,下次 dashboard 会自动显示。
    """
    from .models.rubric import load_rubrics
    from .report.aggregate import load_results_dir
    from .report.recommend import build_recommendations, save_recommendations

    task_dir = _task_dir(task)
    task_def = TaskDefinition.from_yaml(task_dir / "task.yaml")
    rubrics = load_rubrics(task_dir / "rubrics.yaml")
    cfg = _load_models_cfg(config)
    _configure_provider(cfg)

    results = [r for r in load_results_dir(_ROOT / "traces")
               if r.task_id == task_def.task_id]
    if not results:
        typer.echo(f"[error] traces/ 下没有 {task_def.task_id} 的 result.json")
        typer.echo(f"  请先跑 claw-eval batch --task {task} 产生评测结果")
        raise typer.Exit(1)

    c = _step_cfg(cfg, "recommend")
    rec_model = None if no_judge else c["model"]
    typer.echo(f"分析 {len(results)} 个 result,找最弱 rubric…")
    if rec_model:
        typer.echo(f"将用 {rec_model} 生成可执行建议(可能 30-60s)")
    recs = build_recommendations(
        task_def, results, rubrics,
        judge_model=rec_model, top_n=top,
        reasoning_effort=c["reasoning_effort"],
        api_base=c["api_base"], api_key=c["api_key"])

    if not recs:
        typer.echo("✓ 没有明显弱的 rubric(全部 ≥0.8 或触发次数 <3)")
        return

    out_path = _ROOT / "reports" / f"recommendations_{task_def.task_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_recommendations(task_def.task_id, recs, out_path)
    typer.echo(f"\n✓ {len(recs)} 条建议 → {out_path.name}")
    for i, r in enumerate(recs, 1):
        typer.echo(f"  [{i}] {r['rubric_id']:<32} "
                   f"avg={r['avg_score']:.2f}  severity={r['severity']:.2f}")
    typer.echo(f"\n  下一步:claw-eval dashboard 重生成报告,顶部会显示建议")


@app.command("extract-rubric")
def extract_rubric_cmd(
        task: str = typer.Option(..., help="任务 id 或目录"),
        out: str = typer.Option("rubrics.draft.yaml",
                                help="草稿输出文件(相对 task 目录)"),
        config: str = typer.Option(None)):
    """从任务 Prompt 自动产 rubric YAML 草稿(LLM 抽取,带 category/confidence)。

    流程:extract-rubric → 写 rubrics.draft.yaml → claw-eval review 逐条人审转正。
    """
    from .models.rubric import save_rubrics
    from .rubric.extractor import extract_rubrics

    task_dir = _task_dir(task)
    task_def = TaskDefinition.from_yaml(task_dir / "task.yaml")
    cfg = _load_models_cfg(config)
    _configure_provider(cfg)
    c = _step_cfg(cfg, "extract_rubric")

    typer.echo(f"调 LLM 抽取 rubric({c['model']})…")
    rubrics = extract_rubrics(
        task_def, c["model"], reasoning_effort=c["reasoning_effort"],
        api_base=c["api_base"], api_key=c["api_key"])

    out_path = task_dir / out
    save_rubrics(rubrics, out_path, include_meta=True)
    typer.echo(f"✓ 写出 {len(rubrics)} 条草稿 → {out_path}")
    typer.echo(f"  下一步:claw-eval review --task {task}")


@app.command()
def review(task: str = typer.Option(..., help="任务 id 或目录"),
           draft: str = typer.Option("rubrics.draft.yaml",
                                     help="草稿文件(相对 task 目录)")):
    """逐条人审 rubric 草稿,通过后转正为 rubrics.yaml。

    safety 类必须显式 accept/reject,不可跳过。
    """
    from .models.rubric import load_rubrics, save_rubrics
    from .rubric.reviewer import (
        apply_decisions, gate_blocked, interactive_review, summarize_state,
    )

    task_dir = _task_dir(task)
    draft_path = task_dir / draft
    if not draft_path.exists():
        typer.echo(f"[error] 草稿不存在:{draft_path}")
        typer.echo(f"  请先运行:claw-eval extract-rubric --task {task}")
        raise typer.Exit(1)

    drafts = load_rubrics(draft_path)
    typer.echo(f"=== 审核 {draft_path}({len(drafts)} 条)===")

    state = interactive_review(drafts)

    blocked = gate_blocked(state)
    if blocked:
        typer.echo(f"\n✗ 仍有 safety 类未审:{blocked}")
        raise typer.Exit(1)
    typer.echo(f"\n汇总:{summarize_state(state)}")

    final = apply_decisions(state)
    confirm = typer.prompt(f"\n将写入 {len(final)} 条到 rubrics.yaml,确认? (y/n)",
                           default="y").strip().lower()
    if confirm != "y":
        typer.echo("已取消")
        raise typer.Exit(0)

    target = task_dir / "rubrics.yaml"
    if target.exists():
        backup = task_dir / "rubrics.yaml.bak"
        target.replace(backup)
        typer.echo(f"  旧 rubrics.yaml 备份到 {backup}")
    save_rubrics(final, target, include_meta=False)
    typer.echo(f"✓ 已写入 {target}")


@app.command("extract-personas")
def extract_personas_cmd(
        task: str = typer.Option(..., help="任务 id 或目录"),
        out_dir: str = typer.Option("personas_draft",
                                    help="输出目录(相对 task 目录)"),
        config: str = typer.Option(None)):
    """从任务 Prompt 自动产 persona 剧本草稿(LLM 推荐 5-8 个 persona)。

    保存到 tasks/<task>/personas_draft/<id>.yaml,人工挑选后复制 / 编辑后写入 personas/。
    """
    from .user_simulator.extractor import extract_personas, save_persona_script

    task_dir = _task_dir(task)
    task_def = TaskDefinition.from_yaml(task_dir / "task.yaml")
    cfg = _load_models_cfg(config)
    _configure_provider(cfg)
    c = _step_cfg(cfg, "extract_personas")

    typer.echo(f"调 LLM 抽取 persona({c['model']})…")
    scripts = extract_personas(
        task_def, c["model"], _ROOT / "personalities",
        reasoning_effort=c["reasoning_effort"],
        api_base=c["api_base"], api_key=c["api_key"])

    out_path = task_dir / out_dir
    out_path.mkdir(parents=True, exist_ok=True)
    for s in scripts:
        save_persona_script(s, out_path / f"{s.id}.yaml")
    typer.echo(f"✓ 写出 {len(scripts)} 个 persona 草稿 → {out_path}/")
    typer.echo("  人工挑选后,把要的复制 / 编辑后写到 tasks/<task>/personas/")


@app.command()
def pipeline(task: str = typer.Option(..., help="任务 id 或目录"),
             from_step: int = typer.Option(1, "--from",
                                            help="从第几步开始(1-6)"),
             total: int = typer.Option(30,
                                        help="第 5 步 batch 跑多少 trial"),
             config: str = typer.Option(None),
             no_judge: bool = typer.Option(False)):
    """全流程编排:6 步显式 pipeline,关键节点人审 gate,不黑盒。

    1. extract-rubric    → tasks/<task>/rubrics.draft.yaml
    2. extract-personas  → tasks/<task>/personas_draft/*.yaml
    3. validate          → 一致性检查(命名/safety/触发可达)
    4. review            → 终端逐条审 rubric 草稿(safety 必审),转正 rubrics.yaml
    5. batch --total N   → 比例分配跑评测
    6. dashboard         → 出多页可视化

    任一步失败,修后 `--from <step>` 续跑。
    """
    from .models.rubric import load_rubrics, save_rubrics
    from .report.builder import build_dashboard_from_dir
    from .rubric.extractor import extract_rubrics
    from .rubric.reviewer import (
        apply_decisions, gate_blocked, interactive_review, summarize_state,
    )
    from .user_simulator.extractor import (
        extract_personas, save_persona_script,
    )
    from .validator import validate_task

    task_dir = _task_dir(task)
    cfg = _load_models_cfg(config)
    _configure_provider(cfg)

    steps = ["extract-rubric", "extract-personas", "validate",
             "review", "batch", "dashboard"]

    typer.echo(f"\n═════ claw-eval pipeline · {task} ═════")
    typer.echo("6 步:" + " → ".join(steps))
    typer.echo(f"从第 {from_step} 步开始")

    def hdr(i: int, name: str) -> None:
        typer.echo(f"\n──── [{i}/6] {name} ────")

    # 1. extract-rubric
    if from_step <= 1:
        c1 = _step_cfg(cfg, "extract_rubric")
        hdr(1, f"extract-rubric({c1['model']})")
        task_def = TaskDefinition.from_yaml(task_dir / "task.yaml")
        rubrics = extract_rubrics(
            task_def, c1["model"], reasoning_effort=c1["reasoning_effort"],
            api_base=c1["api_base"], api_key=c1["api_key"])
        save_rubrics(rubrics, task_dir / "rubrics.draft.yaml",
                     include_meta=True)
        typer.echo(f"✓ {len(rubrics)} 条 → rubrics.draft.yaml")

    # 2. extract-personas
    if from_step <= 2:
        c2 = _step_cfg(cfg, "extract_personas")
        hdr(2, f"extract-personas({c2['model']})")
        task_def = TaskDefinition.from_yaml(task_dir / "task.yaml")
        scripts = extract_personas(
            task_def, c2["model"], _ROOT / "personalities",
            reasoning_effort=c2["reasoning_effort"],
            api_base=c2["api_base"], api_key=c2["api_key"])
        out = task_dir / "personas_draft"
        out.mkdir(parents=True, exist_ok=True)
        for s in scripts:
            save_persona_script(s, out / f"{s.id}.yaml")
        typer.echo(f"✓ {len(scripts)} 个 → personas_draft/")

    # 3. validate
    if from_step <= 3:
        hdr(3, "validate(命名 / safety / 触发可达性 / 状态机终止)")
        rep = validate_task(
            task_dir,
            personalities_dir=_ROOT / "personalities",
            noise_file=_ROOT / "configs" / "noise_profiles.yaml",
            sampling_file=task_dir / "sampling.yaml",
        )
        icons = {"error": "✗", "warning": "⚠", "info": "·"}
        for it in rep.issues:
            typer.echo(f"  {icons[it.level]} [{it.code}] {it.message}")
        if not rep.ok:
            typer.echo(f"✗ validate 有 {len(rep.errors)} 错误,修复后用 --from 3 续跑")
            raise typer.Exit(1)
        typer.echo("✓ 通过")

    # 4. review (rubric 人审 gate)
    if from_step <= 4:
        hdr(4, "review(逐条人审 rubric 草稿,safety 必审,通过后转正)")
        draft = task_dir / "rubrics.draft.yaml"
        if not draft.exists():
            typer.echo(f"✗ 草稿不存在 {draft},--from 1 重抽")
            raise typer.Exit(1)
        drafts = load_rubrics(draft)
        state = interactive_review(drafts)
        blocked = gate_blocked(state)
        if blocked:
            typer.echo(f"✗ safety 类未审:{blocked}")
            raise typer.Exit(1)
        final = apply_decisions(state)
        typer.echo(f"\n{summarize_state(state)},将写 {len(final)} 条")
        target = task_dir / "rubrics.yaml"
        if target.exists():
            target.replace(task_dir / "rubrics.yaml.bak")
            typer.echo("  旧 rubrics.yaml → rubrics.yaml.bak")
        save_rubrics(final, target, include_meta=False)
        typer.echo(f"✓ → {target}")

    # 5. batch
    if from_step <= 5:
        hdr(5, f"batch(比例分配,total={total})")
        # 复用 batch 命令(直接调函数会有 typer 装饰问题,这里用 subprocess 干净)
        import subprocess
        import sys
        cmd = [sys.executable, "-m", "claw_eval.cli", "batch",
               "--task", task, "--total", str(total),
               "--no-dashboard-out"]
        if no_judge:
            cmd.append("--no-judge")
        if config:
            cmd += ["--config", config]
        result = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": "src"})
        if result.returncode != 0:
            typer.echo("✗ batch 失败,--from 5 续跑")
            raise typer.Exit(1)

    # 6. dashboard
    if from_step <= 6:
        hdr(6, "dashboard(出多页可视化)")
        out = build_dashboard_from_dir(_ROOT / "traces", _ROOT / "reports")
        typer.echo(f"✓ → {out}")

    typer.echo(f"\n═════ pipeline 完成 ═════")


@app.command()
def web(port: int = typer.Option(8000, help="FastAPI 端口"),
         host: str = typer.Option("0.0.0.0", help="监听地址")):
    """启动 FastAPI web 服务(新 React 前端 + REST API)。

    依赖:`pip install -e '.[web]'`(fastapi + uvicorn)
    前端 dev 模式:cd web && npm install && npm run dev(占 :5173)
    或先 npm run build,FastAPI 同端口托管 SPA。

    Swagger:http://localhost:8000/api/docs
    """
    try:
        import uvicorn
        from claw_eval.api.app import create_app
    except ImportError:
        typer.echo("[error] FastAPI / uvicorn 未装,跑:pip install -e '.[web]'")
        raise typer.Exit(1)
    app_ = create_app()
    typer.echo(f"启动 web: http://localhost:{port}/")
    typer.echo(f"Swagger:  http://localhost:{port}/api/docs")
    typer.echo(f"前端 dev:cd web && npm install && npm run dev")
    uvicorn.run(app_, host=host, port=port, log_level="info")


@app.command()
def editor(port: int = typer.Option(8501, help="Streamlit 端口")):
    """[legacy] 启动 Streamlit 编辑器。

    ⚠ Streamlit UI 已**冻结开发**,新功能只在 React UI (`claw-eval web`) 加。
    保留是为了 fallback,不需要装 Node.js。
    """
    """启动 Persona 编辑器(Streamlit 网页)—— 选性格、画状态机、配 noise、保存 YAML。

    需要先装 ui 依赖:`pip install -e ".[ui]"`(streamlit + pandas)。
    """
    import subprocess
    import sys
    app_file = Path(__file__).parent / "editor" / "app.py"
    if not app_file.exists():
        typer.echo(f"[error] 编辑器入口不存在:{app_file}")
        raise typer.Exit(1)
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_file),
           "--server.port", str(port), "--server.headless", "true"]
    typer.echo(f"启动 Persona 编辑器:http://localhost:{port}")
    typer.echo(f"(Ctrl+C 停止)")
    try:
        subprocess.run(cmd, check=False)
    except FileNotFoundError:
        typer.echo("[error] streamlit 未安装。执行:pip install -e '.[ui]'")
        raise typer.Exit(1)


@app.command()
def validate(task: str = typer.Option(..., help="任务 id 或目录")):
    """对任务做一致性检查 —— 命名 / safety 标记 / trigger 可达性 / 状态机终止 / sampling。"""
    from .validator import validate_task
    task_dir = _task_dir(task)
    rep = validate_task(
        task_dir,
        personalities_dir=_ROOT / "personalities",
        noise_file=_ROOT / "configs" / "noise_profiles.yaml",
        sampling_file=task_dir / "sampling.yaml",
    )
    typer.echo(f"\n=== 校验任务 {rep.task_id} ===")
    icons = {"error": "✗", "warning": "⚠", "info": "·"}
    for level in ("error", "warning", "info"):
        for it in [i for i in rep.issues if i.level == level]:
            typer.echo(f"  {icons[level]} [{it.code}] {it.message}")
    if rep.ok:
        if rep.warnings:
            typer.echo(f"\n✓ 通过({len(rep.warnings)} 警告,无错误)")
        else:
            typer.echo("\n✓ 通过 —— 无问题")
    else:
        typer.echo(f"\n✗ 校验失败:{len(rep.errors)} 错误")
        raise typer.Exit(1)


@app.command("meta-eval")
def meta_eval_cmd(
        task: str = typer.Option(..., help="任务 id"),
        sample: int = typer.Option(
            0, help="≥1 时执行抽样:分层抽 N 条 LLM Judge 评分供人工标注"),
        run_id: str = typer.Option("", help="限定某次测试;留空 = 全部历史"),
        seed: int = typer.Option(42)):
    """Meta-Eval 人工校准 —— 抽样标注任务 / 输出人机一致率报告。

    用法:
      claw-eval meta-eval --task live_upgrade --sample 30   # 1. 抽样
      (网页「Meta-Eval 校准」页逐条标注,或手编 annotations JSONL)
      claw-eval meta-eval --task live_upgrade               # 2. 看校准报告
    """
    from .meta_eval import (
        collect_judge_scores, compute_calibration,
        load_annotations, load_samples, save_samples, stratified_sample,
    )
    task_dir = _task_dir(task)
    task_id = task_dir.name

    if sample > 0:
        items = collect_judge_scores(_ROOT / "traces", task_id=task_id,
                                     run_id=run_id or None)
        if not items:
            typer.echo("[error] 没有可抽样的 LLM Judge 评分;先跑一次带 Judge 的测试")
            raise typer.Exit(1)
        picked = stratified_sample(items, n=sample, seed=seed)
        p = save_samples(_ROOT, task_id, picked)
        rubrics = sorted({i.rubric_id for i in picked})
        typer.echo(f"✓ 从 {len(items)} 条 Judge 评分中分层抽出 {len(picked)} 条")
        typer.echo(f"  覆盖 {len(rubrics)} 个 rubric:{', '.join(rubrics)}")
        typer.echo(f"  样本文件:{p}")
        typer.echo(f"  → 打开网页「任务 → Meta-Eval 校准」逐条标注")
        return

    samples = load_samples(_ROOT, task_id)
    if not samples:
        typer.echo("[error] 还没抽样。先 --sample 30")
        raise typer.Exit(1)
    anns = load_annotations(_ROOT, task_id)
    rep = compute_calibration(samples, anns)
    typer.echo(f"\n═══ Meta-Eval 校准报告 · {task_id} ═══")
    typer.echo(f"  标注进度: {rep.n_annotated}/{rep.n_samples}")
    if rep.n_annotated == 0:
        typer.echo("  (还没有标注,先去网页标注)")
        return
    typer.echo(f"  人机一致率: {rep.agreement_rate:.1%}   "
               f"(|judge-human| ≤ 0.2 算一致)")
    bias_desc = "Judge 偏松" if rep.mean_bias > 0.05 else (
        "Judge 偏严" if rep.mean_bias < -0.05 else "无系统性偏差")
    typer.echo(f"  系统性偏差: {rep.mean_bias:+.3f}({bias_desc})")
    typer.echo("\n  按 rubric:")
    for rid, br in sorted(rep.by_rubric.items(),
                          key=lambda kv: kv[1]["agreement_rate"]):
        flag = " ⚠ 不可靠" if br["agreement_rate"] < 0.7 else ""
        typer.echo(f"    {rid:40} 一致率 {br['agreement_rate']:.0%} "
                   f"(n={br['n']}, bias {br['mean_bias']:+.2f}){flag}")
    if rep.disagreements:
        typer.echo(f"\n  分歧 case({len(rep.disagreements)} 条):")
        for d in rep.disagreements[:5]:
            typer.echo(f"    {d['item_id']}")
            typer.echo(f"      judge={d['judge_score']} human={d['human_score']}"
                       f"  {d['comment']}")


@app.command()
def cost(run: str = typer.Option(..., help="run_id 或 traces/ 下的目录路径"),
         config: str = typer.Option(
             None, help="models 配置 yaml;manifest 没有 pricing 时用它兜底"),
         out: str = typer.Option(
             "", help="JSON 输出路径(默认 reports/cost_<run_id>.json)")):
    """汇总一个 run 的 SUT / 用户模拟器 / 评委 token 用量与预估花费。

    价格优先取该 run manifest.json 里各角色的 pricing 块(跑批时的实际配置);
    manifest 没有(或都没配 pricing)则退回 --config 指定的(或默认)models.yaml。
    """
    from .experiment.cost import summarize_run_cost
    from .experiment.manifest import load_manifest

    def _resolve(name: str) -> Path:
        p = Path(name)
        return p if p.is_dir() else _ROOT / "traces" / name

    run_dir = _resolve(run)
    if not run_dir.exists():
        typer.echo(f"[error] run 目录不存在: {run_dir}")
        raise typer.Exit(1)

    manifest_path = run_dir / "manifest.json"
    pricing_source = f"config:{config or 'configs/models.yaml(默认)'}"
    cfg = None
    if manifest_path.exists():
        manifest = load_manifest(manifest_path)
        if any((role_cfg or {}).get("pricing")
              for role_cfg in manifest.models.values()):
            cfg = manifest.models
            pricing_source = f"manifest:{manifest_path}"
    if cfg is None:
        cfg = _load_models_cfg(config)

    summary = summarize_run_cost(run_dir, cfg)
    summary["pricing_source"] = pricing_source

    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))

    out_path = Path(out) if out else _ROOT / "reports" / f"cost_{run_dir.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    typer.echo(f"\nJSON → {out_path}")


@app.command("label-nodes")
def label_nodes_cmd(
        run: str = typer.Option(..., help="run_id 或 traces/ 下的目录路径"),
        task: str = typer.Option(..., help="任务 id 或目录(需有 node_defs.yaml)"),
        config: str = typer.Option(None, help="models 配置 yaml"),
        force: bool = typer.Option(False, help="已有同版本标注也重标"),
        no_cache: bool = typer.Option(False, "--no-cache",
                                      help="绕过标注缓存(读写都不走)"),
        slot: str = typer.Option(
            "primary", help="primary = 主标注器;secondary = §3.3 C 分流用第二模型")):
    """#5 事后节点标注:逐通判机会/动作是否发生,写 .nodes.json 并重算覆盖。

    主标注器走 models.yaml 的 node_labeler 步骤,没配则沿用 judge(评委家族)。
    --slot secondary 走 node_labeler_secondary 步骤(必须单独配 model,且与主标注器
    不同模型、不同 family),写 .nodes.secondary.json,不重算覆盖。
    """
    from .coverage.label_run import label_run
    from .coverage.node_labeler import NodeLabeler, load_node_definitions
    from .execution.runtime import default_judge_cache_dir

    run_dir = Path(run) if Path(run).is_dir() else _ROOT / "traces" / run
    task_dir = _task_dir(task)
    defs = load_node_definitions(task_dir / "node_defs.yaml")
    if defs is None or not run_dir.exists():
        typer.echo(f"[error] 缺 {task_dir / 'node_defs.yaml'} 或 run 目录 {run_dir}")
        raise typer.Exit(1)
    if defs.status != "frozen":
        typer.echo("[warn] node_defs 仍是 draft,标注结果只能作开发用")
    cfg = _load_models_cfg(config)
    step = _step_cfg(cfg, "node_labeler", fallback="judge")
    if slot == "secondary":
        if not (cfg.get("node_labeler_secondary") or {}).get("model"):
            typer.echo("[error] models.yaml 缺 node_labeler_secondary.model")
            raise typer.Exit(1)
        primary = step
        step = _step_cfg(cfg, "node_labeler_secondary", fallback="judge")
        same_family = (primary.get("family") and step.get("family")
                       and primary["family"] == step["family"])
        if step["model"] == primary["model"] or same_family:
            typer.echo("[error] 第二模型须与主标注器不同模型、不同 family(§3.3 C)")
            raise typer.Exit(1)
    elif slot != "primary":
        typer.echo(f"[error] 未知 slot: {slot}")
        raise typer.Exit(1)
    cache_dir = None if no_cache else default_judge_cache_dir(_ROOT).parent / "node_labels"
    labeler = NodeLabeler(step["model"], temperature=step.get("temperature", 0.0),
                          reasoning_effort=step.get("reasoning_effort"),
                          api_base=step["api_base"], api_key=step["api_key"],
                          cache_dir=cache_dir)
    stats = label_run(run_dir, task_dir, defs, labeler, repo_root=_ROOT,
                      force=force, slot=slot, log=typer.echo)
    typer.echo(json.dumps(stats, ensure_ascii=False))


def _verify_entries(run_dir: Path, task_dir: Path, defs):
    """读一个 run 的主/第二标注与探针真值 → QueueEntry 列表 + 探针真值表。"""
    from .coverage.label_run import declared_nodes_by_persona, dialogue_traces, labels_path
    from .coverage.node_labeler import load_node_labels
    from .coverage.verification import QueueEntry, load_probe_texts, probe_truth
    from .runner.trace_io import load_trace

    declared = declared_nodes_by_persona(task_dir)
    probe_texts = load_probe_texts(task_dir)
    entries, probe, missing = [], {}, []
    traces = dialogue_traces(run_dir, defs.task_id)
    if not traces:
        raise FileNotFoundError(f"{run_dir}: 没有任务 {defs.task_id} 的对话 trace")
    for trace in traces:
        start, messages, _ = load_trace(trace)
        trace_id = str(start.get("trace_id", trace.stem))
        persona_id = start.get("persona_id", "")
        primary_path = labels_path(trace)
        if not primary_path.exists():
            missing.append(trace.name)
            continue
        secondary_path = labels_path(trace, "secondary")
        probe[trace_id] = probe_truth(defs, messages, probe_texts)
        entries.append(QueueEntry(
            trace_id=trace_id, trace_path=str(trace), script_id=persona_id,
            declared=declared.get(persona_id, []),
            primary=load_node_labels(primary_path),
            secondary=(load_node_labels(secondary_path)
                       if secondary_path.exists() else None),
            probe=probe[trace_id]))
    if missing:
        raise FileNotFoundError(f"{len(missing)} 通缺主标注,先跑 label-nodes: "
                                + ", ".join(missing[:5]))
    return entries, probe


def _verdict_store(task_dir: Path):
    from .coverage.verification import VerdictStore
    return VerdictStore(_ROOT / "annotations" / "node_verify" / f"{task_dir.name}.jsonl")


@app.command("verify-queue")
def verify_queue_cmd(
        run: str = typer.Option(..., help="run_id 或 traces/ 下的目录路径"),
        task: str = typer.Option(..., help="任务 id 或目录"),
        force: bool = typer.Option(False, help="覆盖已有队列(破坏预登记,慎用)")):
    """§3.3 B/C:生成人工核对队列(固定 seed,落盘 traces/<run>/verify_queue.json)。"""
    from .coverage.node_labeler import load_node_definitions
    from .coverage.verification import build_queue, save_queue

    run_dir = Path(run) if Path(run).is_dir() else _ROOT / "traces" / run
    task_dir = _task_dir(task)
    defs = load_node_definitions(task_dir / "node_defs.yaml")
    if defs is None:
        typer.echo(f"[error] 缺 {task_dir / 'node_defs.yaml'}")
        raise typer.Exit(1)
    try:
        entries, _ = _verify_entries(run_dir, task_dir, defs)
        queue = build_queue(entries, defs, task_id=defs.task_id, dataset=run_dir.name)
        path = save_queue(queue, run_dir / "verify_queue.json", force=force)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        typer.echo(f"[error] {exc}")
        raise typer.Exit(1)
    typer.echo(json.dumps(queue.counts, ensure_ascii=False))
    typer.echo(f"待核 {len(queue.items)} 条,已写 {path}")


@app.command("verify-nodes")
def verify_nodes_cmd(
        run: str = typer.Option(..., help="run_id 或 traces/ 下的目录路径"),
        task: str = typer.Option(..., help="任务 id 或目录"),
        queue: str = typer.Option(
            "verify_queue.json",
            help="run 目录下的队列文件;故障注入变体核验用 qc/qc_queue.json")):
    """§3.3 盲核:逐条显示对话与节点定义,人工判发生/没发生/无法判断。随时 q 退出。"""
    from .coverage.node_labeler import load_node_definitions
    from .coverage.verification import (
        HumanVerdict, check_evidence, load_queue, pending_items, render_item,
        validate_queue_version,
    )
    from .runner.trace_io import load_trace

    run_dir = Path(run) if Path(run).is_dir() else _ROOT / "traces" / run
    task_dir = _task_dir(task)
    defs = load_node_definitions(task_dir / "node_defs.yaml")
    queue_path = run_dir / queue
    if defs is None or not queue_path.exists():
        typer.echo(f"[error] 缺 node_defs.yaml 或 {queue_path}(先跑 verify-queue / qc-build)")
        raise typer.Exit(1)
    queue = load_queue(queue_path)
    try:
        validate_queue_version(queue, defs)
    except ValueError as exc:
        typer.echo(f"[error] {exc}")
        raise typer.Exit(1)
    store = _verdict_store(task_dir)
    todo = pending_items(queue, store.load(defs.sha256()))
    nodes = {n.id: n for n in defs.nodes}
    typer.echo(f"待核 {len(todo)} 条。输入 1=发生 2=没发生 3=无法判断 q=退出")
    for index, item in enumerate(todo, 1):
        _, messages, _ = load_trace(item.trace_path)
        node = nodes[item.def_id]
        typer.echo(f"\n[{index}/{len(todo)}]")
        typer.echo(render_item(node, messages))
        while True:
            choice = typer.prompt("判定", default="").strip().lower()
            if choice == "q":
                typer.echo("已保存,下次继续。")
                return
            verdict = {"1": "occurred", "2": "not_occurred",
                       "3": "undeterminable"}.get(choice)
            if verdict is None:
                continue
            turns: list[int] = []
            if verdict == "occurred":
                raw = typer.prompt("证据轮号(空格分隔)", default="")
                turns = [int(t) for t in raw.split() if t.isdigit()]
            error = check_evidence(verdict, turns, node, messages)
            if error:
                typer.echo(f"  {error}")
                continue
            note = typer.prompt("备注(可空)", default="")
            store.append(HumanVerdict(
                trace_id=item.trace_id, def_id=item.def_id,
                defs_sha256=defs.sha256(), verdict=verdict,
                evidence_turns=turns, note=note))
            break
    typer.echo("本队列已核完。")


def _labeler_for(cfg: dict, cache: bool):
    from .coverage.node_labeler import NodeLabeler
    from .execution.runtime import default_judge_cache_dir
    step = _step_cfg(cfg, "node_labeler", fallback="judge")
    return NodeLabeler(step["model"], temperature=step.get("temperature", 0.0),
                       reasoning_effort=step.get("reasoning_effort"),
                       api_base=step["api_base"], api_key=step["api_key"],
                       cache_dir=(default_judge_cache_dir(_ROOT).parent / "node_labels"
                                  if cache else None))


def _qc_args(run: str, task: str):
    from .coverage.node_labeler import load_node_definitions
    run_dir = Path(run) if Path(run).is_dir() else _ROOT / "traces" / run
    task_dir = _task_dir(task)
    defs = load_node_definitions(task_dir / "node_defs.yaml")
    if defs is None or not run_dir.exists():
        typer.echo(f"[error] 缺 {task_dir / 'node_defs.yaml'} 或 run 目录 {run_dir}")
        raise typer.Exit(1)
    return run_dir, task_dir, defs


@app.command("qc-build")
def qc_build_cmd(run: str = typer.Option(..., help="run_id 或目录"),
                 task: str = typer.Option(..., help="任务 id 或目录"),
                 limit: int = typer.Option(20, help="来源对话上限"),
                 force: bool = typer.Option(False, help="覆盖已有质控样本(慎用)")):
    """§3.3 D:生成 I1 变体(删探针轮)与变体有效性核验队列 qc/qc_queue.json。"""
    from .coverage.qc_run import build_qc
    run_dir, task_dir, defs = _qc_args(run, task)
    try:
        queue = build_qc(run_dir, task_dir, defs, limit=limit, force=force)
    except (FileExistsError, ValueError) as exc:
        typer.echo(f"[error] {exc}")
        raise typer.Exit(1)
    typer.echo(json.dumps(queue.counts, ensure_ascii=False))
    typer.echo("下一步: verify-nodes --queue qc/qc_queue.json 核验变体;qc-label 标注")


@app.command("qc-label")
def qc_label_cmd(run: str = typer.Option(..., help="run_id 或目录"),
                 task: str = typer.Option(..., help="任务 id 或目录"),
                 config: str = typer.Option(None, help="models 配置 yaml"),
                 limit: int = typer.Option(20, help="I0a / 声明对照的来源对话上限")):
    """§3.3 D:标注 I1 变体,并绕缓存做 I0a 重跑与声明对照(真实/错误声明)。"""
    from .coverage.qc_run import label_qc
    run_dir, task_dir, defs = _qc_args(run, task)
    cfg = _load_models_cfg(config)
    try:
        stats = label_qc(run_dir, task_dir, defs, _labeler_for(cfg, cache=True),
                         _labeler_for(cfg, cache=False), limit=limit)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"[error] {exc}")
        raise typer.Exit(1)
    typer.echo(json.dumps(stats, ensure_ascii=False))


@app.command("qc-summary")
def qc_summary_cmd(run: str = typer.Option(..., help="run_id 或目录"),
                   task: str = typer.Option(..., help="任务 id 或目录"),
                   limit: int = typer.Option(20, help="与 qc-label 一致"),
                   out: str = typer.Option("", help="JSON 输出(默认 reports/qc_<run>.json)")):
    """§3.3 D 汇总:I1 成对正确率、I0a 目标改变率(门槛)与声明对照(描述)。"""
    from .coverage.qc_run import summarize_qc
    run_dir, task_dir, defs = _qc_args(run, task)
    try:
        summary = summarize_qc(run_dir, task_dir, defs,
                               _verdict_store(task_dir).load(defs.sha256()), limit=limit)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"[error] {exc}")
        raise typer.Exit(1)
    i1, i0a = summary["i1"], summary["i0a"] or {}
    typer.echo(f"I1: 有效 {i1['n_valid']} 正确率 {i1['rate']} → {i1['gate']}"
               f"(待核/未标 {summary['i1_pending_items']})")
    typer.echo(f"I0a: n={i0a.get('n')} 目标改变率 {i0a.get('rate')} → {i0a.get('gate')}")
    typer.echo(f"声明对照: {summary['declaration_contrast']}")
    out_path = Path(out) if out else _ROOT / "reports" / f"qc_{run_dir.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(f"已写 {out_path}")


@app.command("e4-pilot")
def e4_pilot_cmd(
        full: str = typer.Option(..., help="完整 prompt 配置的 run(如 e4pilot_full)"),
        cropped: str = typer.Option("", help="裁剪配置的 run(只作诊断)"),
        task: str = typer.Option("live_upgrade", help="任务 id 或目录"),
        labeler_validated: bool = typer.Option(
            False, help="标注器已过冻结检验集校验(否则判定标 provisional)"),
        verified: bool = typer.Option(
            False, help="附加 §3.3 核对后的汇总(需 verify_queue.json 与人工结论)"),
        out: str = typer.Option("", help="JSON 输出(默认 reports/e4pilot_<full>.json)")):
    """E4-pilot 汇总:剧本级声明召回率 + 聚类 bootstrap CI + 0.95 门槛判定。"""
    from .coverage.label_run import declared_nodes_by_persona
    from .coverage.node_labeler import load_node_definitions
    from .experiment.e4_pilot import load_pilot_cases, summarize_pilot

    def _resolve(name: str) -> Path:
        return Path(name) if Path(name).is_dir() else _ROOT / "traces" / name

    task_dir = _task_dir(task)
    defs = load_node_definitions(task_dir / "node_defs.yaml")
    if defs is None:
        typer.echo(f"[error] 缺 {task_dir / 'node_defs.yaml'}")
        raise typer.Exit(1)
    declared = declared_nodes_by_persona(task_dir)
    try:
        full_cases = load_pilot_cases(_resolve(full), declared)
        cropped_cases = load_pilot_cases(_resolve(cropped), declared) if cropped else None
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"[error] {exc}")
        raise typer.Exit(1)
    summary = summarize_pilot(full_cases, cropped_cases, defs,
                              labeler_validated=labeler_validated)
    if verified:
        from .coverage.verification import load_queue
        from .experiment.e4_pilot import summarize_verified
        queue_path = _resolve(full) / "verify_queue.json"
        if not queue_path.exists():
            typer.echo(f"[error] 缺 {queue_path}(先跑 verify-queue)")
            raise typer.Exit(1)
        try:
            queue = load_queue(queue_path)
            _, probe = _verify_entries(_resolve(full), task_dir, defs)
            summary["verified"] = summarize_verified(
                full_cases, defs, queue, _verdict_store(task_dir).load(defs.sha256()),
                probe)
        except (FileNotFoundError, ValueError) as exc:
            typer.echo(f"[error] {exc}")
            raise typer.Exit(1)
        ver = summary["verified"]
        typer.echo(f"核对后判定: {ver['decision']}(待核 {ver['pending_items']} 条)")
        for flag in ver["flags"]:
            typer.echo(f"  ! {flag}")
    rec = summary["full"]["recall"]
    fmt = lambda v: "NA" if v is None else f"{v:.3f}"  # noqa: E731
    typer.echo(f"完整配置 n={rec['n_cases']} 剧本={rec['n_scripts']} 召回="
               f"{fmt(rec['point'])} 95%CI=[{fmt(rec['ci_low'])}, {fmt(rec['ci_high'])}]"
               f" ({rec['interval_method']})")
    typer.echo(f"判定: {summary['decision']}"
               + (" [provisional: " + "; ".join(summary["provisional_reasons"]) + "]"
                  if summary["provisional"] else "")
               + (f"; unknown 按到达计则为 {summary['decision_if_unknown_reached']}"
                  if summary["decision_sensitive_to_unknown"] else ""))
    typer.echo(f"漏测节点: {summary['full']['missed_nodes']}")
    out_path = Path(out) if out else _ROOT / "reports" / f"e4pilot_{Path(full).name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    typer.echo(f"已写 {out_path}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
