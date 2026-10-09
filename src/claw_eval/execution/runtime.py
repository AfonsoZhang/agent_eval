"""Model/runtime dependencies for one evaluation case."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import yaml

from ..coverage import (
    extract_case_coverage, infer_flow_observations, save_case_coverage,
)
from ..experiment import append_jsonl, atomic_write_json
from ..graders.llm_judge import LLMJudge
from ..graders.registry import get_grader
from ..models.persona import load_noise_kinds, load_persona
from ..models.flow import load_flow
from ..models.task import TaskDefinition
from ..runner import llm_client
from ..runner.dialogue_loop import run_dialogue
from ..runner.trace_io import load_trace
from ..usage import summarize_calls


def load_models_config(repo_root: Path, path: str | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else repo_root / "configs" / "models.yaml"
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def load_saved_api_key(key_env: str) -> str | None:
    path = Path.home() / ".claw_eval" / "api_keys.yaml"
    if not path.exists():
        return None
    try:
        keys = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return None
    return keys.get(key_env.removesuffix("_API_KEY").lower()) or None


def configure_provider(cfg: dict[str, Any]) -> str | None:
    """Configure the gateway and return a warning instead of printing it."""
    provider = cfg.get("provider")
    if not provider:
        return None
    base_url = provider.get("base_url")
    key_env = provider.get("api_key_env", "")
    api_key = os.environ.get(key_env) if key_env else None
    if not api_key and key_env:
        api_key = load_saved_api_key(key_env)
    llm_client.configure(api_base=base_url, api_key=api_key)
    if base_url and not api_key:
        return (f"{key_env} 未设置(环境变量和 UI 保存的都没有),LLM 调用会失败。"
                f"export {key_env}=<key> 或在网页「全局配置」里填")
    return None


def step_config(cfg: dict[str, Any], step: str,
                fallback: str = "judge") -> dict[str, Any]:
    """读某步骤的模型 + 网关配置;缺失字段 fallback 到指定角色,再 fallback 到顶层 provider。

    支持每个步骤(sut / simulator / judge / extract_rubric / extract_personas /
    extract_flow / extract_variables / recommend / apply_patch)可选地单独指定
    网关,不用都走顶层 ``provider``::

        provider: {base_url: ..., api_key_env: DEEPSEEK_API_KEY}
        judge:
          model: glm-5.2
          base_url: https://open.bigmodel.cn/api/paas/v4   # 可选,覆盖 provider.base_url
          api_key_env: ZHIPU_API_KEY                         # 可选,覆盖 provider.api_key_env
          family: zhipu-glm                                  # 可选,自由文本,仅透传不参与逻辑

    ``base_url``/``api_key_env`` 各自独立覆盖,优先级:该步骤自己的值 >
    fallback 角色的值(仅当本步骤没配 model、沿用 fallback 的模型时)> 顶层 provider。若只设了
    ``base_url`` 没设 ``api_key_env``,key 仍按上述链路找 api_key_env,
    再用它去 ``os.environ`` / ``load_saved_api_key`` 取实际 key。

    返回值新增 ``api_base`` / ``api_key`` / ``api_key_env`` / ``family``;
    其余既有字段(model/temperature/reasoning_effort)不变。key 本身只出现在
    返回的 ``api_key`` 字段里,不做任何日志打印。
    """
    fallback_value, value = cfg.get(fallback, {}), cfg.get(step, {})
    provider = cfg.get("provider") or {}
    # 网关跟着模型走:本步骤自己配了 model 时不继承 fallback 角色的网关,
    # 否则会出现「DeepSeek 模型名发到评委的 GLM 网关」这种错配。
    endpoint_parent = {} if value.get("model") else fallback_value
    base_url = (value.get("base_url") or endpoint_parent.get("base_url")
               or provider.get("base_url"))
    api_key_env = (value.get("api_key_env") or endpoint_parent.get("api_key_env")
                  or provider.get("api_key_env") or "")
    api_key = os.environ.get(api_key_env) if api_key_env else None
    if not api_key and api_key_env:
        api_key = load_saved_api_key(api_key_env)
    family = value.get("family") or endpoint_parent.get("family")
    return {
        "model": value.get("model") or fallback_value.get("model", ""),
        "temperature": value.get("temperature", fallback_value.get("temperature", 0.0)),
        "reasoning_effort": value.get(
            "reasoning_effort", fallback_value.get("reasoning_effort")),
        "api_base": base_url,
        "api_key": api_key,
        "api_key_env": api_key_env or None,
        "family": family,
    }


_KNOWN_STEPS = ("sut", "simulator", "judge", "extract_rubric", "extract_personas",
               "extract_flow", "extract_variables", "recommend", "apply_patch")


def step_endpoint_warnings(cfg: dict[str, Any]) -> list[str]:
    """逐步骤检查:若某步骤显式换了网关(base_url/api_key_env 不同于顶层 provider)

    但找不到 key,返回警告列表(文案风格与 configure_provider 一致)。顶层
    provider 自己缺 key 的警告仍由 configure_provider 产出,这里只覆盖
    「per-step override 但缺 key」这一种情况,避免每个走默认 provider 的
    步骤都重复报警。
    """
    provider = cfg.get("provider") or {}
    default_base = provider.get("base_url")
    default_key_env = provider.get("api_key_env")
    warnings: list[str] = []
    for step in _KNOWN_STEPS:
        if step not in cfg:
            continue
        value = step_config(cfg, step)
        overridden = (value["api_base"] != default_base
                     or value["api_key_env"] != default_key_env)
        if overridden and value["api_base"] and not value["api_key"]:
            key_env = value["api_key_env"] or ""
            warnings.append(
                f"[{step}] {key_env} 未设置(环境变量和 UI 保存的都没有),"
                f"LLM 调用会失败。export {key_env}=<key> 或在网页「全局配置」里填")
    return warnings


def default_judge_cache_dir(repo_root: Path) -> Path:
    """评委缓存(#3)的默认落盘位置 —— 调用方决定要不要传(None = 不缓存)。"""
    return repo_root / ".cache" / "judge"


def make_judge(cfg: dict[str, Any],
              cache_dir: str | Path | None = None) -> LLMJudge:
    value = step_config(cfg, "judge")
    return LLMJudge(value["model"], value["temperature"], value["reasoning_effort"],
                    api_base=value["api_base"], api_key=value["api_key"],
                    cache_dir=cache_dir)


class _JudgeCallRecorder:
    """按 case 包一层评委,收集每次 evaluate 带回的 llm_call。

    评委实例被 batch 多线程共享,用量不能记在它身上;在这里包一层,
    各任务的 grader.py 不必改动就能拿到本 case 的评委用量。
    """

    def __init__(self, judge: Any):
        self._judge = judge
        self.calls: list[dict] = []

    def evaluate(self, *args: Any, **kwargs: Any) -> Any:
        result = self._judge.evaluate(*args, **kwargs)
        self.calls.append(getattr(result, "llm_call", None) or {
            "usage": None, "model_id": None, "attempts": None, "latency_ms": None})
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._judge, name)


def grade_trace(trace_path: Path, task: TaskDefinition, rubrics: list[Any],
                judge: Any, repo_root: Path):
    _start, messages, _end = load_trace(trace_path)
    recorder = _JudgeCallRecorder(judge) if judge is not None else None
    result = get_grader(task.task_dir).grade(messages, task, rubrics, recorder)
    result.judge_usage = summarize_calls(recorder.calls) if recorder and recorder.calls else None
    resolved = trace_path.resolve()
    try:
        result.trace_path = str(resolved.relative_to(repo_root))
    except ValueError:
        result.trace_path = str(resolved)
    return result


def run_one_trial(
    *, repo_root: Path, task_dir: Path, task: TaskDefinition,
    rubrics: list[Any], persona_name: str, trial_index: int,
    total_trials: int, cfg: dict[str, Any], judge: Any, run_id: str,
    noise_overlay_kinds: list[Any] | None = None, persona_override: Any = None,
    log: Callable[[str], None] | None = None,
    prompt_variant: str | None = None,
) -> float:
    if judge is None and get_grader(task_dir).requires_judge:
        raise ValueError("此任务需要 LLM Judge，不能使用 --no-judge；尚未发起对话调用")
    persona = persona_override or load_persona(
        task_dir / "personas" / f"{persona_name}.yaml",
        personalities_dir=repo_root / "personalities",
        noise_file=repo_root / "configs" / "noise_profiles.yaml",
    )
    if noise_overlay_kinds:
        kinds = load_noise_kinds(repo_root / "configs" / "noise_profiles.yaml")
        persona = persona.model_copy(update={
            "noise_rate": 1.0,
            "noise_kinds": [kinds[key] for key in noise_overlay_kinds if key in kinds],
        })
    trace_path = (repo_root / "traces" / run_id /
                  f"{task.task_id}_{persona_name}_t{trial_index + 1}.jsonl")
    # 对话双方不 fallback 到评委:缺的字段只能来自本角色或顶层 provider。
    sut_cfg = step_config(cfg, "sut", fallback="sut")
    simulator_cfg = step_config(cfg, "simulator", fallback="simulator")
    run_dialogue(
        task, persona, sut_model=cfg["sut"]["model"],
        simulator_model=cfg["simulator"]["model"], trace_path=trace_path,
        sut_temperature=cfg["sut"].get("temperature", 0.7),
        simulator_temperature=cfg["simulator"].get("temperature", 0.7),
        sut_reasoning_effort=sut_cfg["reasoning_effort"],
        simulator_reasoning_effort=simulator_cfg["reasoning_effort"],
        simulator_seed=trial_index + 1,
        sut_api_base=sut_cfg["api_base"], sut_api_key=sut_cfg["api_key"],
        simulator_api_base=simulator_cfg["api_base"],
        simulator_api_key=simulator_cfg["api_key"],
        prompt_variant=prompt_variant,
    )
    result = grade_trace(trace_path, task, rubrics, judge, repo_root)
    result.persona_id = persona.id
    result.script_id = getattr(persona, "script_id", "") or persona.id
    try:
        result.demographics = persona.demographics.model_dump()
    except Exception:  # noqa: BLE001
        pass
    atomic_write_json(trace_path.with_suffix(".result.json"), result.model_dump())
    start, messages, _end = load_trace(trace_path)
    flow = load_flow(task_dir / "flow.yaml")
    if flow is not None:
        observations = infer_flow_observations(flow, result)
        for observation in observations:
            append_jsonl(trace_path, {
                "event": "flow_observation", **observation,
                "source": "rubric_evidence",
            })
        evidenced = [item for item in observations
                     if item.get("evidence_turn") is not None]
        allowed_edges = {tuple(edge) for edge in flow.edges if len(edge) == 2}
        for source, target in zip(evidenced, evidenced[1:]):
            edge = (source["node_id"], target["node_id"])
            if edge in allowed_edges:
                append_jsonl(trace_path, {
                    "event": "flow_transition", "source_node": edge[0],
                    "target_node": edge[1],
                    "evidence_turn": target["evidence_turn"],
                    "source": "rubric_evidence",
                })
    triggers = {rubric.id for rubric in rubrics if rubric.trigger is not None}
    coverage = extract_case_coverage(
        start, messages, result, persona, trigger_rubric_ids=triggers, flow=flow)
    save_case_coverage(coverage, trace_path.with_suffix(".coverage.json"))
    if log:
        log(f"  ✓ [{persona_name} t{trial_index + 1}/{total_trials}] "
            f"task_score={result.task_score} passed={result.passed}")
    return result.task_score
