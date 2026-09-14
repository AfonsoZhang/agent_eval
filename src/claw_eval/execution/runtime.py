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
    fallback_value, value = cfg.get(fallback, {}), cfg.get(step, {})
    return {
        "model": value.get("model") or fallback_value.get("model", ""),
        "temperature": value.get("temperature", fallback_value.get("temperature", 0.0)),
        "reasoning_effort": value.get(
            "reasoning_effort", fallback_value.get("reasoning_effort")),
    }


def make_judge(cfg: dict[str, Any]) -> LLMJudge:
    value = step_config(cfg, "judge")
    return LLMJudge(value["model"], value["temperature"], value["reasoning_effort"])


def grade_trace(trace_path: Path, task: TaskDefinition, rubrics: list[Any],
                judge: Any, repo_root: Path):
    _start, messages, _end = load_trace(trace_path)
    result = get_grader(task.task_dir).grade(messages, task, rubrics, judge)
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
) -> float:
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
    run_dialogue(
        task, persona, sut_model=cfg["sut"]["model"],
        simulator_model=cfg["simulator"]["model"], trace_path=trace_path,
        sut_temperature=cfg["sut"].get("temperature", 0.7),
        simulator_temperature=cfg["simulator"].get("temperature", 0.7),
        sut_reasoning_effort=cfg["sut"].get("reasoning_effort"),
        simulator_reasoning_effort=cfg["simulator"].get("reasoning_effort"),
        simulator_seed=trial_index + 1,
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
