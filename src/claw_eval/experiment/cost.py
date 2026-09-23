"""跑批花费估算 —— 吃 usage.summarize_calls() 的按角色汇总,套单价算钱。

价格不写死在代码里,来自 models.yaml(或 manifest.json 里已经落盘的那份)
每个角色下可选的 `pricing` 块::

    sut:
      model: deepseek-v4-flash
      pricing:
        currency: CNY
        input_per_mtok: 1.0
        output_per_mtok: 2.0
        cached_input_per_mtok: 0.2   # 可选,缺省退回 input_per_mtok
        as_of: "2026-09-21"
        source: "https://..."

一个 run 目录里 SUT / 用户模拟器 / 评委三个角色可能用不同厂商、不同币种的
模型,summarize_run_cost() 按角色分别算,总花费按币种分组,不跨币种相加。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..runner.trace_io import load_trace

_SUMMARY_KEYS = ("calls", "calls_with_usage", "cache_hits", "prompt_tokens",
                 "completion_tokens", "total_tokens", "reasoning_tokens",
                 "cached_prompt_tokens", "attempts")


def usage_cost(summary: dict | None, pricing: dict | None) -> dict[str, Any]:
    """把一份 summarize_calls() 形状的用量汇总换算成花费。

    status:
      - "unknown": 没配价格,或该角色完全没有已知用量(calls_with_usage=0)。
      - "partial": 有价格、有部分用量,但 calls_with_usage < calls
        (部分调用的用量未知,比如失败重试),amount 只覆盖已知部分。
      - "complete": 有价格,且所有调用都有已知用量。
    """
    summary = summary or {}
    calls = summary.get("calls", 0) or 0
    calls_with_usage = summary.get("calls_with_usage", 0) or 0
    currency = pricing.get("currency") if pricing else None

    if not pricing or calls_with_usage == 0:
        return {"amount": None, "currency": currency, "status": "unknown"}

    input_rate = pricing.get("input_per_mtok")
    output_rate = pricing.get("output_per_mtok")
    if input_rate is None or output_rate is None:
        return {"amount": None, "currency": currency, "status": "unknown"}
    cached_rate = pricing.get("cached_input_per_mtok")
    if cached_rate is None:
        cached_rate = input_rate

    prompt = summary.get("prompt_tokens", 0) or 0
    completion = summary.get("completion_tokens", 0) or 0
    cached = min(summary.get("cached_prompt_tokens", 0) or 0, prompt)
    uncached = max(prompt - cached, 0)

    amount = (uncached * input_rate + cached * cached_rate
             + completion * output_rate) / 1_000_000
    status = "partial" if calls_with_usage < calls else "complete"
    return {
        "amount": round(amount, 6),
        "currency": currency,
        "status": status,
        "prompt_tokens": prompt,
        "cached_prompt_tokens": cached,
        "completion_tokens": completion,
    }


def _merge_summaries(items: list[dict]) -> dict[str, Any]:
    """把多份 summarize_calls() 形状的汇总(如每个对话各一份)再合并成一份。"""
    merged = {key: 0 for key in _SUMMARY_KEYS}
    model_ids: set[str] = set()
    for item in items:
        for key in _SUMMARY_KEYS:
            merged[key] += item.get(key, 0) or 0
        model_ids.update(item.get("model_ids") or [])
    merged["model_ids"] = sorted(model_ids)
    return merged


def _read_usage_summary(trace_path: Path) -> dict[str, Any] | None:
    """读一条 trace 的 dialogue_end.usage_summary({"sut":..., "simulator":...})。

    不是对话 trace(如 planner_events.jsonl,没有 dialogue_start)返回 None。
    """
    try:
        start, _messages, end = load_trace(trace_path)
    except (OSError, json.JSONDecodeError, KeyError):
        return None
    if not start:
        return None
    return end.get("usage_summary") or {}


def summarize_run_cost(run_dir: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """汇总一个 run 目录(traces/<run_id>/)下所有 trace + result 的用量与花费。

    cfg: {"sut": {..., "pricing": {...}}, "simulator": {...}, "judge": {...}}
    形状 —— manifest.json 里的 models 段,或原始 models.yaml,两者兼容。
    """
    run_dir = Path(run_dir)
    trace_files = []
    usage_summaries = []
    for path in sorted(run_dir.glob("*.jsonl")):
        usage_summary = _read_usage_summary(path)
        if usage_summary is not None:
            trace_files.append(path)
            usage_summaries.append(usage_summary)
    result_files = sorted(run_dir.glob("*.result.json"))

    per_role_items: dict[str, list[dict]] = {"sut": [], "simulator": [], "judge": []}
    missing = {"sut": 0, "simulator": 0, "judge": 0}

    # 缺用量的对话也并进汇总(calls > calls_with_usage 会让状态变 partial)。
    for usage_summary in usage_summaries:
        for role in ("sut", "simulator"):
            role_summary = usage_summary.get(role)
            if role_summary:
                per_role_items[role].append(role_summary)
            if not (role_summary and role_summary.get("calls_with_usage")):
                missing[role] += 1

    for result_file in result_files:
        try:
            data = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            missing["judge"] += 1
            continue
        judge_usage = data.get("judge_usage")
        if judge_usage:
            per_role_items["judge"].append(judge_usage)
        if not (judge_usage and judge_usage.get("calls_with_usage")):
            missing["judge"] += 1

    dialogue_count = len(trace_files)
    case_count = len(result_files)
    role_dialogue_count = {"sut": dialogue_count, "simulator": dialogue_count,
                           "judge": case_count}

    roles: dict[str, Any] = {}
    total_cost_by_currency: dict[str, float] = {}
    for role in ("sut", "simulator", "judge"):
        merged = _merge_summaries(per_role_items[role])
        # 平均值只除以有已知用量的对话数,否则会被缺用量的对话摊低。
        n = (role_dialogue_count[role] - missing[role]) or 1
        per_dialogue_average = {
            "prompt_tokens": merged["prompt_tokens"] / n,
            "completion_tokens": merged["completion_tokens"] / n,
            "total_tokens": merged["total_tokens"] / n,
        }
        pricing = (cfg.get(role) or {}).get("pricing")
        cost = usage_cost(merged, pricing)
        if cost["status"] == "complete" and missing[role]:
            # 旧 trace 没有 usage_summary、或某对话整段无用量:金额只覆盖一部分。
            cost["status"] = "partial"
        if cost["amount"] is not None:
            currency = cost["currency"] or "?"
            total_cost_by_currency[currency] = (
                total_cost_by_currency.get(currency, 0.0) + cost["amount"])
        roles[role] = {
            "usage": merged,
            "model_ids": merged["model_ids"],
            "dialogue_count": role_dialogue_count[role],
            "dialogues_missing_usage": missing[role],
            "per_dialogue_average": per_dialogue_average,
            "cost": cost,
        }

    return {
        "run_dir": str(run_dir),
        "dialogue_count": dialogue_count,
        "case_count": case_count,
        "roles": roles,
        "total_cost_by_currency": total_cost_by_currency,
    }
