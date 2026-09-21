"""LLM 用量记录 —— 对话双方与评委共用的「单次调用信息」与「按角色汇总」。

设计:runner.llm_client.chat_with_usage 返回 ChatResult;调用方(SUTAdapter /
UserSimulator / LLMJudge)各自转成一个小 dict(call_info)存起来 —— dialogue_loop
落进 trace 的 turn.llm_call;评委调用由 execution.runtime.grade_trace 按 case 收集。两处都要把
多次调用按角色汇总(dialogue_end.usage_summary / GradingResult.judge_usage),
汇总逻辑只写一遍,由 summarize_calls 提供;experiment/cost.py 的
usage_cost() 直接吃它的输出。
"""
from __future__ import annotations

from typing import Any

_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens",
              "reasoning_tokens", "cached_prompt_tokens")


def call_info(result: Any) -> dict[str, Any]:
    """把 ChatResult(或等价对象/属性:text/usage/model_id/attempts/latency_ms)

    转成落 trace / RubricScore 用的小 dict。
    """
    return {
        "usage": result.usage,
        "model_id": result.model_id,
        "attempts": result.attempts,
        "latency_ms": result.latency_ms,
    }


def summarize_calls(calls: list[dict | None]) -> dict:
    """把一串 call_info(可能含 None,即「这轮没调用 LLM」)汇总成按角色的用量统计。

    calls_with_usage < calls 说明部分调用的用量未知(usage 缺失或调用失败),
    token 合计只覆盖已知部分,不臆造。

    cache_hit=True 的调用(#3 评委缓存命中,没花钱)不计入 calls /
    calls_with_usage,单独计进 cache_hits;它们本来 usage=None、attempts=0,
    所以 token/attempts 合计不受影响,model_ids 仍把它们算进去(汇报「用了
    哪些模型」不该因为这次命中缓存就漏掉)。
    """
    present = [c for c in calls if c is not None]
    billed = [c for c in present if not c.get("cache_hit")]
    with_usage = [c for c in billed if c.get("usage")]
    summary: dict[str, Any] = {
        "calls": len(billed),
        "calls_with_usage": len(with_usage),
        "cache_hits": sum(1 for c in present if c.get("cache_hit")),
        "attempts": sum(c.get("attempts", 0) or 0 for c in present),
        "model_ids": sorted({c["model_id"] for c in present if c.get("model_id")}),
    }
    for key in _USAGE_KEYS:
        summary[key] = sum(c["usage"].get(key, 0) or 0 for c in with_usage)
    return summary
