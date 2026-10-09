"""LiteLLM 封装 —— 统一各家模型接口 + 指数退避重试。

支持 OpenAI 兼容的第三方网关(DeepSeek / MiMo 等):
通过 configure() 设置 base_url 与 api_key,chat() 会自动以 openai/<model> 路由。

chat_with_usage() 是底层实现,除文本外还带回 token 用量 / 实际路由到的
model id / 重试次数 / 耗时,供 trace / grading / cost 记录用;chat() 是
它的薄包装,只取 .text,签名与行为都不变 —— 很多调用方 / 单测直接
monkeypatch `llm_client.chat`,不能动它的返回类型。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

_DEFAULT_API_BASE: str | None = None
_DEFAULT_API_KEY: str | None = None


@dataclass
class ChatResult:
    """一次 chat_with_usage 调用的完整结果。"""

    text: str
    usage: dict | None
    model_id: str | None
    attempts: int
    latency_ms: int
    tool_calls: list[dict] = field(default_factory=list)


def configure(api_base: str | None = None, api_key: str | None = None) -> None:
    """设置全局默认的 OpenAI 兼容网关地址与密钥(所有角色共用)。"""
    global _DEFAULT_API_BASE, _DEFAULT_API_KEY
    _DEFAULT_API_BASE = api_base
    _DEFAULT_API_KEY = api_key


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """兼容 usage 字段是 object(litellm Usage)还是 dict(部分网关直出 JSON)。"""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalize_usage(resp: Any) -> dict | None:
    """把 litellm 响应里的 usage 归一化成固定 key 的小 dict。

    缺 usage(网关没返回)时返回 None,不臆造 0 —— 0 和「未知」语义不同。
    reasoning_tokens / cached_prompt_tokens 只在能拿到时才写入。
    """
    usage_obj = _get(resp, "usage")
    if usage_obj is None:
        return None

    prompt_tokens = _get(usage_obj, "prompt_tokens")
    completion_tokens = _get(usage_obj, "completion_tokens")
    total_tokens = _get(usage_obj, "total_tokens")
    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None

    prompt_tokens = prompt_tokens or 0
    completion_tokens = completion_tokens or 0
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (total_tokens if total_tokens is not None
                         else prompt_tokens + completion_tokens),
    }

    completion_details = _get(usage_obj, "completion_tokens_details")
    reasoning_tokens = _get(completion_details, "reasoning_tokens")
    if reasoning_tokens is not None:
        usage["reasoning_tokens"] = reasoning_tokens

    prompt_details = _get(usage_obj, "prompt_tokens_details")
    cached = _get(prompt_details, "cached_tokens")
    if cached is None:
        # DeepSeek 网关不走 OpenAI 的 prompt_tokens_details,而是顶层字段。
        cached = _get(usage_obj, "prompt_cache_hit_tokens")
    if cached is not None:
        usage["cached_prompt_tokens"] = cached

    return usage


def chat_with_usage(model: str, messages: list[dict], temperature: float = 0.7,
                    max_retries: int = 4, max_tokens: int = 4096,
                    api_base: str | None = None, api_key: str | None = None,
                    reasoning_effort: str | None = None,
                    **kwargs) -> ChatResult:
    """调用对话模型,返回文本 + 用量 + 路由信息。失败时指数退避重试。

    reasoning_effort: low/medium/high —— 推理模型用,显式设置可大幅加快。
    litellm 在函数内惰性导入。

    attempts 统计本次调用总共发起了几次 completion(含失败重试);失败
    尝试的用量本身无从得知,不计入 usage。
    """
    import litellm  # noqa: PLC0415

    api_base = api_base or _DEFAULT_API_BASE
    api_key = api_key or _DEFAULT_API_KEY

    call_model = model
    extra: dict = {}
    if api_base:
        extra["api_base"] = api_base
        extra["api_key"] = api_key
        # OpenAI 兼容网关:litellm 需要 openai/ 前缀来路由
        if "/" not in model:
            call_model = f"openai/{model}"
    if reasoning_effort:
        extra.setdefault("extra_body", {})["reasoning_effort"] = reasoning_effort

    last_err: Exception | None = None
    for attempt in range(max_retries):
        start = time.monotonic()
        try:
            resp = litellm.completion(
                model=call_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **extra,
                **kwargs,
            )
            latency_ms = int((time.monotonic() - start) * 1000)
            msg = _get(_get(resp, "choices")[0], "message")
            tool_calls = []
            for call in _get(msg, "tool_calls", []) or []:
                function = _get(call, "function")
                tool_calls.append({
                    "id": _get(call, "id"),
                    "type": _get(call, "type", "function"),
                    "function": {"name": _get(function, "name"),
                                 "arguments": _get(function, "arguments")},
                })
            text = _get(msg, "content") or ""
            if not text and not tool_calls:
                text = _get(msg, "reasoning_content", "") or ""
            text = re.sub(r"<think>[\s\S]*?</think>", "", text)
            return ChatResult(
                text=text.strip(),
                usage=_normalize_usage(resp),
                model_id=_get(resp, "model"),
                attempts=attempt + 1,
                latency_ms=latency_ms,
                tool_calls=tool_calls,
            )
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt == max_retries - 1:
                break
            time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM 调用失败({model}): {last_err}")


def chat(model: str, messages: list[dict], temperature: float = 0.7,
         max_retries: int = 4, max_tokens: int = 4096,
         api_base: str | None = None, api_key: str | None = None,
         reasoning_effort: str | None = None,
         **kwargs) -> str:
    """调用对话模型,返回文本内容。失败时指数退避重试。

    薄包装 —— 保持原签名/返回类型不变,内部转发到 chat_with_usage。
    """
    return chat_with_usage(
        model, messages, temperature, max_retries, max_tokens,
        api_base, api_key, reasoning_effort, **kwargs,
    ).text
