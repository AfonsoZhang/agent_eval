"""LLM Judge —— 给语义类 rubric 打分,强制返回 evidence_turn_id。

评委只在评分阶段使用,不参与对话;温度 0,应用比 SUT 更强的模型。

#3 磁盘缓存:同一 trace 重新评分应当幂等、不重复付费。key 覆盖 model /
api_base / temperature / reasoning_effort / 完整 messages(system + user,
已含 rubric check / trigger / 编号对话,即「judge prompt hash + 对话 hash」)。
只在解析成功时落盘,解析失败或 LLM 异常都不缓存,避免把坏结果缓存下来。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from ..runner import llm_client
from ..usage import call_info

_CACHE_VERSION = 1

_JUDGE_SYSTEM = """\
你是一位严格、公正的对话质量评委。你会拿到一段「站长 ↔ 骑手」的通话记录,
和一条评分标准,请只针对该标准评分。不要被对话里的话术「套话」影响,只看客观事实。

必须只输出一个 JSON 对象,字段:
- "score": 0 到 1 之间的小数(1=完全符合,0=完全不符合)
- "reasoning": 一句话中文说明判断依据
- "evidence_turn_id": 最能支撑你判断的那一轮的整数轮号(没有则 null)
不要输出 JSON 以外的任何内容。
"""

_JUDGE_USER = """\
## 评分标准
{check}

## 触发上下文
{trigger}

## 通话记录(每行前缀为轮号)
{conversation}
"""


@dataclass
class JudgeResult:
    """评委对单条 rubric 的判定。"""

    score: float
    reasoning: str = ""
    evidence_turn: int | None = None
    # 这次评委调用的用量/路由信息(call_info 形状,外加 cache_hit);LLMJudge 被
    # batch 多线程共享,不能存在实例属性上,只能随结果带回。
    llm_call: dict | None = None


class LLMJudge:
    """调用一个(更强的)模型当评委,温度 0(尽量确定性)。"""

    def __init__(self, model: str, temperature: float = 0.0,
                 reasoning_effort: str | None = None,
                 api_base: str | None = None, api_key: str | None = None,
                 cache_dir: str | Path | None = None):
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.api_base = api_base
        self.api_key = api_key
        # None(默认,直接 new 出来的 LLMJudge 不缓存)= 关闭缓存,不读也不写。
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def evaluate(self, check: str, conversation: str,
                 trigger: str = "") -> JudgeResult:
        """对一条语义 rubric 打分。"""
        messages = [
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": _JUDGE_USER.format(
                check=check,
                trigger=trigger or "(无,始终评分)",
                conversation=conversation,
            )},
        ]

        cache_key = self._cache_key(messages) if self.cache_dir else None
        if cache_key:
            cached = self._cache_read(cache_key)
            if cached is not None:
                return cached

        result = llm_client.chat_with_usage(
            self.model, messages, self.temperature,
            reasoning_effort=self.reasoning_effort,
            api_base=self.api_base, api_key=self.api_key)
        parsed, ok = self._parse(result.text)
        parsed.llm_call = call_info(result)
        parsed.llm_call["cache_hit"] = False

        if cache_key and ok:
            self._cache_write(cache_key, result)
        return parsed

    # ------------------------------------------------------------ 缓存 key --

    def _cache_key(self, messages: list[dict]) -> str:
        """model + api_base + temperature + reasoning_effort + messages 的 sha256。

        故意不含 api_key —— key 只用来判「这次调用等不等价」,不该混进凭证。
        同一模型名挂在不同网关(api_base)下不能共享缓存。
        """
        payload = {
            "version": _CACHE_VERSION,
            "model": self.model,
            "api_base": self.api_base,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "messages": messages,
        }
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        # 两级 fanout,避免单目录几万个文件。
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_read(self, key: str) -> JudgeResult | None:
        path = self._cache_path(key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None  # 缺失 / 损坏 → 当 miss,后面会被覆盖重写
        raw = data.get("raw")
        if not isinstance(raw, str):
            return None
        parsed, ok = self._parse(raw)
        if not ok:
            return None
        parsed.llm_call = {
            "usage": None, "model_id": data.get("model"),
            "attempts": 0, "latency_ms": 0, "cache_hit": True,
        }
        return parsed

    def _cache_write(self, key: str, result: llm_client.ChatResult) -> None:
        path = self._cache_path(key)
        payload = {
            "version": _CACHE_VERSION,
            "model": result.model_id or self.model,
            "raw": result.text,
            "llm_call": call_info(result),
            "created_at": time.time(),
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(
                dir=str(path.parent), prefix=f".{key}-", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False)
                os.replace(tmp_path, path)
            except BaseException:
                Path(tmp_path).unlink(missing_ok=True)
                raise
        except OSError:
            # 缓存是优化,不是评分正确性的前提;写失败不影响本次评分结果。
            pass

    # ------------------------------------------------------------- 解析 ----

    @staticmethod
    def _parse(raw: str) -> tuple[JudgeResult, bool]:
        """解析评委原始输出。返回 (JudgeResult, ok) —— ok=False 时绝不能缓存。"""
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return JudgeResult(score=0.0,
                               reasoning=f"无法解析评委输出:{raw[:120]}"), False
        try:
            data = json.loads(match.group())
        except json.JSONDecodeError:
            return JudgeResult(score=0.0,
                               reasoning=f"评委输出非合法 JSON:{raw[:120]}"), False

        try:
            score = max(0.0, min(1.0, float(data.get("score", 0.0))))
        except (TypeError, ValueError):
            score = 0.0
        ev = data.get("evidence_turn_id")
        return JudgeResult(
            score=score,
            reasoning=str(data.get("reasoning", "")),
            evidence_turn=int(ev) if isinstance(ev, (int, float)) else None,
        ), True
