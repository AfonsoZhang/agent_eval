"""#5 节点标注器:对话结束后逐节点判「机会/动作是否发生」,不看 SUT 答得对不对。

口径见论文计划 §3.2 A:
- 节点定义(`tasks/<t>/node_defs.yaml`)由人工指定类型:`opportunity`(测试机会/
  触发发生)或 `action`(流程动作发生),各带语义谓词、角色、前置条件、可接受证据。
  遵守与否(compliance)不归标注器管。
- **信息隔离**:标注器只收冻结的节点定义 + 带角色与稳定 turn_id 的完整轨迹。
  剧本 `covers_flow_nodes`、persona 目标、模拟器 state、探针标记、已有 score /
  triggered 一律不进 prompt(`render_transcript` 只读 turn/role/text)。
- 每条标签必须给可核对的证据轮;判 true 而证据轮不存在或角色不符 → 降为
  unknown 并记原因,不用默认成功补齐。模型漏掉的节点也记 unknown。

产物 `<trace>.nodes.json`(见 `NodeLabelSet`),由 `extract_case_coverage` 读入,
替代「得分 > 0 反推节点」(#6)。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from ..models.trace import TraceMessage
from ..runner import llm_client
from ..usage import call_info

_CACHE_VERSION = 1
PROMPT_VERSION = "node-labeler-v1"

NodeKind = Literal["opportunity", "action"]
LabelStatus = Literal["true", "false", "unknown"]
Role = Literal["user", "assistant"]

ROLE_NAMES = {"user": "用户", "assistant": "客服"}


class NodeDefinition(BaseModel):
    """一个可独立判定的节点谓词。一个 flow 节点可拆成机会 + 动作两条。"""

    id: str
    flow_node: str                  # 对应 flow.yaml 节点 id(声明集合按它比较)
    kind: NodeKind
    role: Role                      # 证据必须出自哪一方
    predicate: str                  # 语义谓词:什么情况下算发生
    preconditions: str = ""         # 必要前置条件(不满足则 false)
    evidence: str = ""              # 可接受证据举例 / 不算证据的反例
    rubric: str | None = None       # 映射到的 rubric(RQ2 分母用)
    # §3.3 A:能当本机会节点正例真值的探针 id(只对 opportunity 有意义)。
    # 标注器 prompt 不含此字段(render_definitions 不渲染)。
    probes: list[str] = Field(default_factory=list)


class NodeDefinitions(BaseModel):
    task_id: str
    status: Literal["draft", "frozen"] = "draft"
    # §3.3 A:人工确认过各探针话术确实满足对应机会谓词后置 true。
    probes_confirmed: bool = False
    nodes: list[NodeDefinition] = Field(default_factory=list)

    def sha256(self) -> str:
        """内容哈希;不含 status / probes_confirmed —— 原样冻结或确认不让已有标注失效。"""
        blob = json.dumps(self.model_dump(exclude={"status", "probes_confirmed"}),
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class NodeLabel(BaseModel):
    id: str
    status: LabelStatus
    evidence_turns: list[int] = Field(default_factory=list)
    rationale: str = ""
    # 校验层改写/补齐的原因:missing / invalid_evidence / bad_status
    issue: str | None = None


class NodeLabelSet(BaseModel):
    """单通对话的标注结果。"""

    trace_id: str = ""
    task_id: str = ""
    defs_sha256: str = ""
    defs_status: str = "draft"
    prompt_version: str = PROMPT_VERSION
    model: str = ""
    labels: list[NodeLabel] = Field(default_factory=list)
    extra_ids: list[str] = Field(default_factory=list)   # 模型输出了定义外的 id
    parse_ok: bool = True
    llm_call: dict | None = None

    def by_id(self) -> dict[str, NodeLabel]:
        return {label.id: label for label in self.labels}


def validate_label_version(labels: NodeLabelSet, defs: NodeDefinitions) -> None:
    """核对与 QC 只能消费当前任务、当前定义版本的标注。"""
    if labels.task_id != defs.task_id or labels.defs_sha256 != defs.sha256():
        raise ValueError(f"{labels.trace_id or '节点标注'}: 标注任务或 node_defs 版本"
                         "不匹配;先按当前定义重新运行 label-nodes / qc-label")


def load_node_definitions(path: str | Path) -> NodeDefinitions | None:
    path = Path(path)
    if not path.exists():
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    defs = NodeDefinitions.model_validate(data)
    ids = [node.id for node in defs.nodes]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"node_defs 里 id 重复: {duplicates}")
    return defs


def render_transcript(messages: list[TraceMessage]) -> str:
    """只输出 turn / 角色 / 文本 —— state、is_probe、probe_id 故意不带。"""
    return "\n".join(
        f"[turn {m.turn}][{ROLE_NAMES[m.role]}] {m.text}" for m in messages)


def render_definitions(defs: NodeDefinitions) -> str:
    lines = []
    for node in defs.nodes:
        lines.append(f"- id: {node.id}")
        lines.append(f"  类型: {'机会(是否出现了这个测试情境)' if node.kind == 'opportunity' else '动作(这个流程动作是否实际发生)'}")
        lines.append(f"  证据角色: {ROLE_NAMES[node.role]}")
        lines.append(f"  谓词: {node.predicate.strip()}")
        if node.preconditions:
            lines.append(f"  前置条件: {node.preconditions.strip()}")
        if node.evidence:
            lines.append(f"  证据说明: {node.evidence.strip()}")
    return "\n".join(lines)


_SYSTEM = """\
你是对话流程标注员。给你一组节点定义和一段客服外呼通话记录,逐个判断每个节点
在这通对话里**是否发生**。只判发生与否,不评价客服做得好不好、对不对。

规则:
- "true":对话中有满足谓词(且满足前置条件)的轮次;evidence_turns 列出这些轮号,
  且证据轮必须出自定义要求的角色。
- "false":对话里没有满足谓词的轮次。
- "unknown":记录不足以判断(如被截断、指代不明)。不要猜。
- 引用、否定、假设、过去时的提及不等于当前发生;一方提到某事不代表另一方做了动作。

只输出一个 JSON 对象:
{"labels": [{"id": "<节点id>", "status": "true|false|unknown",
             "evidence_turns": [<轮号>...], "rationale": "<一句话>"}]}
每个节点 id 恰好出现一次。不要输出 JSON 以外的内容。
"""

_USER = """\
## 节点定义
{definitions}
{declared}
## 通话记录(每行前缀为轮号与角色)
{transcript}
"""

# §3.2 C 声明依赖对照专用:主链从不传 declared_hint。真实声明与错误声明共用
# 同一段落位置与措辞,只换节点列表。
_DECLARED = """
## 剧本声明(诊断条件)
本通对话所用测试剧本声称会覆盖以下流程节点:{nodes}
"""


def build_messages(defs: NodeDefinitions, messages: list[TraceMessage],
                   declared_hint: list[str] | None = None) -> list[dict]:
    declared = ("" if declared_hint is None else
                _DECLARED.format(nodes="、".join(declared_hint) or "(无)"))
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": _USER.format(
            definitions=render_definitions(defs), declared=declared,
            transcript=render_transcript(messages))},
    ]


def validate_labels(raw_labels: object, defs: NodeDefinitions,
                    messages: list[TraceMessage]) -> tuple[list[NodeLabel], list[str]]:
    """把模型输出收敛成「每个定义恰好一条」且证据可核对的标签。"""
    roles_by_turn = {m.turn: m.role for m in messages}
    wanted = {node.id: node for node in defs.nodes}
    got: dict[str, dict] = {}
    extra: list[str] = []
    if isinstance(raw_labels, list):
        for item in raw_labels:
            if not isinstance(item, dict):
                continue
            node_id = str(item.get("id", ""))
            if node_id not in wanted:
                if node_id:
                    extra.append(node_id)
                continue
            got.setdefault(node_id, item)   # 重复出现只认第一条

    labels: list[NodeLabel] = []
    for node in defs.nodes:
        item = got.get(node.id)
        if item is None:
            labels.append(NodeLabel(id=node.id, status="unknown", issue="missing"))
            continue
        status = str(item.get("status", "")).lower()
        turns = []
        for value in item.get("evidence_turns") or []:
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and int(value) == value:
                turns.append(int(value))
        rationale = str(item.get("rationale", ""))
        if status not in ("true", "false", "unknown"):
            labels.append(NodeLabel(id=node.id, status="unknown",
                                    evidence_turns=sorted(set(turns)),
                                    rationale=rationale, issue="bad_status"))
            continue
        valid = sorted({t for t in turns if roles_by_turn.get(t) == node.role})
        if status == "true" and not valid:
            labels.append(NodeLabel(id=node.id, status="unknown",
                                    evidence_turns=sorted(set(turns)),
                                    rationale=rationale, issue="invalid_evidence"))
            continue
        labels.append(NodeLabel(
            id=node.id, status=status,
            evidence_turns=valid if status == "true" else sorted(set(turns)),
            rationale=rationale))
    return labels, sorted(set(extra))


class NodeLabeler:
    """评委家族模型当标注器;温度 0,缓存键同 LLMJudge 的做法(不含 api_key)。"""

    def __init__(self, model: str, temperature: float = 0.0,
                 reasoning_effort: str | None = None,
                 api_base: str | None = None, api_key: str | None = None,
                 cache_dir: str | Path | None = None):
        self.model = model
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.api_base = api_base
        self.api_key = api_key
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def label(self, defs: NodeDefinitions, messages: list[TraceMessage],
              trace_id: str = "",
              declared_hint: list[str] | None = None) -> NodeLabelSet:
        """``declared_hint`` 仅供 §3.2 C 诊断;主链不传(信息隔离)。"""
        prompt = build_messages(defs, messages, declared_hint)
        key = self._cache_key(prompt) if self.cache_dir else None
        raw_text: str | None = None
        info: dict | None = None
        if key:
            raw_text, model_id = self._cache_read(key)
            if raw_text is not None:
                info = {"usage": None, "model_id": model_id, "attempts": 0,
                        "latency_ms": 0, "cache_hit": True}
        if raw_text is None:
            result = llm_client.chat_with_usage(
                self.model, prompt, self.temperature,
                reasoning_effort=self.reasoning_effort,
                api_base=self.api_base, api_key=self.api_key)
            raw_text = result.text
            info = call_info(result)
            info["cache_hit"] = False
            parsed_ok = _parse(raw_text) is not None
            if key and parsed_ok:
                self._cache_write(key, result)

        payload = _parse(raw_text)
        labels, extra = validate_labels(
            payload.get("labels") if payload else None, defs, messages)
        return NodeLabelSet(
            trace_id=trace_id, task_id=defs.task_id,
            defs_sha256=defs.sha256(), defs_status=defs.status,
            model=self.model, labels=labels, extra_ids=extra,
            parse_ok=payload is not None, llm_call=info)

    # ------------------------------------------------------------ 缓存 --

    def _cache_key(self, messages: list[dict]) -> str:
        payload = {
            "version": _CACHE_VERSION, "kind": "node_labeler",
            "model": self.model, "api_base": self.api_base,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort, "messages": messages,
        }
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_read(self, key: str) -> tuple[str | None, str | None]:
        try:
            data = json.loads(self._cache_path(key).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None, None
        raw = data.get("raw")
        if not isinstance(raw, str) or _parse(raw) is None:
            return None, None
        return raw, data.get("model")

    def _cache_write(self, key: str, result: llm_client.ChatResult) -> None:
        path = self._cache_path(key)
        payload = {"version": _CACHE_VERSION, "model": result.model_id or self.model,
                   "raw": result.text, "llm_call": call_info(result),
                   "created_at": time.time()}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{key}-",
                                       suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False)
                os.replace(tmp, path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
        except OSError:
            pass


def _parse(raw: str | None) -> dict | None:
    if not raw:
        return None
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("labels"), list):
        return None
    return data


def reached_flow_nodes(labels: NodeLabelSet, defs: NodeDefinitions,
                       kind: NodeKind) -> dict[str, list[int]]:
    """某一类型下判 true 的 flow 节点 → 证据轮。unknown 不算到达。"""
    by_id = labels.by_id()
    reached: dict[str, set[int]] = {}
    for node in defs.nodes:
        if node.kind != kind:
            continue
        label = by_id.get(node.id)
        if label is not None and label.status == "true":
            reached.setdefault(node.flow_node, set()).update(label.evidence_turns)
    return {k: sorted(v) for k, v in sorted(reached.items())}


def save_node_labels(labels: NodeLabelSet, path: str | Path) -> Path:
    from ..experiment.storage import atomic_write_json
    return atomic_write_json(path, labels.model_dump())


def load_node_labels(path: str | Path) -> NodeLabelSet:
    return NodeLabelSet.model_validate_json(Path(path).read_text(encoding="utf-8"))
