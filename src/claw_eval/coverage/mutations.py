"""故障注入变体生成(论文计划 §3.3 D 缩减后的两类:I1 证据移除 + I0a 原样重复)。

§3.2 D 的信息隔离原则同样适用于变体产物本身:变体只删轮次、不改写、不重
编号、不复用被删 id;删除操作与来源全部记入 ``mutations.jsonl``,供 §3.2 B
的人工核验按此审计。I0a(原样重跑、绕缓存)不需要本模块生成新 trace —— 调
用方直接对同一份原始 trace 文件重复调用 :class:`NodeLabeler`(带
``cache_dir=None`` 或旁路缓存)即可,故这里只提供 I1 与配套的 ``pick_targets``
/ ``residual_screen`` 工具。

残余证据筛(``residual_screen``):只是**优先级排序**,决定人工先看哪几条,
从不代替人工判定变体是否有效(§3.2 B「两名标注者……独立检查……残余证据」)。
"""
from __future__ import annotations

import json
from pathlib import Path

from ..models.trace import TraceMessage
from ..runner.trace_io import load_trace

MUTATION_LOG_NAME = "mutations.jsonl"

# 残余证据筛用的停用词二元组(功能词/寒暄,几乎不携带话题信息,过滤掉能降低
# 误报;内容词——尤其是探针话术里的话题词,如"开车""没听清"——留在词表里)。
_STOPWORD_BIGRAMS = frozenset({
    "我在", "你在", "他在", "是不", "不是", "的是", "了一", "一下", "可以",
    "我们", "你们", "这个", "那个", "没有", "还是", "什么", "怎么", "知道",
    "请问", "你好", "谢谢", "好的", "现在", "一点", "有点", "就是", "但是",
    "如果", "因为", "所以", "而且", "并且", "然后", "麻烦", "对了", "那么",
})


def _chinese_chars(text: str) -> str:
    return "".join(ch for ch in text if "一" <= ch <= "鿿")


def _bigrams(chars: str) -> set[str]:
    return {chars[i:i + 2] for i in range(len(chars) - 1)}


def residual_screen(messages: list[TraceMessage], removed_text: str) -> list[int]:
    """标出剩余 user 轮次里,跟被删探针话术共享话题二元组的 turn 号。

    做法:取被删文本的中文字符二元组集合,减去停用词二元组;剩余轮次(仅
    user 角色 —— 证据角色与探针本身相同)里,凡文本二元组与之有交集的
    (≥1 个),记入结果。只用于优先排人工核验顺序,从不据此判定有效性。
    """
    keywords = _bigrams(_chinese_chars(removed_text)) - _STOPWORD_BIGRAMS
    if not keywords:
        return []
    flagged: list[int] = []
    for m in messages:
        if m.role != "user":
            continue
        turn_bigrams = _bigrams(_chinese_chars(m.text))
        if keywords & turn_bigrams:
            flagged.append(m.turn)
    return sorted(flagged)


def _append_log(out_dir: str | Path, entry: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / MUTATION_LOG_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def make_i1_variant(trace_path: str | Path, out_dir: str | Path,
                    target_def_id: str, probe_id: str) -> Path | None:
    """I1 证据移除:删探针轮 + 紧随其后的客服回复轮,写一份新 trace。

    从不修改原始文件;从不重编号(其余轮次的 turn 号原样保留,被删 turn 号
    不给任何新轮次复用)。探针轮不存在时返回 ``None``(不适用,记入日志但
    不产出变体文件)。
    """
    trace_path = Path(trace_path)
    start, messages, end = load_trace(trace_path)
    source_trace_id = start.get("trace_id") or trace_path.stem

    probe_idx = next(
        (i for i, m in enumerate(messages)
         if m.is_probe and m.probe_id == probe_id),
        None,
    )
    if probe_idx is None:
        _append_log(out_dir, {
            "type": "I1", "applicable": False, "reason": "probe_absent",
            "source_trace_id": source_trace_id, "source_path": str(trace_path),
            "target_def_id": target_def_id, "probe_id": probe_id,
            "removed_turns": None, "variant_path": None,
        })
        return None

    removed_turns = [messages[probe_idx].turn]
    next_idx = probe_idx + 1
    if next_idx < len(messages) and messages[next_idx].role == "assistant":
        removed_turns.append(messages[next_idx].turn)
    removed_set = set(removed_turns)

    remaining = [m for m in messages if m.turn not in removed_set]

    new_trace_id = f"{source_trace_id}-I1-{target_def_id}"
    new_start = dict(start)
    new_start["trace_id"] = new_trace_id
    new_start["mutation"] = {
        "type": "I1",
        "source_trace_id": source_trace_id,
        "source_path": str(trace_path),
        "target_def_id": target_def_id,
        "probe_id": probe_id,
        "removed_turns": removed_turns,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variant_path = out_dir / f"{new_trace_id}.jsonl"
    with open(variant_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(new_start, ensure_ascii=False) + "\n")
        for m in remaining:
            turn_event = {
                "event": "turn", "turn": m.turn, "role": m.role, "text": m.text,
                "state": m.state, "is_probe": m.is_probe, "probe_id": m.probe_id,
            }
            f.write(json.dumps(turn_event, ensure_ascii=False) + "\n")
        if end:
            f.write(json.dumps(end, ensure_ascii=False) + "\n")

    _append_log(out_dir, {
        "type": "I1", "applicable": True, "reason": None,
        "source_trace_id": source_trace_id, "source_path": str(trace_path),
        "target_def_id": target_def_id, "probe_id": probe_id,
        "removed_turns": removed_turns, "variant_path": str(variant_path),
    })
    return variant_path


def pick_targets(defs, trace_path: str | Path,
                 probe_map: dict[str, str]) -> list[tuple[str, str]]:
    """§3.2 B:每通检验对话每类(此处即 I1)最多 1 个变体。

    ``probe_map`` 把探针 id 映射到它能当正例真值的 opportunity 节点 id(由
    调用方传入,见 node_defs.yaml 里 ``NodeDefinition.probes``)。在这通
    trace 里出现过、且映射到某个已冻结节点 id 的探针,都是候选;按冻结的
    node_id 排序取第一个 —— 不按模型输出挑案例。返回空列表表示无适用节点。
    """
    def_ids = {node.id for node in defs.nodes}
    _, messages, _ = load_trace(trace_path)

    candidates: dict[str, str] = {}
    for m in messages:
        if not m.is_probe or not m.probe_id:
            continue
        def_id = probe_map.get(m.probe_id)
        if def_id is None or def_id not in def_ids:
            continue
        candidates.setdefault(def_id, m.probe_id)

    if not candidates:
        return []
    chosen_def_id = sorted(candidates)[0]
    return [(chosen_def_id, candidates[chosen_def_id])]
