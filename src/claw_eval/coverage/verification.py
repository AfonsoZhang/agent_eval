"""§3.3 人工核对:探针真值(A)、漏测核对队列(B)、双模型分流 + 抽检(C)、人工结论复用(F)。

- 核对单位是 (对话, 节点定义)。每条声明节点先用「测到了」所依据的那条定义
  (有机会定义用机会,否则用动作;与 ``measured_flow_nodes`` 一致)。
- 队列在看人工结果前一次性生成、固定 seed 落盘,之后不因核对结果重抽。
- 核对界面**盲核**:只给对话原文与节点定义,不给模型结论、不给入队原因,避免
  锚定(§3.3 B 原写「给核对人看标注器结论」,2026-09-24 实现时改为盲核)。
- 人工结论按 (trace_id, def_id, defs_sha256) 存 JSONL,与标注模型无关,换模型直接复用。
"""
from __future__ import annotations

import json
import random
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from ..models.trace import TraceMessage
from .node_labeler import (
    NodeDefinition, NodeDefinitions, NodeLabelSet, ROLE_NAMES, validate_label_version,
)

Verdict = Literal["occurred", "not_occurred", "undeterminable"]
ItemReason = Literal["miss", "disagree", "agree_sample", "mutation_residual"]

MISS_CAP = 120
AGREE_SAMPLE = 60
QUEUE_SEED = 20260920


# ------------------------------------------------------------ A 探针真值 --

def load_probe_texts(task_dir: str | Path) -> dict[str, str]:
    """probe_id → 固定话术。同 id 在不同剧本里话术不同则报错(真值会含糊)。"""
    texts: dict[str, str] = {}
    for path in sorted((Path(task_dir) / "personas").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for probe in data.get("probes") or []:
            pid, text = probe.get("id"), str(probe.get("text", "")).strip()
            if not pid:
                continue
            if pid in texts and texts[pid] != text:
                raise ValueError(f"探针 {pid} 在不同剧本里话术不一致")
            texts[pid] = text
    return texts


def probe_truth(defs: NodeDefinitions, messages: list[TraceMessage],
                probe_texts: dict[str, str]) -> dict[str, list[int]]:
    """机会定义 id → 探针注入轮。只给正例;话术与登记的不一致时不认。"""
    found: dict[str, list[int]] = {}
    for node in defs.nodes:
        if node.kind != "opportunity" or not node.probes:
            continue
        for m in messages:
            if (m.role == "user" and m.is_probe and m.probe_id in node.probes
                    and m.text.strip() == probe_texts.get(m.probe_id, None)):
                found.setdefault(node.id, []).append(m.turn)
    return found


# ------------------------------------------------------------ 数据模型 --

class HumanVerdict(BaseModel):
    trace_id: str
    def_id: str
    defs_sha256: str
    verdict: Verdict
    evidence_turns: list[int] = Field(default_factory=list)
    note: str = ""
    created_at: float = Field(default_factory=time.time)


class VerifyItem(BaseModel):
    item_id: str
    trace_id: str
    trace_path: str
    script_id: str
    def_id: str
    flow_node: str
    reason: ItemReason
    weight: float = 1.0          # 该条代表的总体条数(分层/简单抽样的逆概率)
    primary_status: str = ""
    secondary_status: str = ""


class VerifyQueue(BaseModel):
    task_id: str
    dataset: str
    defs_sha256: str
    seed: int = QUEUE_SEED
    miss_cap: int = MISS_CAP
    agree_sample: int = AGREE_SAMPLE
    created_at: float = Field(default_factory=time.time)
    counts: dict[str, int] = Field(default_factory=dict)
    # 全部分类结果(含未抽中的),汇总阶段据此外推;selected=False 的不进核对
    population: list[dict] = Field(default_factory=list)
    items: list[VerifyItem] = Field(default_factory=list)


def validate_queue_version(queue: VerifyQueue, defs: NodeDefinitions) -> None:
    if queue.task_id != defs.task_id or queue.defs_sha256 != defs.sha256():
        raise ValueError("核对队列的任务或 node_defs 版本不匹配;"
                         "重新冻结定义后运行 verify-queue / qc-build")


@dataclass
class QueueEntry:
    trace_id: str
    trace_path: str
    script_id: str
    declared: list[str]
    primary: NodeLabelSet
    secondary: NodeLabelSet | None
    probe: dict[str, list[int]]


def primary_defs(defs: NodeDefinitions) -> dict[str, NodeDefinition]:
    """flow 节点 → 「测到了」所依据的那条定义。"""
    kinds: dict[str, set[str]] = {}
    for node in defs.nodes:
        kinds.setdefault(node.flow_node, set()).add(node.kind)
    out = {}
    for node in defs.nodes:
        want = "opportunity" if "opportunity" in kinds[node.flow_node] else "action"
        if node.kind == want:
            out.setdefault(node.flow_node, node)
    return out


# ---------------------------------------------------------- B/C 建队列 --

def classify(entries: Iterable[QueueEntry], defs: NodeDefinitions) -> list[dict]:
    by_flow = primary_defs(defs)
    rows = []
    for e in entries:
        validate_label_version(e.primary, defs)
        if e.secondary is not None:
            validate_label_version(e.secondary, defs)
        primary = e.primary.by_id()
        secondary = e.secondary.by_id() if e.secondary else {}
        for flow_node in sorted(set(e.declared)):
            node = by_flow.get(flow_node)
            if node is None:
                continue                         # 无定义:不进分母(见 e4_pilot)
            p = primary.get(node.id)
            p_status = p.status if p else "unknown"
            s = secondary.get(node.id)
            s_status = s.status if s else ""
            if node.id in e.probe:
                klass = "probe"
            elif p_status != "true":
                klass = "miss"
            else:
                if e.secondary is None:
                    raise ValueError(f"{e.trace_id} 缺第二模型标注(§3.3 C),"
                                     "先跑 label-nodes --slot secondary")
                klass = "disagree" if s_status != "true" else "agree"
            rows.append({
                "item_id": f"{e.trace_id}|{node.id}", "trace_id": e.trace_id,
                "trace_path": e.trace_path, "script_id": e.script_id,
                "def_id": node.id, "flow_node": flow_node, "class": klass,
                "primary_status": p_status, "secondary_status": s_status,
            })
    return sorted(rows, key=lambda r: r["item_id"])


def _stratified(rows: list[dict], cap: int, rng: random.Random
                ) -> dict[str, float]:
    """按 flow_node 分层、比例分配(最大余数法)抽 cap 条;返回 item_id → 权重。"""
    if len(rows) <= cap:
        return {r["item_id"]: 1.0 for r in rows}
    strata: dict[str, list[dict]] = {}
    for r in rows:
        strata.setdefault(r["flow_node"], []).append(r)
    total = len(rows)
    quotas = {h: cap * len(v) / total for h, v in strata.items()}
    alloc = {h: int(q) for h, q in quotas.items()}
    remainder = cap - sum(alloc.values())
    for h in sorted(quotas, key=lambda h: (-(quotas[h] - alloc[h]), h))[:remainder]:
        alloc[h] += 1
    chosen = {}
    for h in sorted(strata):
        n = min(alloc[h], len(strata[h]))
        if n == 0:
            continue
        for r in rng.sample(strata[h], n):
            chosen[r["item_id"]] = len(strata[h]) / n
    return chosen


def build_queue(entries: Iterable[QueueEntry], defs: NodeDefinitions, *,
                task_id: str, dataset: str, seed: int = QUEUE_SEED,
                miss_cap: int = MISS_CAP, agree_sample: int = AGREE_SAMPLE
                ) -> VerifyQueue:
    rows = classify(entries, defs)
    rng = random.Random(seed)
    misses = [r for r in rows if r["class"] == "miss"]
    agrees = [r for r in rows if r["class"] == "agree"]
    disagrees = [r for r in rows if r["class"] == "disagree"]

    miss_w = _stratified(misses, miss_cap, rng)
    if len(agrees) <= agree_sample:
        agree_w = {r["item_id"]: 1.0 for r in agrees}
    else:
        agree_w = {r["item_id"]: len(agrees) / agree_sample
                   for r in rng.sample(agrees, agree_sample)}

    items = []
    for r in rows:
        if r["class"] == "miss" and r["item_id"] in miss_w:
            reason, weight = "miss", miss_w[r["item_id"]]
        elif r["class"] == "disagree":
            reason, weight = "disagree", 1.0
        elif r["class"] == "agree" and r["item_id"] in agree_w:
            reason, weight = "agree_sample", agree_w[r["item_id"]]
        else:
            r["selected"] = False
            continue
        r["selected"] = True
        items.append(VerifyItem(
            item_id=r["item_id"], trace_id=r["trace_id"],
            trace_path=r["trace_path"], script_id=r["script_id"],
            def_id=r["def_id"], flow_node=r["flow_node"], reason=reason,
            weight=weight, primary_status=r["primary_status"],
            secondary_status=r["secondary_status"]))
    counts = {
        "probe_resolved": sum(1 for r in rows if r["class"] == "probe"),
        "miss_total": len(misses), "miss_selected": len(miss_w),
        "disagree_total": len(disagrees),
        "agree_total": len(agrees), "agree_selected": len(agree_w),
    }
    return VerifyQueue(task_id=task_id, dataset=dataset,
                       defs_sha256=defs.sha256(), seed=seed, miss_cap=miss_cap,
                       agree_sample=agree_sample, counts=counts,
                       population=rows, items=items)


def save_queue(queue: VerifyQueue, path: str | Path, force: bool = False) -> Path:
    """队列是预登记产物:已存在且未 force 时拒绝覆盖。"""
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"{path} 已存在;核对队列不应在看过结果后重抽")
    from ..experiment.storage import atomic_write_json
    return atomic_write_json(path, queue.model_dump())


def load_queue(path: str | Path) -> VerifyQueue:
    return VerifyQueue.model_validate_json(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------- F 存储 --

class VerdictStore:
    """追加写 JSONL;同一 (trace, def, defs 哈希) 以最后一条为准(允许改判)。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self, defs_sha256: str | None = None) -> dict[tuple[str, str], HumanVerdict]:
        out: dict[tuple[str, str], HumanVerdict] = {}
        if not self.path.exists():
            return out
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            v = HumanVerdict.model_validate_json(line)
            if defs_sha256 and v.defs_sha256 != defs_sha256:
                continue
            out[(v.trace_id, v.def_id)] = v
        return out

    def append(self, verdict: HumanVerdict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(verdict.model_dump(), ensure_ascii=False) + "\n")


def pending_items(queue: VerifyQueue, verdicts: dict[tuple[str, str], HumanVerdict],
                  seed: int | None = None) -> list[VerifyItem]:
    """未核对的条目,按 seed 打乱(不按入队原因分块,避免核对人猜出原因)。"""
    todo = [i for i in queue.items if (i.trace_id, i.def_id) not in verdicts]
    random.Random(queue.seed if seed is None else seed).shuffle(todo)
    return todo


# ------------------------------------------------------------ 盲核展示 --

def render_item(node: NodeDefinition, messages: list[TraceMessage]) -> str:
    lines = [
        "=" * 60,
        f"节点: {node.id}（{'测试情境是否出现' if node.kind == 'opportunity' else '流程动作是否发生'}）",
        f"证据须出自: {ROLE_NAMES[node.role]}",
        f"谓词: {node.predicate.strip()}",
    ]
    if node.preconditions:
        lines.append(f"前置条件: {node.preconditions.strip()}")
    if node.evidence:
        lines.append(f"证据说明: {node.evidence.strip()}")
    lines.append("-" * 60)
    lines += [f"[turn {m.turn}][{ROLE_NAMES[m.role]}] {m.text}" for m in messages]
    lines.append("-" * 60)
    return "\n".join(lines)


def check_evidence(verdict: Verdict, turns: list[int], node: NodeDefinition,
                   messages: list[TraceMessage]) -> str | None:
    """人工判「发生」时证据轮必须存在且角色相符;返回错误信息或 None。"""
    if verdict != "occurred":
        return None
    roles = {m.turn: m.role for m in messages}
    if not turns:
        return "判「发生」需给出证据轮号"
    bad = [t for t in turns if roles.get(t) != node.role]
    if bad:
        return f"轮 {bad} 不存在或不是{ROLE_NAMES[node.role]}说的"
    return None
