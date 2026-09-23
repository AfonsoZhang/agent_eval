"""对一个已跑完的 run 事后做节点标注(#5),并用标注重算每通的覆盖(#6)。

事后标注而不是跑批时顺手标:改节点定义后可以只重标、不重跑对话。
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import yaml

from ..models.trace import GradingResult
from ..runner.trace_io import load_trace
from .extractor import extract_case_coverage
from .io import save_case_coverage
from .node_labeler import (
    NodeDefinitions, NodeLabeler, load_node_labels, save_node_labels,
)


def declared_nodes_by_persona(task_dir: str | Path) -> dict[str, list[str]]:
    """剧本 id → covers_flow_nodes(只读 yaml,不合成运行时 persona)。"""
    out = {}
    for path in sorted((Path(task_dir) / "personas").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        out[data.get("id", path.stem)] = list(data.get("covers_flow_nodes") or [])
    return out


def dialogue_traces(run_dir: str | Path, task_id: str | None = None) -> list[Path]:
    traces = []
    for path in sorted(Path(run_dir).glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            first = json.loads(f.readline() or "{}")
        if first.get("event") != "dialogue_start":
            continue
        if task_id and first.get("task_id") != task_id:
            continue
        traces.append(path)
    return traces


def label_run(run_dir: str | Path, task_dir: str | Path, defs: NodeDefinitions,
              labeler: NodeLabeler, *, repo_root: str | Path,
              force: bool = False, slot: str = "primary",
              log: Callable[[str], None] | None = None) -> dict:
    """逐通标注;已有且 defs 哈希一致的标注默认跳过(`force` 重标)。

    ``slot="secondary"`` 是 §3.3 C 的第二模型分流标注:写 `.nodes.secondary.json`,
    不重算覆盖(覆盖只认主标注器)。
    """
    if slot not in ("primary", "secondary"):
        raise ValueError(f"未知 slot: {slot}")
    from ..models.flow import load_flow
    from ..models.persona import load_persona
    from ..models.rubric import load_rubrics

    task_dir, repo_root = Path(task_dir), Path(repo_root)
    flow = load_flow(task_dir / "flow.yaml")
    rubrics_path = task_dir / "rubrics.yaml"
    triggers = ({r.id for r in load_rubrics(rubrics_path) if r.trigger is not None}
                if rubrics_path.exists() else set())
    stats = {"labelled": 0, "skipped": 0, "parse_failed": 0,
             "coverage_rewritten": 0, "unknown_labels": 0}
    for trace in dialogue_traces(run_dir, defs.task_id):
        out_path = labels_path(trace, slot)
        start, messages, _ = load_trace(trace)
        if out_path.exists() and not force:
            existing = load_node_labels(out_path)
            if existing.defs_sha256 == defs.sha256():
                stats["skipped"] += 1
                labels = existing
            else:
                labels = None
        else:
            labels = None
        if labels is None:
            labels = labeler.label(defs, messages,
                                   trace_id=str(start.get("trace_id", "")))
            save_node_labels(labels, out_path)
            stats["labelled"] += 1
            stats["parse_failed"] += int(not labels.parse_ok)
        stats["unknown_labels"] += sum(1 for l in labels.labels
                                       if l.status == "unknown")

        result_path = trace.with_suffix(".result.json")
        if slot == "primary" and result_path.exists():
            result = GradingResult.model_validate_json(
                result_path.read_text(encoding="utf-8"))
            persona = None
            persona_file = task_dir / "personas" / f"{start.get('persona_id')}.yaml"
            if persona_file.exists():
                persona = load_persona(
                    persona_file, personalities_dir=repo_root / "personalities",
                    noise_file=repo_root / "configs" / "noise_profiles.yaml")
            coverage = extract_case_coverage(
                start, messages, result, persona, trigger_rubric_ids=triggers,
                flow=flow, node_defs=defs, node_labels=labels)
            save_case_coverage(coverage, trace.with_suffix(".coverage.json"))
            stats["coverage_rewritten"] += 1
        if log:
            log(f"  {trace.name}: " + ", ".join(
                f"{l.id}={l.status}" for l in labels.labels if l.status != "false"))
    return stats


def labels_path(trace: str | Path, slot: str = "primary") -> Path:
    trace = Path(trace)
    return trace.with_suffix(".nodes.json" if slot == "primary"
                             else f".nodes.{slot}.json")
