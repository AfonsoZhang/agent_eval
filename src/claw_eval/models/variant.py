"""Prompt variants —— 在 TaskDefinition 之上替换 Prompt(不改流程/评分器)。

用于 E4-pilot「裁剪 Prompt 看 rubric 掉分」这类实验:同一个任务目录下放
``variants/<name>.yaml``,内容是一份完整的替换 Prompt(可以只保留任务目标,
去掉 Constraints / Conversation Flow),跑批时用 ``--prompt-variant <name>``
切换,不影响不传该参数时的默认行为。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from .task import TaskDefinition


class PromptVariant(BaseModel):
    """一个任务的 Prompt 变体定义,读自 ``tasks/<id>/variants/<name>.yaml``。"""

    name: str
    description: str = ""
    prompt: str                              # 完整替换 Prompt(可用同 task.yaml 的 {变量})
    variables: dict[str, Any] = Field(default_factory=dict)  # 覆盖/追加 task.yaml 的 variables
    target_rubrics: list[str] = Field(default_factory=list)  # 预期会掉分的 rubric id;可为空


def available_variants(task_dir: str | Path) -> list[str]:
    """列出某任务目录下已有的变体名(无 variants/ 目录则为空列表)。"""
    variants_dir = Path(task_dir) / "variants"
    if not variants_dir.is_dir():
        return []
    return sorted(path.stem for path in variants_dir.glob("*.yaml"))


def load_prompt_variant(task_dir: str | Path, name: str) -> PromptVariant:
    """读 ``tasks/<task_dir>/variants/<name>.yaml``;不存在则报错并列出可选项。"""
    task_dir = Path(task_dir)
    path = task_dir / "variants" / f"{name}.yaml"
    if not path.is_file():
        available = available_variants(task_dir)
        listing = ", ".join(available) if available else "(none)"
        raise ValueError(
            f"unknown prompt variant '{name}' for task at {task_dir}; "
            f"available variants: {listing}"
        )
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return PromptVariant.model_validate(data)


def apply_prompt_variant(task: TaskDefinition, variant: PromptVariant) -> TaskDefinition:
    """返回替换了 Prompt(与合并 variables)的任务副本;从不修改传入的 task。"""
    merged_variables = {**task.variables, **variant.variables}
    return task.model_copy(update={
        "prompt": variant.prompt,
        "variables": merged_variables,
    })
