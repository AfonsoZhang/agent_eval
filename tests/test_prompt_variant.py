"""Prompt variants (plan #8, E4-pilot minimal slice): loader + batch/manifest wiring."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

import claw_eval.db as db
from claw_eval.coverage import CaseCoverage, save_case_coverage
from claw_eval.execution import BatchRunRequest, execute_batch
from claw_eval.experiment import load_manifest
from claw_eval.models.task import TaskDefinition
from claw_eval.models.trace import DimensionScores, GradingResult
from claw_eval.models.variant import (
    PromptVariant, apply_prompt_variant, load_prompt_variant,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_UPGRADE_DIR = REPO_ROOT / "tasks" / "live_upgrade"


def _write_variant(task_dir: Path, name: str, **data) -> Path:
    variants_dir = task_dir / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)
    path = variants_dir / f"{name}.yaml"
    path.write_text(
        yaml.safe_dump({"name": name, **data}, allow_unicode=True),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def test_load_prompt_variant_happy_path(tmp_path):
    task_dir = tmp_path / "task"
    _write_variant(task_dir, "cropped", description="desc",
                   prompt="hi {who}", variables={"who": "bob"},
                   target_rubrics=["r1"])

    variant = load_prompt_variant(task_dir, "cropped")

    assert variant.name == "cropped"
    assert variant.description == "desc"
    assert variant.prompt == "hi {who}"
    assert variant.variables == {"who": "bob"}
    assert variant.target_rubrics == ["r1"]


def test_load_prompt_variant_unknown_name_lists_available(tmp_path):
    task_dir = tmp_path / "task"
    _write_variant(task_dir, "cropped", prompt="hi")

    with pytest.raises(ValueError) as excinfo:
        load_prompt_variant(task_dir, "missing")

    assert "missing" in str(excinfo.value)
    assert "cropped" in str(excinfo.value)


def test_load_prompt_variant_unknown_name_no_variants_dir(tmp_path):
    task_dir = tmp_path / "task"
    task_dir.mkdir()

    with pytest.raises(ValueError, match=r"\(none\)"):
        load_prompt_variant(task_dir, "anything")


# ---------------------------------------------------------------------------
# apply_prompt_variant
# ---------------------------------------------------------------------------

def test_apply_prompt_variant_does_not_mutate_original():
    task = TaskDefinition(task_id="demo", prompt="original {x}",
                          variables={"x": "1", "y": "2"})
    variant = PromptVariant(name="v", prompt="new {y}", variables={"y": "9"})

    result = apply_prompt_variant(task, variant)

    assert result is not task
    assert result.prompt == "new {y}"
    assert result.variables == {"x": "1", "y": "9"}
    # original task object is untouched
    assert task.prompt == "original {x}"
    assert task.variables == {"x": "1", "y": "2"}


def test_apply_prompt_variant_variables_merge_over_task_variables():
    task = TaskDefinition(task_id="demo", prompt="p", variables={"a": 1, "b": 2})
    variant = PromptVariant(name="v", prompt="p2", variables={"b": 20, "c": 3})

    result = apply_prompt_variant(task, variant)

    assert result.variables == {"a": 1, "b": 20, "c": 3}


def test_apply_prompt_variant_with_no_variables_keeps_task_variables():
    task = TaskDefinition(task_id="demo", prompt="p", variables={"a": 1})
    variant = PromptVariant(name="v", prompt="p2")

    result = apply_prompt_variant(task, variant)

    assert result.variables == {"a": 1}
    assert result.prompt == "p2"


# ---------------------------------------------------------------------------
# tasks/live_upgrade/variants/cropped.yaml
# ---------------------------------------------------------------------------

def test_live_upgrade_cropped_variant_loads_and_strips_flow_and_constraints():
    variant = load_prompt_variant(LIVE_UPGRADE_DIR, "cropped")

    assert variant.name == "cropped"
    assert variant.target_rubrics == []
    # task goal sentence survives
    assert "课程发布页面将新增" in variant.prompt
    # opening line survives (needed so the outbound call can start)
    assert "您好，请问您是贵培训机构/校区的负责人吗" in variant.prompt
    # constraints + conversation flow are gone
    assert "Constraints" not in variant.prompt
    assert "Step 1" not in variant.prompt
    assert "每次回复不超过" not in variant.prompt


# ---------------------------------------------------------------------------
# batch / manifest wiring
# ---------------------------------------------------------------------------

def _write_project(root: Path) -> Path:
    task = root / "tasks" / "demo"
    (task / "personas").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "configs" / "models.yaml").write_text(yaml.safe_dump({
        "sut": {"model": "stub-sut"},
        "simulator": {"model": "stub-simulator"},
        "judge": {"model": "stub-judge"},
        "concurrency": 2,
    }), encoding="utf-8")
    (task / "task.yaml").write_text(yaml.safe_dump({
        "task_id": "demo", "prompt": "full prompt {x}",
        "variables": {"x": "orig"}, "max_rounds": 2,
    }), encoding="utf-8")
    (task / "rubrics.yaml").write_text("rubrics: []\n", encoding="utf-8")
    (task / "flow.yaml").write_text(yaml.safe_dump({
        "nodes": [{"id": "n1", "label": "N1"}], "edges": [],
    }), encoding="utf-8")
    (task / "sampling.yaml").write_text(yaml.safe_dump({
        "weights": {"a": 1},
    }), encoding="utf-8")
    (task / "personas" / "a.yaml").write_text(yaml.safe_dump({
        "id": "a", "scenario": "stub", "covers_flow_nodes": ["n1"],
        "max_rounds": 2,
    }), encoding="utf-8")
    _write_variant(task, "cropped", description="d",
                   prompt="cropped prompt {x}", variables={"x": "cropped-val"})
    return task


def _make_case_runner(root: Path, seen_prompts: list[str]):
    def case_runner(**kwargs):
        task = kwargs["task"]
        seen_prompts.append(task.rendered_prompt())
        run_id = kwargs["run_id"]
        persona_name = kwargs["persona_name"]
        trial_index = kwargs["trial_index"]
        run_dir = root / "traces" / run_id
        stem = f"{task.task_id}_{persona_name}_t{trial_index + 1}"
        result = GradingResult(
            task_id=task.task_id, persona_id=persona_name, script_id=persona_name,
            dimension_scores=DimensionScores(), task_score=1.0, passed=True,
            trace_path=f"traces/{run_id}/{stem}.jsonl",
        )
        (run_dir / f"{stem}.result.json").write_text(
            json.dumps(result.model_dump()), encoding="utf-8")
        save_case_coverage(
            CaseCoverage(trace_id=stem, atom_ids=[
                "declared:flow_node:n1", "declared:interaction:a|n1"]),
            run_dir / f"{stem}.coverage.json")
        return 1.0
    return case_runner


def test_batch_with_prompt_variant_uses_variant_prompt_and_records_manifest(
        tmp_path, monkeypatch):
    monkeypatch.setattr(db, "append_run", lambda *a, **k: None)
    monkeypatch.setattr(db, "update_run", lambda *a, **k: None)
    task_dir = _write_project(tmp_path)
    seen_prompts: list[str] = []

    request = BatchRunRequest(
        task=str(task_dir), run_id="withvariant", trials=1, no_judge=True,
        dashboard_out=False, prompt_variant="cropped",
    )
    execute_batch(request, repo_root=tmp_path,
                  case_runner=_make_case_runner(tmp_path, seen_prompts))

    assert seen_prompts == ["cropped prompt cropped-val"]
    manifest = load_manifest(tmp_path / "traces" / "withvariant" / "manifest.json")
    assert manifest.prompt_variant == "cropped"
    expected_hash = hashlib.sha256(
        "cropped prompt cropped-val".encode("utf-8")).hexdigest()
    assert manifest.prompt_sha256 == expected_hash


def test_batch_without_prompt_variant_records_full_prompt_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "append_run", lambda *a, **k: None)
    monkeypatch.setattr(db, "update_run", lambda *a, **k: None)
    task_dir = _write_project(tmp_path)
    seen_prompts: list[str] = []

    request = BatchRunRequest(
        task=str(task_dir), run_id="novariant", trials=1, no_judge=True,
        dashboard_out=False,
    )
    execute_batch(request, repo_root=tmp_path,
                  case_runner=_make_case_runner(tmp_path, seen_prompts))

    assert seen_prompts == ["full prompt orig"]
    manifest = load_manifest(tmp_path / "traces" / "novariant" / "manifest.json")
    assert manifest.prompt_variant is None
    expected_hash = hashlib.sha256("full prompt orig".encode("utf-8")).hexdigest()
    assert manifest.prompt_sha256 == expected_hash


def test_batch_unknown_prompt_variant_fails_fast(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "append_run", lambda *a, **k: None)
    monkeypatch.setattr(db, "update_run", lambda *a, **k: None)
    task_dir = _write_project(tmp_path)

    request = BatchRunRequest(
        task=str(task_dir), run_id="badvariant", trials=1, no_judge=True,
        dashboard_out=False, prompt_variant="does-not-exist",
    )
    with pytest.raises(ValueError, match="does-not-exist"):
        execute_batch(request, repo_root=tmp_path,
                      case_runner=_make_case_runner(tmp_path, []))
