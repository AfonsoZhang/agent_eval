"""Regression tests for draft/approval API contracts."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi import BackgroundTasks, HTTPException
from pydantic import ValidationError

from claw_eval.api import routes_tasks, routes_tests
from claw_eval.models.rubric import Rubric, load_rubrics, save_rubrics
from claw_eval.models.task import TaskDefinition


def _rubric(*, check: str = "检查问候") -> Rubric:
    return Rubric(
        id="opening.greeting",
        dimension="completion",
        method="llm_judge",
        check=check,
        weight=0.1,
        category="opening",
    )


def _write_task(task_dir: Path) -> None:
    task_dir.mkdir(parents=True)
    (task_dir / "task.yaml").write_text(
        yaml.safe_dump({
            "task_id": task_dir.name,
            "prompt": "你好 {name}",
            "variables": {"name": "王师傅"},
        }, allow_unicode=True),
        encoding="utf-8",
    )
    (task_dir / "grader.py").write_text("# test grader\n", encoding="utf-8")


def _write_persona(path: Path, persona_id: str = "happy_path") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({
            "id": persona_id,
            "name": "主流程",
            "scenario": "配合走完主流程。",
            "covers_flow_nodes": ["opening"],
            "max_rounds": 6,
        }, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def test_boundary_policy_roundtrip_preserves_prompt_and_backs_up(tmp_path, monkeypatch):
    task_dir = tmp_path / "demo"
    _write_task(task_dir)
    monkeypatch.setattr(routes_tasks, "TASKS_DIR", tmp_path)
    original = (task_dir / "task.yaml").read_text()
    assert not routes_tasks.get_task_prompt("demo")["conversation_policy"]["enabled"]
    routes_tasks.update_task_prompt("demo", routes_tasks.UpdatePromptReq(
        prompt="新的业务指令 {name}", conversation_policy={"enabled": True, "min_redirects": 3}))
    response = routes_tasks.get_task_prompt("demo")
    assert response["conversation_policy"] == {"enabled": True, "min_redirects": 3}
    assert "至少 3 次" in response["conversation_policy_prompt"]
    backups = list((task_dir / ".versions").glob("*.yaml"))
    assert len(backups) == 1 and backups[0].read_text() == original
    task = TaskDefinition.from_yaml(task_dir / "task.yaml")
    assert "新的业务指令 王师傅" in task.rendered_prompt()
    assert "end_conversation" in task.rendered_prompt()
    # Older clients editing only the prompt must not reset the saved policy.
    routes_tasks.update_task_prompt("demo", routes_tasks.UpdatePromptReq(prompt="继续服务"))
    assert routes_tasks.get_task_prompt("demo")["conversation_policy"]["enabled"]


@pytest.mark.parametrize("policy", [{"enabled": True, "min_redirects": 1},
                                   {"enabled": True, "min_redirects": 11},
                                   {"enabled": True, "block_account": True}])
def test_invalid_boundary_policy_is_rejected(policy):
    with pytest.raises(ValidationError):
        routes_tasks.UpdatePromptReq(prompt="保持服务", conversation_policy=policy)


def test_update_rubrics_writes_loader_compatible_document(tmp_path: Path,
                                                           monkeypatch):
    tasks_dir = tmp_path / "tasks"
    task_dir = tasks_dir / "demo"
    _write_task(task_dir)
    monkeypatch.setattr(routes_tasks, "TASKS_DIR", tasks_dir)

    response = routes_tasks.update_rubrics(
        "demo",
        routes_tasks.UpdateRubricsReq(
            rubrics=[_rubric().model_dump(exclude_none=True)],
            is_draft=True,
        ),
    )

    saved = task_dir / "rubrics.draft.yaml"
    assert response["file"] == "rubrics.draft.yaml"
    assert list((yaml.safe_load(saved.read_text(encoding="utf-8")) or {})) == ["rubrics"]
    assert len(load_rubrics(saved)) == 1
    assert not (task_dir / "rubrics.yaml").exists()


def test_update_rubrics_rejects_unknown_method(tmp_path: Path, monkeypatch):
    tasks_dir = tmp_path / "tasks"
    task_dir = tasks_dir / "demo"
    _write_task(task_dir)
    monkeypatch.setattr(routes_tasks, "TASKS_DIR", tasks_dir)
    row = _rubric().model_dump(exclude_none=True)
    row["method"] = "unknown_method"

    with pytest.raises(HTTPException) as exc_info:
        routes_tasks.update_rubrics(
            "demo",
            routes_tasks.UpdateRubricsReq(rubrics=[row], is_draft=True),
        )

    assert exc_info.value.status_code == 422
    assert not (task_dir / "rubrics.draft.yaml").exists()


def test_approve_validates_and_promotes_drafts(tmp_path: Path, monkeypatch):
    tasks_dir = tmp_path / "tasks"
    task_dir = tasks_dir / "demo"
    _write_task(task_dir)
    save_rubrics([_rubric()], task_dir / "rubrics.draft.yaml")
    _write_persona(task_dir / "personas_draft" / "happy_path.yaml")
    monkeypatch.setattr(routes_tasks, "TASKS_DIR", tasks_dir)

    before = routes_tasks.get_review_status("demo")
    assert before["rubrics_draft"] is True
    assert before["personas_pending"] == ["happy_path"]

    routes_tasks.approve_drafts(
        "demo",
        routes_tasks.ApproveReq(
            approve_rubrics=True,
            approve_personas=["happy_path"],
        ),
    )

    approved = load_rubrics(task_dir / "rubrics.yaml")
    assert approved[0].reviewed is True
    assert (task_dir / "personas" / "happy_path.yaml").exists()
    after = routes_tasks.get_review_status("demo")
    assert after["rubrics_draft"] is False
    assert after["personas_pending"] == []


def test_start_test_never_auto_approves_drafts(tmp_path: Path, monkeypatch):
    tasks_dir = tmp_path / "tasks"
    task_dir = tasks_dir / "demo"
    _write_task(task_dir)
    save_rubrics([_rubric()], task_dir / "rubrics.draft.yaml")
    _write_persona(task_dir / "personas_draft" / "happy_path.yaml")
    monkeypatch.setattr(routes_tests, "TASKS_DIR", tasks_dir)

    with pytest.raises(HTTPException) as exc_info:
        routes_tests.start_test(
            "demo",
            routes_tests.NewTestRequest(test_id="run_1", total=1),
            BackgroundTasks(),
        )

    assert exc_info.value.status_code == 422
    assert "仍是草稿" in str(exc_info.value.detail)
    assert not (task_dir / "rubrics.yaml").exists()
    assert not (task_dir / "personas").exists()


def test_start_test_rejects_unsafe_test_id(tmp_path: Path, monkeypatch):
    tasks_dir = tmp_path / "tasks"
    task_dir = tasks_dir / "demo"
    _write_task(task_dir)
    save_rubrics([_rubric()], task_dir / "rubrics.yaml")
    _write_persona(task_dir / "personas" / "happy_path.yaml")
    monkeypatch.setattr(routes_tests, "TASKS_DIR", tasks_dir)

    with pytest.raises(HTTPException) as exc_info:
        routes_tests.start_test(
            "demo",
            routes_tests.NewTestRequest(test_id="../escape", total=1),
            BackgroundTasks(),
        )

    assert exc_info.value.status_code == 422
    assert "test_id" in str(exc_info.value.detail)


def test_request_models_reject_unsafe_or_unbounded_inputs():
    with pytest.raises(ValidationError):
        routes_tasks.NewTaskRequest(
            task_id="../../escape",
            prompt="x" * 60,
        )
    with pytest.raises(ValidationError):
        routes_tests.NewTestRequest(total=501)


def test_new_test_request_validates_adaptive_settings():
    req = routes_tests.NewTestRequest(
        total=20, strategy="coverage-ucb", batch_size=4,
        coverage_target=0.95, patience=3)
    assert req.strategy == "coverage-ucb"
    assert req.batch_size == 4
    with pytest.raises(ValidationError):
        routes_tests.NewTestRequest(total=20, coverage_target=0)
    with pytest.raises(ValidationError):
        routes_tests.NewTestRequest(total=20, strategy="unknown")


def test_start_test_forwards_adaptive_executor_options(tmp_path: Path, monkeypatch):
    tasks_dir = tmp_path / "tasks"
    task_dir = tasks_dir / "demo"
    _write_task(task_dir)
    save_rubrics([_rubric()], task_dir / "rubrics.yaml")
    _write_persona(task_dir / "personas" / "happy_path.yaml")
    monkeypatch.setattr(routes_tests, "ROOT", tmp_path)
    monkeypatch.setattr(routes_tests, "TASKS_DIR", tasks_dir)
    monkeypatch.setattr(routes_tests, "REPORTS_DIR", tmp_path / "reports")
    captured = {}
    from claw_eval.execution import BatchRunResult
    monkeypatch.setattr(
        "claw_eval.execution.execute_batch",
        lambda request, **kwargs: (
            captured.update(request=request) or BatchRunResult(
                run_id=request.run_id, run_dir=tmp_path / "traces" / request.run_id)))
    monkeypatch.setattr(
        "claw_eval.report.builder.build_dashboard_from_dir",
        lambda *args, **kwargs: None)
    background = BackgroundTasks()
    routes_tests.start_test("demo", routes_tests.NewTestRequest(
        test_id="adaptive", total=20, strategy="coverage-ucb",
        batch_size=4, coverage_target=0.9, patience=3), background)
    task = background.tasks[0]
    task.func(*task.args, **task.kwargs)

    request = captured["request"]
    assert request.strategy == "coverage-ucb"
    assert request.batch_size == 4
    assert request.coverage_target == 0.9
    assert request.patience == 3
    assert request.dashboard_out is False


def test_cancel_running_test_job():
    from claw_eval.execution import CancellationToken
    token = CancellationToken()
    routes_tests._TEST_JOBS["test_cancel-me"] = {
        "status": "running", "log": "", "cancellation": token,
    }
    response = routes_tests.cancel_test_job("test_cancel-me")
    assert response.status == "cancelling"
    assert token.cancelled is True
