"""Offline end-to-end coverage for the adaptive CLI control plane."""
from __future__ import annotations

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from claw_eval import cli
from claw_eval.coverage import CaseCoverage, save_case_coverage
from claw_eval.models.trace import DimensionScores, GradingResult


def _write_project(root: Path) -> Path:
    task = root / "tasks" / "demo"
    (task / "personas").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "personalities").mkdir()
    (root / "configs" / "models.yaml").write_text(yaml.safe_dump({
        "sut": {"model": "stub-sut"},
        "simulator": {"model": "stub-simulator"},
        "judge": {"model": "stub-judge"},
        "concurrency": 2,
    }), encoding="utf-8")
    (task / "task.yaml").write_text(yaml.safe_dump({
        "task_id": "demo", "prompt": "test", "max_rounds": 2,
    }), encoding="utf-8")
    (task / "rubrics.yaml").write_text("rubrics: []\n", encoding="utf-8")
    (task / "flow.yaml").write_text(yaml.safe_dump({
        "nodes": [{"id": "n1", "label": "N1"},
                  {"id": "n2", "label": "N2"}],
        "edges": [],
    }), encoding="utf-8")
    (task / "sampling.yaml").write_text(yaml.safe_dump({
        "weights": {"a": 1, "b": 1},
    }), encoding="utf-8")
    for persona_id, node_id in (("a", "n1"), ("b", "n2")):
        (task / "personas" / f"{persona_id}.yaml").write_text(yaml.safe_dump({
            "id": persona_id, "scenario": "stub",
            "covers_flow_nodes": [node_id], "max_rounds": 2,
        }), encoding="utf-8")
    return task


def _stub_trial(root: Path, calls: list[tuple[str, int]] | None = None):
    def run(task_dir, task_def, rubrics, persona_name, trial_idx,
            total_trials, cfg, judge, run_id, noise_overlay_kinds=None,
            persona_override=None, prompt_variant=None):
        if calls is not None:
            calls.append((persona_name, trial_idx))
        node = "n1" if persona_name == "a" else "n2"
        stem = f"{task_def.task_id}_{persona_name}_t{trial_idx + 1}"
        run_dir = root / "traces" / run_id
        result = GradingResult(
            task_id="demo", persona_id=persona_name, script_id=persona_name,
            dimension_scores=DimensionScores(), task_score=1.0, passed=True,
            trace_path=f"traces/{run_id}/{stem}.jsonl",
        )
        (run_dir / f"{stem}.result.json").write_text(
            json.dumps(result.model_dump()), encoding="utf-8")
        case = CaseCoverage(
            trace_id=stem,
            atom_ids=[f"declared:flow_node:{node}",
                      f"declared:interaction:{persona_name}|{node}"],
        )
        save_case_coverage(case, run_dir / f"{stem}.coverage.json")
        return 1.0
    return run


def test_coverage_ucb_cli_runs_offline_end_to_end(tmp_path, monkeypatch):
    task_dir = _write_project(tmp_path)
    monkeypatch.setattr(cli, "_ROOT", tmp_path)
    monkeypatch.setattr(cli, "_run_one_trial", _stub_trial(tmp_path))
    import claw_eval.db as db
    monkeypatch.setattr(db, "append_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(db, "update_run", lambda *args, **kwargs: None)

    result = CliRunner().invoke(cli.app, [
        "batch", "--task", str(task_dir), "--total", "2",
        "--strategy", "coverage-ucb", "--batch-size", "2",
        "--label", "offline", "--no-judge", "--no-dashboard-out",
    ])
    if result.exception is not None:
        raise result.exception.with_traceback(result.exc_info[2])
    run_dir = tmp_path / "traces" / "offline"
    assert (run_dir / "manifest.json").exists()
    coverage = json.loads((run_dir / "coverage.json").read_text(encoding="utf-8"))
    assert coverage["completed_cases"] == 2
    events = [json.loads(line) for line in
              (run_dir / "planner_events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[0]["event"] == "wave_planned"
    assert events[-1]["event"] == "planner_end"
    assert events[-1]["completed_cases"] == 2


def test_coverage_ucb_resume_reuses_completed_case_inside_wave(tmp_path,
                                                               monkeypatch):
    task_dir = _write_project(tmp_path)
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(cli, "_ROOT", tmp_path)
    monkeypatch.setattr(cli, "_run_one_trial", _stub_trial(tmp_path, calls))
    import claw_eval.db as db
    monkeypatch.setattr(db, "append_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(db, "update_run", lambda *args, **kwargs: None)
    args = [
        "batch", "--task", str(task_dir), "--total", "2",
        "--strategy", "coverage-ucb", "--batch-size", "2",
        "--label", "resume-me", "--no-judge", "--no-dashboard-out",
    ]
    first = CliRunner().invoke(cli.app, args)
    assert first.exit_code == 0, first.output
    assert len(calls) == 2

    run_dir = tmp_path / "traces" / "resume-me"
    events_path = run_dir / "planner_events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    planned = events[0]
    assert planned["event"] == "wave_planned"
    # Recreate a crash after the first case persisted but before wave feedback.
    keep, missing = planned["plans"]
    missing_stem = (f"demo_{missing['persona_id']}_"
                    f"t{int(missing['trial_index']) + 1}")
    (run_dir / f"{missing_stem}.result.json").unlink()
    (run_dir / f"{missing_stem}.coverage.json").unlink()
    events_path.write_text(json.dumps(planned) + "\n", encoding="utf-8")
    (run_dir / "coverage.json").unlink()
    (run_dir / "run_state.json").unlink()

    calls.clear()
    resumed = CliRunner().invoke(cli.app, args + ["--resume"])
    assert resumed.exit_code == 0, resumed.output
    assert calls == [(missing["persona_id"], int(missing["trial_index"]))]
    assert (run_dir / f"{missing_stem}.result.json").exists()
    final_events = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert final_events[-1]["event"] == "planner_end"
    assert final_events[-1]["completed_cases"] == 2


def test_coverage_ucb_resume_repairs_partially_committed_wave(tmp_path,
                                                              monkeypatch):
    task_dir = _write_project(tmp_path)
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(cli, "_ROOT", tmp_path)
    monkeypatch.setattr(cli, "_run_one_trial", _stub_trial(tmp_path, calls))
    import claw_eval.db as db
    monkeypatch.setattr(db, "append_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(db, "update_run", lambda *args, **kwargs: None)
    args = [
        "batch", "--task", str(task_dir), "--total", "2",
        "--strategy", "coverage-ucb", "--batch-size", "2",
        "--label", "partial-wave", "--no-judge", "--no-dashboard-out",
    ]
    first = CliRunner().invoke(cli.app, args)
    assert first.exit_code == 0, first.output

    run_dir = tmp_path / "traces" / "partial-wave"
    events_path = run_dir / "planner_events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    # Simulate power loss after one of two outcome records was made durable.
    events_path.write_text(
        "\n".join(json.dumps(event) for event in events[:2]) + "\n",
        encoding="utf-8",
    )
    (run_dir / "coverage.json").unlink()
    (run_dir / "run_state.json").unlink()
    calls.clear()

    resumed = CliRunner().invoke(cli.app, args + ["--resume"])
    assert resumed.exit_code == 0, resumed.output
    assert "repaired partial wave ledger" in resumed.output
    assert calls == []  # both durable case artifacts are reused
    final_events = [json.loads(line) for line in events_path.read_text().splitlines()]
    assert final_events[-1]["event"] == "planner_end"
    assert final_events[-1]["completed_cases"] == 2
