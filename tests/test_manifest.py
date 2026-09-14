from __future__ import annotations

from claw_eval.experiment import (
    build_manifest, load_manifest, save_manifest, validate_resume_manifest,
)


def _build(root, **overrides):
    task = root / "task"
    task.mkdir(exist_ok=True)
    task_file = task / "task.yaml"
    if not task_file.exists():
        task_file.write_text("task_id: demo\n", encoding="utf-8")
    source = root / "src" / "claw_eval"
    source.mkdir(parents=True, exist_ok=True)
    source_file = source / "runtime.py"
    if not source_file.exists():
        source_file.write_text("VERSION = 1\n", encoding="utf-8")
    values = dict(repo_root=root, task_dir=task, run_id="r1", task_id="demo",
                  strategy="coverage-ucb", total=10, trials=1, concurrency=2,
                  batch_size=2, coverage_target=1.0, patience=0,
                  cfg={"sut": {"model": "sut", "temperature": 0.1},
                       "provider": {"api_key": "must-not-leak"}})
    values.update(overrides)
    return build_manifest(**values)


def test_manifest_round_trip_and_excludes_secrets(tmp_path):
    manifest = _build(tmp_path)
    path = save_manifest(manifest, tmp_path / "manifest.json")
    assert load_manifest(path) == manifest
    assert "must-not-leak" not in path.read_text(encoding="utf-8")


def test_manifest_hash_detects_task_change(tmp_path):
    first = _build(tmp_path)
    (tmp_path / "task" / "task.yaml").write_text("task_id: changed\n", encoding="utf-8")
    second = _build(tmp_path)
    try:
        validate_resume_manifest(first, second)
    except ValueError as exc:
        assert "artifact_hashes" in str(exc)
    else:
        raise AssertionError("changed task artifact was accepted")


def test_resume_allows_execution_tuning(tmp_path):
    old = _build(tmp_path, concurrency=2, batch_size=2)
    new = _build(tmp_path, concurrency=8, batch_size=4,
                 coverage_target=0.9, patience=3)
    validate_resume_manifest(old, new)


def test_manifest_detects_uncommitted_source_change(tmp_path):
    first = _build(tmp_path)
    source = tmp_path / "src" / "claw_eval" / "runtime.py"
    source.write_text("VERSION = 2\n", encoding="utf-8")
    second = _build(tmp_path)
    assert first.git_commit == second.git_commit
    try:
        validate_resume_manifest(first, second)
    except ValueError as exc:
        assert "source_hash" in str(exc)
    else:
        raise AssertionError("changed runtime source was accepted")
