import yaml

from claw_eval.execution.planning import prepare_batch_plan, stable_seed


def _task(tmp_path):
    task = tmp_path / "task"
    (task / "personas").mkdir(parents=True)
    for name in ("a", "b"):
        (task / "personas" / f"{name}.yaml").write_text("id: " + name)
    (task / "sampling.yaml").write_text(yaml.safe_dump({
        "weights": {"a": 3, "b": 1},
        "noise_overlay": {"rate": 0.5, "kinds": ["asr_typo"]},
    }))
    return task


def test_stable_seed_is_repeatable_and_run_specific():
    assert stable_seed("same") == stable_seed("same")
    assert stable_seed("same") != stable_seed("different")


def test_uniform_plan(tmp_path):
    plan = prepare_batch_plan(task_dir=_task(tmp_path), run_id="r", strategy="static",
                              trials=2)
    assert plan.mode == "uniform"
    assert plan.pairs == [("a", 0), ("a", 1), ("b", 0), ("b", 1)]


def test_weighted_plan_and_noise_are_deterministic(tmp_path):
    task = _task(tmp_path)
    first = prepare_batch_plan(task_dir=task, run_id="r", strategy="static", total=4)
    second = prepare_batch_plan(task_dir=task, run_id="r", strategy="static", total=4)
    assert first.allocation == {"a": 3, "b": 1}
    assert first.noise_overlay_for_idx == second.noise_overlay_for_idx
    assert len(first.noise_overlay_for_idx) == 2


def test_ucb_keeps_candidates_when_budget_is_smaller(tmp_path):
    plan = prepare_batch_plan(task_dir=_task(tmp_path), run_id="r",
                              strategy="coverage-ucb", total=1)
    assert plan.names == ["a", "b"]
    assert plan.pairs == [("__budget__", 0)]
    assert plan.warnings
