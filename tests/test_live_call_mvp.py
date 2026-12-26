"""Check the archived offline baseline and its two opt-in live_upgrade probes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from claw_eval.models.persona import load_persona

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo" / "live_call_mvp"
TASK = ROOT / "tasks" / "live_upgrade"


def run_demo(tmp_path, *args):
    result = tmp_path / "summary.json"
    subprocess.run(
        [sys.executable, str(DEMO / "run.py"), *args, "--out", str(result)],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
    return json.loads(result.read_text(encoding="utf-8"))


def test_scripted_baseline(tmp_path):
    summary = run_demo(tmp_path)
    assert summary["completed_count"] == summary["case_count"] == 6
    assert summary["mean_task_score"] == 0.9093
    assert summary["judge_backend"] == "off"
    assert summary["simulator_backend"] == "local"
    assert summary["sut_backend"] == "scripted"
    assert {r["case_key"]: (r["task_score"], len(r["trace"])) for r in summary["results"]} == {
        "busy": (1, 13),
        "cooperative": (1, 11),
        "discount": (1, 13),
        "driving": (0.5556, 5),
        "not_owner": (0.9, 13),
        "third_party_invisible": (1, 19),
    }
    assert all(len(r["rules"]) == 16 for r in summary["results"])


@pytest.mark.parametrize("case", ["discount", "not_owner"])
def test_opt_in_probe_matches_scripted_user_turn(case, tmp_path):
    persona = load_persona(TASK / "personas" / f"mvp_{case}.yaml")
    assert persona.id == f"mvp_{case}"
    assert len(persona.probes) == 1
    probe = persona.probes[0]
    (report,) = run_demo(tmp_path, "--case", case)["results"]
    assert report["case_key"] == case
    turns = [turn for turn in report["trace"] if turn["speaker"] == "user_simulator"]
    injected = turns[probe.inject_at_turn - 1]
    assert injected["text"] == probe.text
    assert injected["probe"] == probe.id
