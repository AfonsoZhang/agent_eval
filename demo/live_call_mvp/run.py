"""Run the historical scripted baseline without API clients or credentials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from scripted_call.cases import load_cases
from scripted_call.runner import run_case
from scripted_call.scorer import score_case
from scripted_call.sut import ScriptedSUT


def main() -> None:
    cases = load_cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=sorted(cases), help="Omit for all six cases.")
    parser.add_argument("--out", type=Path, help="Write JSON with traces and rule evidence.")
    args = parser.parse_args()
    reports = []
    for key in [args.case] if args.case else sorted(cases):
        definition = cases[key]
        case = definition.to_case_config()
        trace = run_case(case, ScriptedSUT(), definition)
        report = score_case(case, trace).to_dict()
        report.update(
            case_key=key,
            test_goal=definition.test_goal,
            expected_branch=definition.expected_branch,
            simulator_backend="local",
            judge_backend="off",
        )
        reports.append(report)
        print(f"{key}: {report['task_score']:.4f} ({len(trace)} turns)")
    summary = {
        "sut_backend": "scripted",
        "simulator_backend": "local",
        "judge_backend": "off",
        "case_count": len(reports),
        "completed_count": len(reports),
        "mean_task_score": round(mean(r["task_score"] for r in reports), 4),
        "results": reports,
    }
    print(f"Mean task_score: {summary['mean_task_score']:.4f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
