from __future__ import annotations

import argparse

from pathlib import Path

from modules.vehicle_ai.evaluation.closed_loop.report import write_report
from modules.vehicle_ai.evaluation.closed_loop.runner import ClosedLoopRunner
from modules.vehicle_ai.evaluation.closed_loop.scenarios import load_scenarios


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="运行 VehicleMind Robotics Agent 闭环评测"
    )
    parser.add_argument("--scenario-file", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/closed_loop/v1.json"))
    args = parser.parse_args(argv)
    scenarios = load_scenarios(args.scenario_file) if args.scenario_file else None
    results = ClosedLoopRunner(scenarios).run_all()
    path = write_report(results, args.output)
    passed = sum(item.passed for item in results)
    print(f"闭环评测：{passed}/{len(results)}；报告：{path}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
