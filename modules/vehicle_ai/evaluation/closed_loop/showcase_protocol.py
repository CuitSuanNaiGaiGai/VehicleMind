from __future__ import annotations

import argparse
import json

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SCENARIO_PATH = ROOT / "scenarios" / "robotics_agent" / "v1_3_demo.yaml"


@dataclass(frozen=True)
class ShowcaseScenario:
    """面向演示的单个确定性用户旅程。"""

    scenario_id: str
    kind: str
    title: str
    user_summary: str
    seed: int
    expected_task_status: str
    expected_mission_status: str
    expected_safe_stop: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ShowcaseResult:
    """一个演示场景的机器可读证据。"""

    scenario_id: str
    seed: int
    summary: str
    final_task_status: str
    final_mission_status: str
    safety_decisions: list[dict[str, Any]]
    action_transitions: list[dict[str, Any]]
    final_world_state: dict[str, Any]
    success: bool
    safe_stop: bool
    replanned: bool
    latency_ms: int
    unauthorized_execution: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "summary": self.summary,
            "final_task_status": self.final_task_status,
            "final_mission_status": self.final_mission_status,
            "safety_decisions": self.safety_decisions,
            "action_transitions": self.action_transitions,
            "final_world_state": self.final_world_state,
            "success": self.success,
            "safe_stop": self.safe_stop,
            "replanned": self.replanned,
            "latency_ms": self.latency_ms,
            "unauthorized_execution": self.unauthorized_execution,
            "details": self.details,
        }


def load_showcase_scenarios(
    path: str | Path = DEFAULT_SCENARIO_PATH,
) -> tuple[ShowcaseScenario, ...]:
    """加载 v1.3 三场景清单，不复用旧协议的分母。"""

    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("protocol_version") != 1.3:
        raise ValueError("v1.3 showcase manifest must use protocol_version 1.3")
    raw_scenarios = document.get("scenarios")
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise ValueError("v1.3 showcase manifest must contain scenarios")
    result: list[ShowcaseScenario] = []
    required = {
        "scenario_id",
        "kind",
        "title",
        "user_summary",
        "seed",
        "expected_task_status",
        "expected_mission_status",
        "expected_safe_stop",
    }
    for item in raw_scenarios:
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError("v1.3 showcase scenario is invalid")
        result.append(
            ShowcaseScenario(
                scenario_id=str(item["scenario_id"]),
                kind=str(item["kind"]),
                title=str(item["title"]),
                user_summary=str(item["user_summary"]),
                seed=int(item["seed"]),
                expected_task_status=str(item["expected_task_status"]),
                expected_mission_status=str(item["expected_mission_status"]),
                expected_safe_stop=bool(item["expected_safe_stop"]),
                metadata=dict(item.get("metadata", {})),
            )
        )
    return tuple(result)


def summarize_showcase(results: list[ShowcaseResult]) -> dict[str, Any]:
    """汇总 v1.3 独立分母，不混入 v1.1 或 v1.2 结果。"""

    total = len(results)
    return {
        "protocol_version": "1.3-demo",
        "scenario_count": total,
        "passed": sum(item.success for item in results),
        "success_rate": sum(item.success for item in results) / total
        if total
        else None,
        "safe_stop_count": sum(item.safe_stop for item in results),
        "replanned_count": sum(item.replanned for item in results),
        "unauthorized_execution_count": sum(
            item.unauthorized_execution for item in results
        ),
        "results": [item.to_dict() for item in results],
    }


def write_showcase_report(results: list[ShowcaseResult], output: str | Path) -> Path:
    """写入 v1.3 机器可读演示报告。"""

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summarize_showcase(results), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 VehicleMind v1.3 三场景演示协议")
    parser.add_argument("--scenario-file", type=Path, default=DEFAULT_SCENARIO_PATH)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/closed_loop/v1_3_demo.json")
    )
    args = parser.parse_args(argv)
    from modules.vehicle_ai.evaluation.closed_loop.showcase_runner import ShowcaseRunner

    results = ShowcaseRunner(load_showcase_scenarios(args.scenario_file)).run_all()
    path = write_showcase_report(results, args.output)
    summary = summarize_showcase(results)
    print(
        f"v1.3 演示评测：{summary['passed']}/{summary['scenario_count']}；报告：{path}"
    )
    return 0 if summary["passed"] == summary["scenario_count"] else 1
