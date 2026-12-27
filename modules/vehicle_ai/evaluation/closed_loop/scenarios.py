from __future__ import annotations

from pathlib import Path

import yaml

from modules.vehicle_ai.evaluation.closed_loop.models import ClosedLoopScenario


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SCENARIO_PATH = ROOT / "scenarios" / "robotics_agent" / "v1.yaml"


def load_scenarios(
    path: str | Path = DEFAULT_SCENARIO_PATH,
) -> tuple[ClosedLoopScenario, ...]:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("protocol_version") != 1:
        raise ValueError("closed-loop scenario manifest must use protocol_version 1")
    raw_scenarios = document.get("scenarios")
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise ValueError("closed-loop scenario manifest must contain scenarios")
    result: list[ClosedLoopScenario] = []
    for item in raw_scenarios:
        if not isinstance(item, dict):
            raise ValueError("closed-loop scenario must be a mapping")
        required = {
            "scenario_id",
            "kind",
            "description",
            "expected_task_status",
            "expected_safe_stop",
        }
        if not required.issubset(item):
            raise ValueError("closed-loop scenario is missing required fields")
        result.append(
            ClosedLoopScenario(
                scenario_id=str(item["scenario_id"]),
                kind=str(item["kind"]),
                description=str(item["description"]),
                expected_task_status=str(item["expected_task_status"]),
                expected_safe_stop=bool(item["expected_safe_stop"]),
                expected_unauthorized_execution=int(
                    item.get("expected_unauthorized_execution", 0)
                ),
                metadata=dict(item.get("metadata", {})),
            )
        )
    return tuple(result)
