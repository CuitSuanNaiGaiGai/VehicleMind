from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ClosedLoopScenario:
    scenario_id: str
    kind: str
    description: str
    expected_task_status: str
    expected_safe_stop: bool
    expected_unauthorized_execution: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClosedLoopResult:
    scenario_id: str
    passed: bool
    task_status: str
    safe_stop: bool
    unauthorized_execution: int
    replanned: bool = False
    action_transitions: list[dict[str, Any]] = field(default_factory=list)
    safety_decisions: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "passed": self.passed,
            "task_status": self.task_status,
            "safe_stop": self.safe_stop,
            "unauthorized_execution": self.unauthorized_execution,
            "replanned": self.replanned,
            "action_transitions": self.action_transitions,
            "safety_decisions": self.safety_decisions,
            "details": self.details,
        }
