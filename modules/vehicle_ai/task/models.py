from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4


class TaskStatus(StrEnum):
    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SAFE_STOPPED = "SAFE_STOPPED"
    CANCELLED = "CANCELLED"
    OUTCOME_UNKNOWN = "OUTCOME_UNKNOWN"


class TaskStepStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


@dataclass
class TaskStep:
    """任务图中的一个技能步骤。"""

    step_id: str
    skill_name: str
    parameters: dict[str, Any]
    depends_on: list[str] = field(default_factory=list)
    status: TaskStepStatus = TaskStepStatus.PENDING
    retry_budget: int = 0
    action_id: str | None = None
    verification: dict[str, Any] | None = None
    failure_reason: str | None = None
    replaced_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "skill_name": self.skill_name,
            "parameters": deepcopy(self.parameters),
            "depends_on": list(self.depends_on),
            "status": self.status.value,
            "retry_budget": self.retry_budget,
            "action_id": self.action_id,
            "verification": deepcopy(self.verification),
            "failure_reason": self.failure_reason,
            "replaced_by": self.replaced_by,
        }


@dataclass
class Task:
    """带依赖关系和恢复预算的任务。"""

    goal: str
    steps: list[TaskStep] = field(default_factory=list)
    task_id: str = field(default_factory=lambda: uuid4().hex)
    status: TaskStatus = TaskStatus.PLANNED
    current_step: str | None = None
    recovery_budget: int = 1
    recovery_count: int = 0
    created_at_ms: int = 0
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.goal.strip():
            raise ValueError("task goal must be nonempty")
        if type(self.recovery_budget) is not int or self.recovery_budget < 0:
            raise ValueError("recovery_budget must be nonnegative")

    def step(self, step_id: str) -> TaskStep:
        for item in self.steps:
            if item.step_id == step_id:
                return item
        raise KeyError(f"unknown task step: {step_id}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "status": self.status.value,
            "current_step": self.current_step,
            "recovery_budget": self.recovery_budget,
            "recovery_count": self.recovery_count,
            "created_at_ms": self.created_at_ms,
            "reason": self.reason,
            "steps": [step.to_dict() for step in self.steps],
        }
