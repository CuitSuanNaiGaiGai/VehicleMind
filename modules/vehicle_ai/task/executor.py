from __future__ import annotations

import time

from dataclasses import dataclass, field
from typing import Any, Callable

from modules.vehicle_ai.action import (
    ActionLifecycleStore,
    ActionStatus,
    ExecutionMonitor,
    VerificationResult,
)
from modules.vehicle_ai.safety import SafetyDecision, SafetySupervisor
from modules.vehicle_ai.skills import SkillExecutor, SkillRegistry
from modules.vehicle_ai.skills.models import SkillRisk
from modules.vehicle_ai.task.graph import TaskGraph
from modules.vehicle_ai.task.models import Task, TaskStatus, TaskStepStatus
from modules.vehicle_ai.tools.base import ToolResult
from modules.vehicle_ai.world.state import WorldState
from modules.vehicle_ai.world.store import WorldStateStore


@dataclass
class TaskRunResult:
    task: Task
    world_state: WorldState
    actions: list[dict[str, Any]] = field(default_factory=list)
    safety_decisions: list[dict[str, Any]] = field(default_factory=list)
    last_result: ToolResult | None = None


class TaskGraphExecutor:
    """按依赖顺序执行技能并将结果写回 WorldState。"""

    def __init__(
        self,
        skills: SkillRegistry,
        skill_executor: SkillExecutor,
        safety: SafetySupervisor,
        lifecycle: ActionLifecycleStore,
        monitor: ExecutionMonitor,
        world_store: WorldStateStore,
        confirmation_stage: Callable[[str, dict[str, Any], str], None] | None = None,
        confirmation_grant: Callable[[str, dict[str, Any], str], object | None]
        | None = None,
        arbitrator=None,
        mission_id: str | None = None,
    ) -> None:
        self.skills = skills
        self.skill_executor = skill_executor
        self.safety = safety
        self.lifecycle = lifecycle
        self.monitor = monitor
        self.world_store = world_store
        self.confirmation_stage = confirmation_stage
        self.confirmation_grant = confirmation_grant
        self.arbitrator = arbitrator
        self.mission_id = mission_id

    def run(
        self,
        task: Task,
        *,
        confirmations: dict[str, bool] | None = None,
        confirmation_objects: dict[str, object] | None = None,
        confirmed_world_versions: dict[str, int] | None = None,
        user_intent: str = "",
        now_ms: int | None = None,
    ) -> TaskRunResult:
        graph = TaskGraph(task)
        confirmations = confirmations or {}
        confirmation_objects = confirmation_objects or {}
        confirmed_world_versions = confirmed_world_versions or {}
        current_time = int(time.time() * 1000) if now_ms is None else now_ms
        if task.status in {
            TaskStatus.CANCELLED,
            TaskStatus.COMPLETED,
            TaskStatus.SAFE_STOPPED,
        }:
            return TaskRunResult(task=task, world_state=self.world_store.current)
        if task.status is TaskStatus.AWAITING_CONFIRMATION:
            for pending_step in task.steps:
                if (
                    pending_step.status is TaskStepStatus.AWAITING_CONFIRMATION
                    and confirmations.get(pending_step.step_id)
                ):
                    pending_step.status = TaskStepStatus.PENDING
        task.status = TaskStatus.RUNNING
        actions: list[dict[str, Any]] = []
        decisions: list[dict[str, Any]] = []
        last_result: ToolResult | None = None

        while True:
            ready = graph.ready_steps()
            if not ready:
                if graph.complete():
                    task.status = TaskStatus.COMPLETED
                elif task.status is TaskStatus.RUNNING:
                    task.status = TaskStatus.SAFE_STOPPED
                    task.reason = "NO_READY_STEP"
                break
            step = ready[0]
            task.current_step = step.step_id
            step.status = TaskStepStatus.RUNNING
            skill = self.skills.get(step.skill_name)
            state = self.world_store.current
            track_action = skill.risk_level is not SkillRisk.READ_ONLY
            action = (
                self.lifecycle.get(step.action_id)
                if track_action and step.action_id is not None
                else None
            )
            if track_action and action is None:
                action = self.lifecycle.create(
                    skill_name=skill.name,
                    parameters=step.parameters,
                    world_version=state.world_version,
                    risk_level=skill.risk_level.value,
                    requires_confirmation=skill.requires_confirmation,
                    confirmation_expires_at_ms=(
                        current_time + 120_000 if skill.requires_confirmation else None
                    ),
                    user_intent=user_intent,
                    now_ms=current_time,
                )
                step.action_id = action.action_id
            if (
                self.arbitrator is not None
                and self.mission_id is not None
                and not self.arbitrator.can_execute(self.mission_id)
            ):
                decision = SafetyDecision(
                    False,
                    "MISSION_BLOCKED",
                    "当前 Mission 被更高优先级任务阻塞。",
                    False,
                    False,
                )
            else:
                decision = self.safety.evaluate(
                    skill,
                    step.parameters,
                    state,
                    action_id=action.action_id if action is not None else None,
                    confirmation=confirmations.get(step.step_id, False),
                    confirmed_world_version=confirmed_world_versions.get(step.step_id),
                    now_ms=current_time,
                )
            decisions.append(
                {
                    "step_id": step.step_id,
                    "action_id": action.action_id if action is not None else None,
                    "allowed": decision.allowed,
                    "reason_code": decision.reason_code,
                    "safe_stop": decision.safe_stop,
                }
            )
            if not decision.allowed:
                if decision.requires_confirmation:
                    if self.confirmation_stage is not None:
                        self.confirmation_stage(
                            skill.name, step.parameters, user_intent
                        )
                    if action is not None and action.status is ActionStatus.PLANNED:
                        self.lifecycle.transition(
                            action.action_id, ActionStatus.PREPARED, now_ms=current_time
                        )
                    if (
                        action is not None
                        and action.status is not ActionStatus.AWAITING_CONFIRMATION
                    ):
                        self.lifecycle.transition(
                            action.action_id,
                            ActionStatus.AWAITING_CONFIRMATION,
                            now_ms=current_time,
                        )
                    step.status = TaskStepStatus.AWAITING_CONFIRMATION
                    task.status = TaskStatus.AWAITING_CONFIRMATION
                    task.reason = decision.reason_code
                    break
                if action is not None and action.status is ActionStatus.PLANNED:
                    self.lifecycle.transition(
                        action.action_id, ActionStatus.PREPARED, now_ms=current_time
                    )
                if action is not None:
                    self.lifecycle.transition(
                        action.action_id,
                        ActionStatus.FAILED,
                        result={"success": False, "error": decision.reason_code},
                        now_ms=current_time,
                    )
                step.status = TaskStepStatus.FAILED
                step.failure_reason = decision.reason_code
                task.status = (
                    TaskStatus.SAFE_STOPPED if decision.safe_stop else TaskStatus.FAILED
                )
                task.reason = decision.reason_code
                break

            if action is not None and action.status is ActionStatus.PLANNED:
                self.lifecycle.transition(
                    action.action_id, ActionStatus.PREPARED, now_ms=current_time
                )
                action = self.lifecycle.get(action.action_id)
            if (
                action is not None
                and action.status is ActionStatus.AWAITING_CONFIRMATION
            ):
                self.lifecycle.transition(
                    action.action_id, ActionStatus.DISPATCHED, now_ms=current_time
                )
            elif action is not None and action.status is ActionStatus.PREPARED:
                self.lifecycle.transition(
                    action.action_id, ActionStatus.DISPATCHED, now_ms=current_time
                )
            result = self.skill_executor.execute(
                skill.name,
                step.parameters,
                user_intent=user_intent,
                confirmation=(
                    confirmation_objects.get(step.step_id)
                    or (
                        self.confirmation_grant(
                            skill.name, step.parameters, user_intent
                        )
                        if confirmations.get(step.step_id)
                        and self.confirmation_grant is not None
                        else None
                    )
                ),
            )
            last_result = result
            if result.success:
                self.world_store.apply_tool_result(result.to_dict(), at_ms=current_time)
            verification = self._verify_step(step, result)
            if action is not None:
                monitored = self.monitor.observe(
                    action.action_id,
                    result,
                    verification=verification,
                    now_ms=current_time,
                )
                actions.append(monitored.to_dict())
            else:
                actions.append(
                    {
                        "skill_name": skill.name,
                        "status": "SUCCEEDED" if result.success else "FAILED",
                        "result": result.to_dict(),
                    }
                )
            if result.success:
                if verification is not None and not verification.verified:
                    step.status = TaskStepStatus.FAILED
                    step.failure_reason = "VERIFY_MISMATCH"
                    task.status = TaskStatus.FAILED
                    task.reason = "VERIFY_MISMATCH"
                    break
                step.status = TaskStepStatus.SUCCEEDED
            else:
                retryable_errors = {
                    "TIMEOUT_BEFORE",
                    "DEVICE_UNAVAILABLE",
                    "TRANSIENT_ERROR",
                }
                if (
                    result.data.get("retryable") or result.error in retryable_errors
                ) and step.retry_budget > 0:
                    step.retry_budget -= 1
                    step.status = TaskStepStatus.PENDING
                    step.action_id = None
                    task.reason = "RETRY_READ_ONLY"
                    continue
                step.status = TaskStepStatus.FAILED
                step.failure_reason = result.error or "TOOL_ERROR"
                if result.data.get("outcome_unknown"):
                    task.status = TaskStatus.OUTCOME_UNKNOWN
                else:
                    task.status = TaskStatus.FAILED
                task.reason = result.error or "TOOL_ERROR"
                break

        return TaskRunResult(
            task=task,
            world_state=self.world_store.current,
            actions=actions,
            safety_decisions=decisions,
            last_result=last_result,
        )

    @staticmethod
    def _verify_step(step, result: ToolResult) -> VerificationResult | None:
        """根据步骤声明的字段验证技能结果，不让 LLM 判定执行是否生效。"""

        if not step.verification:
            return None
        for field_name, expected in step.verification.items():
            observed = result.data.get(field_name)
            if isinstance(expected, (int, float)) and isinstance(
                observed, (int, float)
            ):
                matches = abs(float(observed) - float(expected)) < 1e-6
            else:
                matches = observed == expected
            if not matches:
                return VerificationResult(
                    False,
                    f"{field_name} mismatch",
                    observed={field_name: observed},
                )
        return VerificationResult(True, "verification passed", observed=result.data)
