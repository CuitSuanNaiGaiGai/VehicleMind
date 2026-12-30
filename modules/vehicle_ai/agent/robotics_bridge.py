from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from modules.vehicle_ai.action import ActionLifecycleStore, ExecutionMonitor
from modules.vehicle_ai.agent.session import record
from modules.vehicle_ai.agent.task_state import TaskStatus
from modules.vehicle_ai.agent.turn import reconcile
from modules.vehicle_ai.safety import SafetySupervisor
from modules.vehicle_ai.skills import SkillExecutor
from modules.vehicle_ai.task import Task, TaskGraphExecutor, TaskStep
from modules.vehicle_ai.tools.base import ToolResult
from modules.vehicle_ai.world import WorldStateStore

if TYPE_CHECKING:
    from modules.vehicle_ai.agent.vehicle_agent import VehicleAgent


class RoboticsAgentMethods:
    """正常 LangGraph 对话复用的 Robotics Agent 执行桥。"""

    world_state_store: WorldStateStore | None
    action_lifecycle: ActionLifecycleStore | None
    safety_supervisor: SafetySupervisor | None
    pending_actions: Any
    confirmations: Any
    plan_flow: Any
    tool_registry: Any
    skill_registry: Any
    task: Any
    _robotics_pending_actions: dict[str, str]
    mission_manager: Any | None
    comfort_mission_executor: Any | None
    skill_executor: SkillExecutor | None
    execution_monitor: ExecutionMonitor | None

    @property
    def robotics_enabled(self: RoboticsAgentMethods) -> bool:
        return all(
            item is not None
            for item in (
                self.world_state_store,
                self.action_lifecycle,
                self.safety_supervisor,
                self.skill_executor,
                self.execution_monitor,
            )
        )

    def _stage_robotics_confirmation(
        self: RoboticsAgentMethods, skill_name: str, arguments: dict, user_intent: str
    ) -> None:
        existing = self.pending_actions.get()
        if existing is not None and (
            existing.tool_name != skill_name or dict(existing.arguments) != arguments
        ):
            return
        self.confirmations.stage(
            skill_name,
            arguments,
            user_intent=user_intent,
            display_text=f"确认执行技能：{skill_name}",
        )

    def _consume_robotics_grant(
        self: RoboticsAgentMethods, skill_name: str, arguments: dict, user_intent: str
    ):
        pending = self.pending_actions.get()
        if (
            pending is None
            or pending.tool_name != skill_name
            or dict(pending.arguments) != arguments
        ):
            self._stage_robotics_confirmation(skill_name, arguments, user_intent)
            pending = self.pending_actions.get()
        if pending is None:
            return None
        grant, _ = self.confirmations.consume_grant(pending.action_id)
        return grant

    def _robotics_executor(self: RoboticsAgentMethods) -> TaskGraphExecutor | None:
        if not self.robotics_enabled:
            return None
        assert self.skill_executor is not None
        assert self.safety_supervisor is not None
        assert self.action_lifecycle is not None
        assert self.execution_monitor is not None
        assert self.world_state_store is not None
        return TaskGraphExecutor(
            self.skill_registry,
            self.skill_executor,
            self.safety_supervisor,
            self.action_lifecycle,
            self.execution_monitor,
            self.world_state_store,
            confirmation_stage=self._stage_robotics_confirmation,
            confirmation_grant=self._consume_robotics_grant,
        )

    def execute_robotics_tool(
        self: RoboticsAgentMethods, name: str, arguments: dict, *, user_intent: str = ""
    ) -> ToolResult | None:
        """通过 TaskGraph 执行单个正常对话工具调用，旧接口保留 fallback。"""

        executor = self._robotics_executor()
        if executor is None:
            return None
        if name == "set_temperature":
            mission_executor = getattr(self, "comfort_mission_executor", None)
            if mission_executor is not None:
                return mission_executor(
                    float(arguments["temperature_c"]), user_intent=user_intent
                )
        if name == "start_navigation":
            pending = self.pending_actions.get()
            candidate = self.plan_flow.candidate_for(
                self, str(arguments.get("poi_id", ""))
            )
            if pending is None and candidate is None:
                result = ToolResult(
                    False,
                    "请先搜索地点，再从搜索候选中选择导航目标；尚未创建确认动作。",
                    error="CONFIRMATION_REQUIRED",
                )
                self.tool_registry.record_compatibility_result(
                    name,
                    arguments,
                    result,
                    requires_confirmation=True,
                    user_intent=user_intent,
                    policy={
                        "decision": "DENY",
                        "reason": "Navigation target is not grounded in the current plan.",
                        "risk": "CONFIRMATION_REQUIRED",
                        "warnings": [],
                    },
                )
                return result
        step = TaskStep(
            step_id=f"dialogue:{name}",
            skill_name=name,
            parameters=dict(arguments),
        )
        task = Task(goal=f"执行技能：{name}", steps=[step])
        run = executor.run(task, user_intent=user_intent)
        if run.task.status.value == "AWAITING_CONFIRMATION":
            pending = self.pending_actions.get()
            if pending is not None and step.action_id is not None:
                self._robotics_pending_actions[pending.action_id] = step.action_id
            result = ToolResult(
                False,
                "车机操作已准备好，尚未执行，待确认后才会执行。",
                error="CONFIRMATION_REQUIRED",
            )
            self.tool_registry.record_compatibility_result(
                name,
                arguments,
                result,
                requires_confirmation=True,
                user_intent=user_intent,
                policy={
                    "decision": "REQUIRE_CONFIRMATION",
                    "reason": "SafetySupervisor requires confirmation.",
                    "risk": self.skill_registry.get(name).risk_level.value,
                    "warnings": [],
                },
            )
            return result
        if run.last_result is None:
            return ToolResult(
                False,
                "任务执行未产生工具结果。",
                error="TASK_NO_RESULT",
            )
        return run.last_result

    def _find_robotics_action_id(self: RoboticsAgentMethods, pending) -> str | None:
        mapped = self._robotics_pending_actions.get(pending.action_id)
        if mapped:
            return mapped
        if self.action_lifecycle is None:
            return None
        matches = [
            record
            for record in self.action_lifecycle.records()
            if record.skill_name == pending.tool_name
            and record.parameters == dict(pending.arguments)
            and record.status.value == "AWAITING_CONFIRMATION"
        ]
        if not matches:
            return None
        return max(matches, key=lambda item: item.updated_at_ms).action_id

    def _register_robotics_pending(self: RoboticsAgentMethods, pending) -> str | None:
        """为计划恢复生成的新 PendingAction 建立动作记录关联。"""

        existing = self._find_robotics_action_id(pending)
        if existing is not None:
            self._robotics_pending_actions[pending.action_id] = existing
            return existing
        if not self.robotics_enabled or self.action_lifecycle is None:
            return None
        assert self.world_state_store is not None
        action = self.action_lifecycle.create(
            skill_name=pending.tool_name,
            parameters=dict(pending.arguments),
            world_version=self.world_state_store.current.world_version,
            risk_level=self.skill_registry.get(pending.tool_name).risk_level.value,
            requires_confirmation=True,
            confirmation_expires_at_ms=int(pending.created_at * 1000)
            + int(pending.expires_after_seconds * 1000),
            user_intent=str(pending.metadata.get("user_intent", "")),
        )
        from modules.vehicle_ai.action import ActionStatus

        self.action_lifecycle.transition(action.action_id, ActionStatus.PREPARED)
        self.action_lifecycle.transition(
            action.action_id, ActionStatus.AWAITING_CONFIRMATION
        )
        self._robotics_pending_actions[pending.action_id] = action.action_id
        return action.action_id

    def _confirm_pending_robotics(
        self: RoboticsAgentMethods, action_id: str, action: dict | None
    ) -> ToolResult | None:
        if not self.robotics_enabled:
            return None
        pending = self.pending_actions.get()
        if pending is None or pending.action_id != action_id:
            return None
        lifecycle_action_id = self._find_robotics_action_id(pending)
        if lifecycle_action_id is None:
            return None
        assert self.action_lifecycle is not None
        lifecycle_action = self.action_lifecycle.get(lifecycle_action_id)
        if lifecycle_action is None:
            return None
        planned = self.plan_flow.begin_confirmation(self, action)
        step = TaskStep(
            step_id=f"confirm:{pending.tool_name}",
            skill_name=pending.tool_name,
            parameters=dict(pending.arguments),
            action_id=lifecycle_action_id,
        )
        task = Task(goal=f"确认执行技能：{pending.tool_name}", steps=[step])
        executor = self._robotics_executor()
        assert executor is not None
        run = executor.run(
            task,
            confirmations={step.step_id: True},
            confirmed_world_versions={step.step_id: lifecycle_action.world_version},
            user_intent=str(pending.metadata.get("user_intent", "")),
        )
        result = run.last_result or ToolResult(
            False, "确认后的技能没有返回执行结果。", error="TASK_NO_RESULT"
        )
        if planned:
            plan_result = self.plan_flow.finish_confirmation(self, action, result)
            if plan_result is not None:
                result = plan_result
        self.task.last_tool_result = result.to_dict()
        self.task.tool_results.append(result.to_dict())
        if not planned:
            self.task.transition(
                TaskStatus.COMPLETED if result.success else TaskStatus.FAILED,
                result.error,
            )
        if result.data.get("outcome_unknown"):
            reconcile(cast("VehicleAgent", self), pending.tool_name, result)
        if self.mission_manager is not None:
            updated_mission = self.mission_manager.on_action_result(
                result, action_id=lifecycle_action_id
            )
            if updated_mission is not None:
                updated_mission.metadata["execution_evidence"] = {
                    "actions": run.actions[-20:],
                    "safety_decisions": run.safety_decisions[-20:],
                    "last_result": result.to_dict(),
                }
                self.mission_manager.store.save(updated_mission)
        self._robotics_pending_actions.pop(action_id, None)
        next_pending = self.pending_actions.get()
        if next_pending is not None:
            self._register_robotics_pending(next_pending)
        record(
            self,
            "confirmation",
            source="robotics_action_lifecycle",
            quality="TOOL_RESULT",
            action=action,
            result=result.to_dict(),
        )
        return result
