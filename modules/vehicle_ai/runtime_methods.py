from __future__ import annotations

import time

from typing import TYPE_CHECKING, Any

from modules.observation import ObservationMetadata
from modules.vehicle_ai.tools.base import ToolResult
from modules.vehicle_ai.tools.validation import valid_arguments
from modules.vehicle_ai.world import WorldStateStore, observation_from_metadata

if TYPE_CHECKING:
    from modules.vehicle_ai.context import ContextManager
    from modules.vehicle_ai.events import EventDetector
    from modules.vehicle_ai.integration import (
        CabinContextAdapter,
        DrivingContextAdapter,
    )


class RuntimeWorldMethods:
    """VehicleMindRuntime 的观测接入和技能确认兼容方法。"""

    context_manager: ContextManager
    event_detector: EventDetector
    cabin: CabinContextAdapter
    driving: DrivingContextAdapter
    sdk: Any
    agent: Any
    world_state_store: WorldStateStore
    skill_registry: Any
    action_lifecycle: Any
    safety_supervisor: Any
    mission_manager: Any
    proactive_mission_agent: Any

    def _process_changes(self, changes, *, observed_domain=None, at_ms=None): ...

    def _safety_guard(self, name, arguments, confirmation):
        """让旧 ToolRegistry 入口也经过 v1 SafetySupervisor。"""

        try:
            skill = self.skill_registry.get(name)
        except KeyError:
            return None
        if not valid_arguments(dict(arguments), skill.input_schema):
            return None
        world = self.world_state_store.current
        confirmed_world_version = None
        if confirmation is not None and hasattr(confirmation, "action_id"):
            record = self.action_lifecycle.get(confirmation.action_id)
            confirmed_world_version = (
                record.world_version if record is not None else world.world_version
            )
        decision = self.safety_supervisor.evaluate(
            skill,
            dict(arguments),
            world,
            confirmation=confirmation is not None,
            confirmed_world_version=confirmed_world_version,
        )
        if decision.allowed:
            return None
        return ToolResult(
            False,
            decision.message,
            error=decision.reason_code,
            data={"safe_stop": decision.safe_stop},
        )

    def _on_mission_event(self, event) -> None:
        self._bind_mission_execution_hooks()
        mission = self.proactive_mission_agent.on_event(event)
        if mission is not None:
            self.mission_manager.timeline(
                mission,
                "risk_event",
                payload={
                    "event_id": event.event_id,
                    "event_type": event.type.value,
                    "message": event.message,
                },
            )

    def _bind_mission_execution_hooks(self) -> None:
        self.mission_manager.bind_execution_hooks(
            cancel_execution=self._cancel_mission_execution,
            refresh_confirmation=self._refresh_mission_confirmation,
        )

    def _cancel_action_record(self, action_id: str | None) -> None:
        if action_id is None:
            return
        from modules.vehicle_ai.action import ActionStatus

        record = self.action_lifecycle.get(action_id)
        if record is None or record.status not in {
            ActionStatus.PLANNED,
            ActionStatus.PREPARED,
            ActionStatus.AWAITING_CONFIRMATION,
        }:
            return
        self.action_lifecycle.transition(action_id, ActionStatus.CANCELLED)

    def _pending_lifecycle_action_id(self, pending) -> str | None:
        finder = getattr(self.agent, "_find_robotics_action_id", None)
        if finder is not None:
            action_id = finder(pending)
            if action_id is not None:
                return action_id
        for record in self.action_lifecycle.records():
            if (
                record.skill_name == pending.tool_name
                and record.parameters == dict(pending.arguments)
                and record.status.value == "AWAITING_CONFIRMATION"
            ):
                return record.action_id
        return None

    def _cancel_mission_execution(self, mission) -> None:
        """取消 Mission 时撤销尚未派发的动作和会话确认。"""

        graph = mission.metadata.get("task_graph", {})
        action_ids = {
            step.get("action_id")
            for step in graph.get("steps", [])
            if step.get("action_id")
        }
        pending = self.agent.pending_actions.get()
        if pending is not None:
            action_ids.add(self._pending_lifecycle_action_id(pending))
            self.agent.pending_actions.clear()
            mapping = getattr(self.agent, "_robotics_pending_actions", None)
            if mapping is not None:
                mapping.pop(pending.action_id, None)
        for action_id in action_ids:
            self._cancel_action_record(action_id)

    def _waiting_confirmation_step(self, mission):
        graph = mission.metadata.get("task_graph", {})
        for step in graph.get("steps", []):
            if step.get("status") == "AWAITING_CONFIRMATION":
                return step
        return None

    def _refresh_mission_confirmation(self, mission) -> None:
        """为过期或失配的 Mission 动作建立新的版本绑定确认。"""

        from modules.vehicle_ai.mission.models import MissionStatus

        if mission.status is not MissionStatus.WAITING_USER:
            return
        step = self._waiting_confirmation_step(mission)
        if step is None:
            return
        pending = self.agent.pending_actions.get()
        action_id = step.get("action_id")
        action = self.action_lifecycle.get(action_id) if action_id else None
        current_version = self.world_state_store.current.world_version
        now_ms = int(time.time() * 1000)
        is_current = (
            pending is not None
            and pending.tool_name == step.get("skill_name")
            and dict(pending.arguments) == step.get("parameters", {})
            and action is not None
            and action.world_version == current_version
            and (
                action.confirmation_expires_at_ms is None
                or now_ms < action.confirmation_expires_at_ms
            )
        )
        if is_current:
            return

        if pending is not None:
            self._cancel_action_record(self._pending_lifecycle_action_id(pending))
            self.agent.pending_actions.clear()
            mapping = getattr(self.agent, "_robotics_pending_actions", None)
            if mapping is not None:
                mapping.pop(pending.action_id, None)
        self._cancel_action_record(action_id)
        self.agent.confirmations.stage(
            str(step["skill_name"]),
            dict(step.get("parameters", {})),
            user_intent=mission.goal,
            display_text=f"确认执行技能：{step['skill_name']}",
        )
        replacement = self.agent.pending_actions.get()
        if replacement is None:
            return
        register = getattr(self.agent, "_register_robotics_pending", None)
        replacement_action_id = register(replacement) if register is not None else None
        if replacement_action_id is None:
            return
        reason = (
            "WORLD_VERSION_CHANGED_RECONFIRM_REQUIRED"
            if action is not None and action.world_version != current_version
            else "CONFIRMATION_EXPIRED_RECONFIRM_REQUIRED"
        )
        self.mission_manager.update_confirmation_action(
            mission.mission_id,
            replacement_action_id,
            reason=reason,
        )

    def start_mission(self, mission):
        """把已接受 Mission 交给现有 TaskGraphExecutor。"""
        from modules.vehicle_ai.task import (
            TaskGraphExecutor,
            TaskPlanner,
            TaskStatus,
            TaskStepStatus,
        )
        from modules.vehicle_ai.mission.models import MissionStatus

        if mission.status is not MissionStatus.RUNNING:
            return self.mission_manager.get(mission.mission_id) or mission
        pending_before_start = self.agent.pending_actions.get()
        if pending_before_start is not None:
            return self.mission_manager.get(mission.mission_id) or mission

        if mission.mission_type == "ComfortMission":
            target = float(mission.metadata.get("target_temperature_c", 24.0))
            task = TaskPlanner().comfort_task(target)
        else:
            task = TaskPlanner().rest_area_task()
        task.task_id = mission.task_id or task.task_id
        executor = TaskGraphExecutor(
            self.skill_registry,
            self.skill_executor,
            self.safety_supervisor,
            self.action_lifecycle,
            self.execution_monitor,
            self.world_state_store,
            confirmation_stage=self.stage_skill_confirmation,
            confirmation_grant=self.consume_skill_confirmation,
            arbitrator=self.mission_manager.arbitrator,
            mission_id=mission.mission_id,
        )
        result = executor.run(task, user_intent=mission.goal)
        pending = self.agent.pending_actions.get()
        candidates = (
            result.last_result.data.get("candidates", [])
            if result.last_result is not None
            else []
        )
        if (
            result.task.status.value == "AWAITING_CONFIRMATION"
            and pending is not None
            and pending.tool_name == "start_navigation"
            and not pending.arguments.get("poi_id")
            and candidates
        ):
            self._cancel_action_record(self._pending_lifecycle_action_id(pending))
            self.agent.pending_actions.clear()
            task.step("start_navigation").parameters = {
                "poi_id": candidates[0]["poi_id"]
            }
            task.step("start_navigation").action_id = None
            task.step("start_navigation").status = TaskStepStatus.PENDING
            task.status = TaskStatus.PLANNED
            result = executor.run(task, user_intent=mission.goal)
        updated = self.mission_manager.update_task(mission.mission_id, result.task)
        updated.metadata["execution_evidence"] = {
            "actions": result.actions[-20:],
            "safety_decisions": result.safety_decisions[-20:],
            "last_result": (
                result.last_result.to_dict() if result.last_result is not None else None
            ),
        }
        self.mission_manager.store.save(updated)
        updated.metadata["last_result"] = (
            result.last_result.to_dict() if result.last_result is not None else None
        )
        self.mission_manager.store.save(updated)
        if result.task.status.value == "AWAITING_CONFIRMATION":
            updated = self.mission_manager.transition(
                mission.mission_id,
                MissionStatus.WAITING_USER,
                reason="CONFIRMATION_REQUIRED",
                user_intervention_required=True,
            )
        elif result.task.status.value == "COMPLETED":
            updated = self.mission_manager.transition(
                mission.mission_id,
                MissionStatus.SUCCEEDED,
                reason="MISSION_COMPLETED",
            )
        elif result.task.status.value == "OUTCOME_UNKNOWN":
            updated = self.mission_manager.transition(
                mission.mission_id,
                MissionStatus.WAITING_USER,
                reason="OUTCOME_UNKNOWN",
                user_intervention_required=True,
            )
        elif result.task.status.value in {"FAILED", "SAFE_STOPPED"}:
            updated = self.mission_manager.transition(
                mission.mission_id,
                MissionStatus.FAILED,
                reason=result.task.reason or result.task.status.value,
                user_intervention_required=True,
            )
        return updated

    def accept_mission(self, mission_id: str):
        self._bind_mission_execution_hooks()
        before = self.mission_manager.get(mission_id)
        mission = self.mission_manager.accept(mission_id)
        if (
            before is not None
            and before.status.value == "PROPOSED"
            and mission.mission_type in {"RestStopMission", "ComfortMission"}
        ):
            mission = self.start_mission(mission)
        return mission

    def execute_comfort_mission(
        self, target_temperature_c: float, *, user_intent: str = ""
    ) -> ToolResult:
        """执行用户明确请求的 ComfortMission，并返回最后一次技能结果。"""

        mission = self.mission_manager.create_explicit_comfort_mission(
            target_temperature_c, user_intent=user_intent
        )
        if mission.status.value == "PROPOSED":
            mission = self.mission_manager.accept(mission.mission_id)
        if mission.status.value != "RUNNING":
            return ToolResult(
                False,
                "ComfortMission 当前无法开始。",
                error=mission.reason or "MISSION_NOT_RUNNABLE",
                data={"mission_id": mission.mission_id},
            )
        updated = self.start_mission(mission)
        last_result = updated.metadata.get("last_result")
        if not isinstance(last_result, dict):
            return ToolResult(
                False,
                "ComfortMission 未产生执行结果。",
                error=updated.reason or "MISSION_TASK_FAILED",
                data={"mission_id": updated.mission_id},
            )
        result = ToolResult(
            bool(last_result.get("success")),
            str(last_result.get("message", "")),
            data=dict(last_result.get("data", {})),
            error=last_result.get("error"),
        )
        result.data["mission_id"] = updated.mission_id
        return result

    def _refresh_waiting_mission_after_world_update(self) -> None:
        for mission in self.mission_manager.active():
            if mission.status.value == "WAITING_USER":
                self._refresh_mission_confirmation(mission)

    def _ingest_world_observation(
        self,
        metadata: ObservationMetadata | None,
        *,
        source: str,
        domain: str,
        payload: dict,
        at_ms: int | None = None,
        sensor_id: str | None = None,
        model_id: str | None = None,
    ) -> None:
        """把观测写入 WorldState，兼容旧测试构造的轻量 Runtime。"""

        if not hasattr(self, "world_state_store"):
            self.world_state_store = WorldStateStore()
        envelope = observation_from_metadata(
            metadata,
            payload,
            source=source,
            receive_timestamp_ms=at_ms,
            sensor_id=sensor_id,
            model_id=model_id,
        )
        self.world_state_store.ingest(
            envelope,
            domain=domain,
            payload=payload,
            now_ms=at_ms,
        )

    def update_cabin(
        self,
        metadata: ObservationMetadata | None = None,
        at_ms: int | None = None,
        world_payload: dict | None = None,
        **kwargs,
    ):
        payload = dict(world_payload or kwargs)
        self._ingest_world_observation(
            metadata,
            source="cabin_perception",
            domain="driver",
            payload=payload,
            at_ms=at_ms,
            sensor_id="cabin_camera",
            model_id="mediapipe_face_landmarker",
        )
        if metadata is not None and not metadata.valid:
            self.context_manager.mark_invalid_observation("driver", metadata)
            self.event_detector.invalidate_observation("driver")
            return []
        changes = self.cabin.update(observation=metadata, **kwargs)
        result = self._process_changes(changes, observed_domain="driver", at_ms=at_ms)
        self._refresh_waiting_mission_after_world_update()
        return result

    def update_driving(
        self,
        metadata: ObservationMetadata | None = None,
        at_ms: int | None = None,
        world_payload: dict | None = None,
        **kwargs,
    ):
        payload = dict(world_payload or kwargs)
        self._ingest_world_observation(
            metadata,
            source="driving_perception",
            domain="road",
            payload=payload,
            at_ms=at_ms,
            sensor_id="road_camera",
            model_id="yolopv2_onnx",
        )
        if metadata is not None and not metadata.valid:
            self.context_manager.mark_invalid_observation("road", metadata)
            self.event_detector.invalidate_observation("road")
            return []
        changes = self.driving.update(observation=metadata, **kwargs)
        result = self._process_changes(changes, observed_domain="road", at_ms=at_ms)
        self._refresh_waiting_mission_after_world_update()
        return result

    def update_vehicle(
        self,
        metadata: ObservationMetadata | None = None,
        world_payload: dict | None = None,
        **kwargs,
    ):
        payload = dict(world_payload or kwargs)
        self._ingest_world_observation(
            metadata,
            source="vehicle_state",
            domain="vehicle",
            payload=payload,
            sensor_id="vehicle_state",
        )
        if metadata is not None and not metadata.valid:
            self.context_manager.mark_invalid_observation("vehicle", metadata)
            return []
        if self.sdk is not None:
            from modules.vehicle_ai.tools.cockpit import sync_cockpit

            if set(kwargs) - {"speed_kmh", "gear"}:
                raise ValueError("SDK 模式只接收车速与挡位观测；设备设置请通过工具执行")
            if kwargs:
                self.sdk.ingest("vehicle", kwargs)
            result = self._process_changes(sync_cockpit(self.sdk, self.context_manager))
            self._refresh_waiting_mission_after_world_update()
            return result
        changes = self.context_manager.update_vehicle(observation=metadata, **kwargs)
        result = self._process_changes(changes)
        self._refresh_waiting_mission_after_world_update()
        return result

    def stage_skill_confirmation(
        self, skill_name: str, parameters: dict, user_intent: str = ""
    ) -> None:
        """为 TaskGraph 的技能动作复用现有 PendingAction 确认门。"""

        self.agent.confirmations.stage(
            skill_name,
            parameters,
            user_intent=user_intent,
            display_text=f"确认执行技能：{skill_name}",
        )

    def consume_skill_confirmation(
        self, skill_name: str, parameters: dict, user_intent: str = ""
    ):
        """消费与技能参数匹配的确认，并返回一次性执行凭据。"""

        pending = self.agent.pending_actions.get()
        if (
            pending is None
            or pending.tool_name != skill_name
            or dict(pending.arguments) != parameters
        ):
            self.stage_skill_confirmation(skill_name, parameters, user_intent)
            pending = self.agent.pending_actions.get()
        if pending is None:
            return None
        grant, _ = self.agent.confirmations.consume_grant(pending.action_id)
        return grant
