from __future__ import annotations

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

    def start_mission(self, mission):
        """把已接受 Mission 交给现有 TaskGraphExecutor。"""
        from modules.vehicle_ai.task import (
            TaskGraphExecutor,
            TaskPlanner,
            TaskStatus,
            TaskStepStatus,
        )
        from modules.vehicle_ai.mission.models import MissionStatus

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
            self.agent.pending_actions.clear()
            task.step("start_navigation").parameters = {
                "poi_id": candidates[0]["poi_id"]
            }
            task.step("start_navigation").action_id = None
            task.step("start_navigation").status = TaskStepStatus.PENDING
            task.status = TaskStatus.PLANNED
            result = executor.run(task, user_intent=mission.goal)
        updated = self.mission_manager.update_task(mission.mission_id, result.task)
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
        return updated

    def accept_mission(self, mission_id: str):
        mission = self.mission_manager.accept(mission_id)
        if mission.mission_type == "RestStopMission":
            mission = self.start_mission(mission)
        return mission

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
        return self._process_changes(changes, observed_domain="driver", at_ms=at_ms)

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
        return self._process_changes(changes, observed_domain="road", at_ms=at_ms)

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
            return self._process_changes(sync_cockpit(self.sdk, self.context_manager))
        changes = self.context_manager.update_vehicle(observation=metadata, **kwargs)
        return self._process_changes(changes)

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
