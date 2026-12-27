from __future__ import annotations

import time

from collections.abc import Callable
from typing import Any

from modules.vehicle_ai.mission.models import (
    Mission,
    MissionStatus,
    MissionTimelineEvent,
)
from modules.vehicle_ai.mission.policies import MissionProposal
from modules.vehicle_ai.mission.store import MissionStore
from modules.vehicle_ai.task import TaskPlanner
from modules.vehicle_ai.world.store import WorldStateStore


class MissionManager:
    """Mission 生命周期、持久化和用户命令入口。"""

    _TRANSITIONS: dict[MissionStatus, set[MissionStatus]] = {
        MissionStatus.CREATED: {MissionStatus.PROPOSED, MissionStatus.CANCELLED},
        MissionStatus.PROPOSED: {
            MissionStatus.ACCEPTED,
            MissionStatus.CANCELLED,
            MissionStatus.EXPIRED,
        },
        MissionStatus.ACCEPTED: {
            MissionStatus.RUNNING,
            MissionStatus.PAUSED,
            MissionStatus.CANCELLED,
        },
        MissionStatus.RUNNING: {
            MissionStatus.PAUSED,
            MissionStatus.BLOCKED,
            MissionStatus.WAITING_USER,
            MissionStatus.RECOVERING,
            MissionStatus.SUCCEEDED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
            MissionStatus.EXPIRED,
        },
        MissionStatus.PAUSED: {
            MissionStatus.RUNNING,
            MissionStatus.WAITING_USER,
            MissionStatus.CANCELLED,
            MissionStatus.EXPIRED,
        },
        MissionStatus.BLOCKED: {
            MissionStatus.RUNNING,
            MissionStatus.WAITING_USER,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
        },
        MissionStatus.WAITING_USER: {
            MissionStatus.WAITING_USER,
            MissionStatus.RUNNING,
            MissionStatus.RECOVERING,
            MissionStatus.SUCCEEDED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
        },
        MissionStatus.RECOVERING: {
            MissionStatus.RUNNING,
            MissionStatus.WAITING_USER,
            MissionStatus.SUCCEEDED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
        },
        MissionStatus.SUCCEEDED: set(),
        MissionStatus.FAILED: set(),
        MissionStatus.CANCELLED: set(),
        MissionStatus.EXPIRED: set(),
    }

    def __init__(self, store: MissionStore, world_store: WorldStateStore) -> None:
        self.store = store
        self.world_store = world_store
        self._cancel_execution_hook: Callable[[Mission], None] | None = None
        self._refresh_confirmation_hook: Callable[[Mission], None] | None = None

    def bind_execution_hooks(
        self,
        *,
        cancel_execution: Callable[[Mission], None] | None = None,
        refresh_confirmation: Callable[[Mission], None] | None = None,
    ) -> None:
        """绑定运行时动作钩子，避免 Mission 层直接依赖 Agent。"""

        self._cancel_execution_hook = cancel_execution
        self._refresh_confirmation_hook = refresh_confirmation

    def create_proposal(
        self,
        proposal: MissionProposal,
        *,
        trigger_event_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Mission:
        now = int(time.time() * 1000)
        mission = Mission(
            mission_type=proposal.mission_type,
            goal=proposal.goal,
            status=MissionStatus.PROPOSED,
            priority=proposal.priority,
            created_at_ms=now,
            updated_at_ms=now,
            trigger_event_id=trigger_event_id,
            recovery_budget=1,
            metadata={
                "proposal_reason": proposal.reason,
                **proposal.metadata,
                **(metadata or {}),
            },
        )
        if proposal.mission_type == "RestStopMission":
            task = TaskPlanner().rest_area_task()
            mission.task_id = task.task_id
            mission.metadata["task_graph"] = task.to_dict()
        elif proposal.mission_type == "ComfortMission":
            preferred = self.world_store.current.vehicle.get("target_temperature_c")
            if isinstance(preferred, (int, float)) and 16 <= preferred <= 30:
                mission.metadata["preferred_temperature_c"] = preferred
                mission.metadata["preference_source"] = "current_cockpit_target"
            target = mission.metadata.get("target_temperature_c", preferred)
            if not isinstance(target, (int, float)) or not 16 <= target <= 30:
                target = 24.0
            task = TaskPlanner().comfort_task(float(target))
            mission.task_id = task.task_id
            mission.metadata["target_temperature_c"] = float(target)
            mission.metadata["task_graph"] = task.to_dict()
        self.store.save(mission)
        self.timeline(mission, "mission_proposed", payload={"reason": proposal.reason})
        return mission

    def create_explicit_comfort_mission(
        self, target_temperature_c: float, *, user_intent: str = ""
    ) -> Mission:
        """把用户明确的调温请求登记为舒适任务候选。"""

        target = float(target_temperature_c)
        if not 16 <= target <= 30:
            raise ValueError("comfort target temperature must be between 16 and 30")
        for mission in self.active():
            if (
                mission.mission_type == "ComfortMission"
                and mission.metadata.get("target_temperature_c") == target
            ):
                return mission
        return self.create_proposal(
            MissionProposal(
                mission_type="ComfortMission",
                goal="按用户请求调整车内温度并验证空调状态",
                priority=50,
                reason="用户明确请求调整温度",
                metadata={
                    "target_temperature_c": target,
                    "request_source": "user",
                },
            ),
            metadata={"user_intent": user_intent},
        )

    def get(self, mission_id: str) -> Mission | None:
        return self.store.get(mission_id)

    def active(self) -> list[Mission]:
        return self.store.list(
            statuses={
                MissionStatus.CREATED,
                MissionStatus.PROPOSED,
                MissionStatus.ACCEPTED,
                MissionStatus.RUNNING,
                MissionStatus.PAUSED,
                MissionStatus.BLOCKED,
                MissionStatus.WAITING_USER,
                MissionStatus.RECOVERING,
            }
        )

    def transition(
        self,
        mission_id: str,
        status: MissionStatus,
        *,
        reason: str | None = None,
        user_intervention_required: bool | None = None,
    ) -> Mission:
        mission = self.store.get(mission_id)
        if mission is None:
            raise KeyError(f"unknown mission: {mission_id}")
        if mission.status is status:
            if reason is not None:
                mission.reason = reason
            if user_intervention_required is not None:
                mission.user_intervention_required = user_intervention_required
            mission.updated_at_ms = int(time.time() * 1000)
            self.store.save(mission)
            return mission
        if status not in self._TRANSITIONS[mission.status]:
            raise ValueError(f"invalid mission transition {mission.status} -> {status}")
        if (
            status
            in {
                MissionStatus.SUCCEEDED,
                MissionStatus.FAILED,
                MissionStatus.CANCELLED,
                MissionStatus.EXPIRED,
            }
            and self._cancel_execution_hook is not None
        ):
            self._cancel_execution_hook(mission)
        mission.status = status
        mission.updated_at_ms = int(time.time() * 1000)
        mission.reason = reason
        if user_intervention_required is not None:
            mission.user_intervention_required = user_intervention_required
        self.store.save(mission)
        self.timeline(
            mission,
            f"mission_{status.value.lower()}",
            payload={"reason": reason} if reason else {},
        )
        return mission

    def accept(self, mission_id: str) -> Mission:
        mission = self.store.get(mission_id)
        if mission is None:
            raise KeyError(f"unknown mission: {mission_id}")
        if mission.status is not MissionStatus.PROPOSED:
            return mission
        mission = self.transition(
            mission_id, MissionStatus.ACCEPTED, reason="USER_ACCEPTED"
        )
        return self.transition(
            mission.mission_id, MissionStatus.RUNNING, reason="MISSION_STARTED"
        )

    def pause(self, mission_id: str) -> Mission:
        mission = self.store.get(mission_id)
        if mission is None:
            raise KeyError(f"unknown mission: {mission_id}")
        if mission.status in {
            MissionStatus.SUCCEEDED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
            MissionStatus.EXPIRED,
        }:
            return mission
        return self.transition(mission_id, MissionStatus.PAUSED, reason="USER_PAUSED")

    def resume(self, mission_id: str) -> Mission:
        mission = self.store.get(mission_id)
        if mission is None:
            raise KeyError(f"unknown mission: {mission_id}")
        if mission.status in {
            MissionStatus.SUCCEEDED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
            MissionStatus.EXPIRED,
        }:
            return mission
        if mission.status is MissionStatus.WAITING_USER:
            if self._refresh_confirmation_hook is not None:
                self._refresh_confirmation_hook(mission)
            refreshed = self.store.get(mission_id)
            confirmation_reason = (
                refreshed.reason
                if refreshed is not None and refreshed.reason is not None
                else "CONFIRMATION_REQUIRED"
            )
            return self.transition(
                mission_id,
                MissionStatus.WAITING_USER,
                reason=confirmation_reason,
                user_intervention_required=True,
            )
        if self.world_store.current.stale_sources:
            return self.transition(
                mission_id,
                MissionStatus.WAITING_USER,
                reason="WORLD_STATE_STALE",
                user_intervention_required=True,
            )
        return self.transition(mission_id, MissionStatus.RUNNING, reason="USER_RESUMED")

    def cancel(self, mission_id: str) -> Mission:
        mission = self.store.get(mission_id)
        if mission is None:
            raise KeyError(f"unknown mission: {mission_id}")
        if mission.status in {
            MissionStatus.SUCCEEDED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
            MissionStatus.EXPIRED,
        }:
            return mission
        return self.transition(
            mission_id, MissionStatus.CANCELLED, reason="USER_CANCELLED"
        )

    def update_task(self, mission_id: str, task) -> Mission:
        """保存 Mission 关联 TaskGraph 的最新步骤状态。"""

        mission = self.store.get(mission_id)
        if mission is None:
            raise KeyError(f"unknown mission: {mission_id}")
        if mission.status in {
            MissionStatus.SUCCEEDED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
            MissionStatus.EXPIRED,
        }:
            return mission
        mission.task_id = task.task_id
        mission.current_step_id = task.current_step
        mission.updated_at_ms = int(time.time() * 1000)
        mission.metadata["task_graph"] = task.to_dict()
        self.store.save(mission)
        self.timeline(
            mission,
            "task_state_update",
            step_id=task.current_step,
            payload={"task_status": task.status.value, "reason": task.reason},
        )
        return mission

    def update_confirmation_action(
        self,
        mission_id: str,
        action_id: str,
        *,
        reason: str = "CONFIRMATION_REQUIRED",
    ) -> Mission:
        """更新等待确认步骤的动作绑定，保留 Mission 任务进度。"""

        mission = self.store.get(mission_id)
        if mission is None:
            raise KeyError(f"unknown mission: {mission_id}")
        if mission.status in {
            MissionStatus.SUCCEEDED,
            MissionStatus.FAILED,
            MissionStatus.CANCELLED,
            MissionStatus.EXPIRED,
        }:
            return mission
        graph = mission.metadata.get("task_graph", {})
        for step in graph.get("steps", []):
            if step.get("status") == "AWAITING_CONFIRMATION":
                step["action_id"] = action_id
                break
        mission.metadata["task_graph"] = graph
        mission.reason = reason
        mission.user_intervention_required = True
        mission.updated_at_ms = int(time.time() * 1000)
        self.store.save(mission)
        self.timeline(
            mission,
            "confirmation_reissued",
            action_id=action_id,
            step_id=mission.current_step_id,
            payload={"reason": reason},
        )
        return mission

    def on_action_result(
        self, result, *, action_id: str | None = None
    ) -> Mission | None:
        """根据动作结果推进当前 Mission。"""

        candidates = [
            item
            for item in self.active()
            if item.status
            in {
                MissionStatus.RUNNING,
                MissionStatus.WAITING_USER,
                MissionStatus.RECOVERING,
            }
        ]
        mission = next(
            (item for item in candidates if self._action_belongs_to(item, action_id)),
            None,
        )
        if mission is None and action_id is None and len(candidates) == 1:
            mission = candidates[0]
        if mission is None:
            return None
        if result.success:
            updated = self.transition(
                mission.mission_id, MissionStatus.SUCCEEDED, reason="MISSION_COMPLETED"
            )
            self.timeline(
                updated,
                "action_succeeded",
                action_id=action_id,
                payload=result.to_dict(),
            )
            return updated
        if result.data.get("outcome_unknown"):
            updated = self.transition(
                mission.mission_id,
                MissionStatus.WAITING_USER,
                reason="OUTCOME_UNKNOWN",
                user_intervention_required=True,
            )
            self.timeline(
                updated,
                "action_outcome_unknown",
                action_id=action_id,
                payload=result.to_dict(),
            )
            return updated
        if result.error in {"TASK_NO_RESULT", "CONFIRMATION_REQUIRED"}:
            updated = self.transition(
                mission.mission_id,
                MissionStatus.WAITING_USER,
                reason="CONFIRMATION_REQUIRED",
                user_intervention_required=True,
            )
            self.timeline(
                updated,
                "confirmation_required",
                action_id=action_id,
                payload=result.to_dict(),
            )
            return updated
        if result.error == "POI_UNAVAILABLE":
            updated = self.transition(
                mission.mission_id, MissionStatus.RECOVERING, reason="REPLANNING"
            )
            self.timeline(
                updated,
                "replanning_started",
                action_id=action_id,
                payload=result.to_dict(),
            )
            return updated
        updated = self.transition(
            mission.mission_id,
            MissionStatus.FAILED,
            reason=result.error or "MISSION_ACTION_FAILED",
            user_intervention_required=True,
        )
        self.timeline(
            updated, "action_failed", action_id=action_id, payload=result.to_dict()
        )
        return updated

    @staticmethod
    def _action_belongs_to(mission: Mission, action_id: str | None) -> bool:
        if action_id is None:
            return False
        graph = mission.metadata.get("task_graph", {})
        return any(
            step.get("action_id") == action_id for step in graph.get("steps", [])
        )

    def timeline(
        self,
        mission: Mission,
        event_type: str,
        *,
        action_id: str | None = None,
        step_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> MissionTimelineEvent:
        event = MissionTimelineEvent.create(
            mission.mission_id,
            event_type,
            world_version=self.world_store.current.world_version,
            action_id=action_id,
            step_id=step_id,
            payload=payload,
        )
        return self.store.append_timeline(event)

    def handle_text(self, text: str) -> str | None:
        normalized = text.strip().casefold()
        active = self.active()
        mission = active[0] if active else None
        if normalized in {"查看当前任务", "当前任务", "查看任务"}:
            if mission is None:
                return "当前没有活动 Mission。"
            return f"当前 Mission：{mission.goal}，状态为 {mission.status.value}。"
        if mission is None:
            return None
        if (
            normalized in {"接受建议", "接受任务", "继续执行"}
            and mission.status is MissionStatus.PROPOSED
        ):
            self.accept(mission.mission_id)
            return f"已接受 Mission：{mission.goal}。"
        if normalized in {"拒绝建议", "拒绝任务", "暂时不要"}:
            if mission.status is MissionStatus.PROPOSED:
                self.cancel(mission.mission_id)
                return "已拒绝当前 Mission 建议。"
            return "当前 Mission 已经开始，无法按建议拒绝。"
        if normalized in {"暂停当前任务", "暂停任务"}:
            self.pause(mission.mission_id)
            return "当前 Mission 已暂停，不会继续发出新的写动作。"
        if normalized in {"恢复当前任务", "恢复任务"}:
            resumed = self.resume(mission.mission_id)
            return f"当前 Mission 状态：{resumed.status.value}。"
        if normalized in {"取消当前任务", "取消任务"}:
            self.cancel(mission.mission_id)
            return "当前 Mission 已取消，未执行步骤不会继续运行。"
        if normalized in {"为什么暂停", "为什么阻塞", "下一步做什么"}:
            return mission.reason or "当前 Mission 没有记录阻塞原因。"
        return None

    def view(self) -> dict[str, Any]:
        missions = self.store.list()
        active = self.active()
        current = active[0] if active else None
        timeline = self.store.timeline(current.mission_id) if current else []
        return {
            "active": current.to_dict() if current else None,
            "missions": [item.to_dict() for item in missions[:20]],
            "timeline": [event.to_dict() for event in timeline],
        }
