from __future__ import annotations

import time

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

    def __init__(self, store: MissionStore, world_store: WorldStateStore) -> None:
        self.store = store
        self.world_store = world_store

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
            metadata={"proposal_reason": proposal.reason, **(metadata or {})},
        )
        if proposal.mission_type == "RestStopMission":
            task = TaskPlanner().rest_area_task()
            mission.task_id = task.task_id
            mission.metadata["task_graph"] = task.to_dict()
        self.store.save(mission)
        self.timeline(mission, "mission_proposed", payload={"reason": proposal.reason})
        return mission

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
        mission = self.transition(
            mission_id, MissionStatus.ACCEPTED, reason="USER_ACCEPTED"
        )
        return self.transition(
            mission.mission_id, MissionStatus.RUNNING, reason="MISSION_STARTED"
        )

    def pause(self, mission_id: str) -> Mission:
        return self.transition(mission_id, MissionStatus.PAUSED, reason="USER_PAUSED")

    def resume(self, mission_id: str) -> Mission:
        if self.world_store.current.stale_sources:
            return self.transition(
                mission_id,
                MissionStatus.WAITING_USER,
                reason="WORLD_STATE_STALE",
                user_intervention_required=True,
            )
        return self.transition(mission_id, MissionStatus.RUNNING, reason="USER_RESUMED")

    def cancel(self, mission_id: str) -> Mission:
        return self.transition(
            mission_id, MissionStatus.CANCELLED, reason="USER_CANCELLED"
        )

    def update_task(self, mission_id: str, task) -> Mission:
        """保存 Mission 关联 TaskGraph 的最新步骤状态。"""

        mission = self.store.get(mission_id)
        if mission is None:
            raise KeyError(f"unknown mission: {mission_id}")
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

    def on_action_result(
        self, result, *, action_id: str | None = None
    ) -> Mission | None:
        """根据动作结果推进当前 Mission。"""

        mission = next(
            (
                item
                for item in self.active()
                if item.status
                in {
                    MissionStatus.RUNNING,
                    MissionStatus.WAITING_USER,
                    MissionStatus.RECOVERING,
                }
            ),
            None,
        )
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
