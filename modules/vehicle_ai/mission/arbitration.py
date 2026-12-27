from __future__ import annotations

from dataclasses import dataclass

from modules.vehicle_ai.mission.models import (
    Mission,
    MissionStatus,
    MissionTimelineEvent,
)
from modules.vehicle_ai.mission.store import MissionStore
from modules.vehicle_ai.world.store import WorldStateStore


@dataclass(frozen=True)
class MissionPriority:
    name: str
    value: int


PRIORITY_CLASSES = {
    "SAFETY": 600,
    "DRIVER_STATE": 500,
    "VEHICLE_CONTROL": 400,
    "NAVIGATION": 300,
    "COMFORT": 200,
    "MEDIA": 100,
}

EXECUTING_STATUSES = {
    MissionStatus.ACCEPTED,
    MissionStatus.RUNNING,
    MissionStatus.RECOVERING,
    MissionStatus.WAITING_USER,
    MissionStatus.PAUSED,
}


class MissionArbitrator:
    """在 Mission 切换边界上执行优先级、阻塞和恢复规则。"""

    def __init__(self, store: MissionStore, world_store: WorldStateStore) -> None:
        self.store = store
        self.world_store = world_store

    @staticmethod
    def priority(mission: Mission) -> MissionPriority:
        category = str(mission.metadata.get("priority_class", "")).upper()
        if not category:
            category = {
                "RestStopMission": "DRIVER_STATE",
                "SafetyMission": "SAFETY",
                "VehicleControlMission": "VEHICLE_CONTROL",
                "NavigationMission": "NAVIGATION",
                "ComfortMission": "COMFORT",
                "MediaMission": "MEDIA",
            }.get(mission.mission_type, "")
        if category in PRIORITY_CLASSES:
            return MissionPriority(category, PRIORITY_CLASSES[category])
        return MissionPriority("CUSTOM", mission.priority)

    def queued(self) -> list[Mission]:
        missions = [
            mission
            for mission in self.store.list()
            if mission.status in EXECUTING_STATUSES
            or mission.status in {MissionStatus.PROPOSED, MissionStatus.BLOCKED}
        ]
        return sorted(
            missions,
            key=lambda item: (
                self.priority(item).value,
                item.priority,
                -item.created_at_ms,
            ),
            reverse=True,
        )

    def blocker_for(self, mission: Mission) -> Mission | None:
        target_priority = self.priority(mission).value
        contenders = [
            item
            for item in self.store.list()
            if item.mission_id != mission.mission_id
            and item.status in EXECUTING_STATUSES
            and self.priority(item).value > target_priority
        ]
        return max(contenders, key=lambda item: self.priority(item).value, default=None)

    def admit(self, mission: Mission) -> bool:
        blocker = self.blocker_for(mission)
        if blocker is not None:
            self._block(
                mission,
                reason="HIGHER_PRIORITY_MISSION",
                blocker_id=blocker.mission_id,
            )
            return False
        self._preempt_lower_priority(mission)
        return True

    def can_execute(self, mission_id: str) -> bool:
        mission = self.store.get(mission_id)
        if mission is None or mission.status not in {
            MissionStatus.ACCEPTED,
            MissionStatus.RUNNING,
            MissionStatus.RECOVERING,
            MissionStatus.WAITING_USER,
        }:
            return False
        return self.blocker_for(mission) is None

    def unblock_ready(self) -> list[Mission]:
        updated: list[Mission] = []
        for mission in self.store.list(statuses={MissionStatus.BLOCKED}):
            if self.blocker_for(mission) is not None:
                continue
            mission.status = MissionStatus.PAUSED
            mission.reason = "HIGHER_PRIORITY_MISSION_COMPLETED"
            mission.updated_at_ms = self.world_store.current.updated_at_ms
            self.store.save(mission)
            self._timeline(mission, "mission_unblocked")
            updated.append(mission)
        return updated

    def _preempt_lower_priority(self, mission: Mission) -> None:
        priority = self.priority(mission).value
        for lower in self.store.list():
            if (
                lower.mission_id != mission.mission_id
                and lower.status in EXECUTING_STATUSES
                and self.priority(lower).value < priority
            ):
                self._block(
                    lower,
                    reason="PREEMPTED_BY_HIGHER_PRIORITY",
                    blocker_id=mission.mission_id,
                )

    def _block(self, mission: Mission, *, reason: str, blocker_id: str) -> None:
        mission.status = MissionStatus.BLOCKED
        mission.reason = reason
        mission.updated_at_ms = self.world_store.current.updated_at_ms
        mission.metadata["blocked_by_mission_id"] = blocker_id
        self.store.save(mission)
        self._timeline(
            mission,
            "mission_blocked",
            payload={"reason": reason, "blocked_by_mission_id": blocker_id},
        )

    def _timeline(self, mission: Mission, event_type: str, payload=None) -> None:
        self.store.append_timeline(
            MissionTimelineEvent.create(
                mission.mission_id,
                event_type,
                source="mission_arbitrator",
                world_version=self.world_store.current.world_version,
                payload=payload or {},
            )
        )
