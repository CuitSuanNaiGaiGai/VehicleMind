from __future__ import annotations

from dataclasses import dataclass, field

from modules.vehicle_ai.events.events import EventType, VehicleEvent
from modules.vehicle_ai.mission.models import Mission, MissionStatus


@dataclass(frozen=True)
class MissionProposal:
    mission_type: str
    goal: str
    priority: int
    reason: str
    metadata: dict = field(default_factory=dict)


class MissionEventPolicy:
    """把语义事件映射为去重后的 Mission 提案。"""

    def __init__(self, *, cooldown_ms: int = 60_000) -> None:
        self.cooldown_ms = cooldown_ms

    def propose(
        self,
        event: VehicleEvent,
        existing: list[Mission],
    ) -> MissionProposal | None:
        active_types = {
            mission.mission_type
            for mission in existing
            if mission.status
            in {
                MissionStatus.CREATED,
                MissionStatus.PROPOSED,
                MissionStatus.ACCEPTED,
                MissionStatus.RUNNING,
                MissionStatus.PAUSED,
                MissionStatus.BLOCKED,
                MissionStatus.WAITING_USER,
                MissionStatus.RECOVERING,
            }
        }
        if event.type is EventType.HIGH_RISK_DETECTED:
            if "RestStopMission" in active_types:
                return None
            return MissionProposal(
                mission_type="RestStopMission",
                goal="疲劳风险下寻找休息地点并在确认后导航",
                priority=100,
                reason="检测到持续高驾驶风险",
            )
        if event.type is EventType.CABIN_TEMPERATURE_UNCOMFORTABLE:
            if "ComfortMission" in active_types:
                return None
            temperature = float(event.data.get("temperature_c", 24))
            target = 24 if temperature > 28 else 22
            return MissionProposal(
                mission_type="ComfortMission",
                goal="将车内温度调整到舒适范围",
                priority=50,
                reason="车内温度超出舒适范围",
                metadata={
                    "target_temperature_c": target,
                    "preferred_temperature_c": target,
                    "preference_source": "comfort_policy",
                },
            )
        if event.type is EventType.DRIVER_RISK_CHANGED:
            if (
                event.data.get("new_risk") == "HIGH"
                and "RestStopMission" not in active_types
            ):
                return MissionProposal(
                    mission_type="RestStopMission",
                    goal="驾驶风险升高，准备休息地点建议",
                    priority=90,
                    reason="驾驶员风险状态升高",
                )
        return None
