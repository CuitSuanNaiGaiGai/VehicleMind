from __future__ import annotations

from modules.vehicle_ai.events.events import VehicleEvent
from modules.vehicle_ai.mission.manager import MissionManager
from modules.vehicle_ai.mission.policies import MissionEventPolicy


class ProactiveMissionAgent:
    """事件到 Mission 提案的确定性入口。"""

    def __init__(
        self,
        manager: MissionManager,
        policy: MissionEventPolicy | None = None,
    ) -> None:
        self.manager = manager
        self.policy = policy or MissionEventPolicy()

    def on_event(self, event: VehicleEvent):
        proposal = self.policy.propose(event, self.manager.active())
        if proposal is None:
            return None
        return self.manager.create_proposal(
            proposal,
            trigger_event_id=event.event_id,
            metadata={
                "event_type": event.type.value,
                "event_priority": event.priority.value,
            },
        )
