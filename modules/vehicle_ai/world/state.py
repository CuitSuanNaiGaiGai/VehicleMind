from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from modules.vehicle_ai.world.conflicts import StateConflict
from modules.vehicle_ai.world.entities import RoadEntity


@dataclass
class WorldState:
    """版本化的当前世界状态投影。"""

    world_version: int = 0
    updated_at_ms: int = 0
    driver: dict[str, Any] = field(default_factory=dict)
    vehicle: dict[str, Any] = field(default_factory=dict)
    road: dict[str, Any] = field(default_factory=dict)
    road_entities: list[RoadEntity] = field(default_factory=list)
    navigation: dict[str, Any] = field(default_factory=dict)
    active_events: list[dict[str, Any]] = field(default_factory=list)
    stale_sources: list[str] = field(default_factory=list)
    invalid_sources: list[str] = field(default_factory=list)
    conflicts: list[StateConflict] = field(default_factory=list)

    def clone(self) -> WorldState:
        return deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_version": self.world_version,
            "updated_at_ms": self.updated_at_ms,
            "driver": deepcopy(self.driver),
            "vehicle": deepcopy(self.vehicle),
            "road": deepcopy(self.road),
            "road_entities": [entity.to_dict() for entity in self.road_entities],
            "navigation": deepcopy(self.navigation),
            "active_events": deepcopy(self.active_events),
            "stale_sources": list(self.stale_sources),
            "invalid_sources": list(self.invalid_sources),
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
        }
