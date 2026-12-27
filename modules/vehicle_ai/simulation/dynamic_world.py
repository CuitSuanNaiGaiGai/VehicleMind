from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DynamicWorld:
    """可重放的轻量动态环境状态。"""

    seed: int = 1
    simulation_time_ms: int = 0
    speed_kmh: float = 0.0
    gear: str = "P"
    driver_risk: str = "LOW"
    road_entities: list[dict] = field(default_factory=list)

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("seconds must be nonnegative")
        self.simulation_time_ms += int(seconds * 1000)

    def set_vehicle(self, *, speed_kmh: float, gear: str) -> None:
        self.speed_kmh = speed_kmh
        self.gear = gear

    def set_driver_risk(self, risk: str) -> None:
        self.driver_risk = risk

    def set_road_entities(self, entities: list[dict]) -> None:
        self.road_entities = [dict(item) for item in entities]
