from __future__ import annotations

from typing import Any

from modules.vehicle_ai.world.state import WorldState


def always(_: WorldState, __: dict[str, Any]) -> tuple[bool, str]:
    return True, "always allowed"


def vehicle_parked(state: WorldState, _: dict[str, Any]) -> tuple[bool, str]:
    speed = state.vehicle.get("speed_kmh", 0)
    gear = state.vehicle.get("gear", "P")
    if speed == 0 and str(gear) in {"P", "UNKNOWN"}:
        return True, "vehicle is parked"
    return False, "vehicle must be parked"


def source_fresh(source: str):
    def check(state: WorldState, _: dict[str, Any]) -> tuple[bool, str]:
        if source in state.stale_sources:
            return False, f"source is stale: {source}"
        return True, f"source is fresh: {source}"

    return check
