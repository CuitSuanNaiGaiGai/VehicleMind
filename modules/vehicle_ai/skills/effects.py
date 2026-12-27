from __future__ import annotations

from typing import Any

from modules.vehicle_ai.tools.base import ToolResult
from modules.vehicle_ai.world.state import WorldState


def apply_vehicle_result(
    state: WorldState, _: dict[str, Any], result: ToolResult
) -> None:
    """把工具明确返回的兼容车况字段写入 WorldState。"""

    data = result.data
    if not isinstance(data, dict):
        return
    for field in (
        "speed_kmh",
        "gear",
        "navigation_state",
        "navigation_destination_id",
        "navigation_destination",
        "media_playing",
        "media_title",
        "volume",
        "target_temperature_c",
        "ac_enabled",
        "driver_window_open",
    ):
        if field in data:
            state.vehicle[field] = data[field]
