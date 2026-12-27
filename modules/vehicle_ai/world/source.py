from __future__ import annotations

import time

from typing import Any

from modules.observation import ObservationMetadata
from modules.vehicle_ai.world.observation import ObservationEnvelope


def observation_from_metadata(
    metadata: ObservationMetadata | None,
    payload: dict[str, Any],
    *,
    source: str,
    receive_timestamp_ms: int | None = None,
    sensor_id: str | None = None,
    model_id: str | None = None,
    model_version: str | None = None,
    frame_id: str | None = None,
    quality_reason: str | None = None,
) -> ObservationEnvelope:
    """把现有感知 metadata 转换成统一观测封装。"""

    if metadata is None:
        now = (
            int(time.time() * 1000)
            if receive_timestamp_ms is None
            else receive_timestamp_ms
        )
        return ObservationEnvelope(
            source=source,
            sensor_id=sensor_id,
            model_id=model_id,
            model_version=model_version,
            sequence=None,
            frame_id=frame_id,
            capture_timestamp_ms=now,
            receive_timestamp_ms=now,
            confidence=None,
            valid=True,
            quality_reason=quality_reason,
            payload=payload,
        )
    return ObservationEnvelope(
        source=source,
        sensor_id=sensor_id,
        model_id=model_id,
        model_version=model_version,
        sequence=metadata.sequence,
        frame_id=frame_id,
        capture_timestamp_ms=metadata.timestamp_ms,
        receive_timestamp_ms=(
            int(time.time() * 1000)
            if receive_timestamp_ms is None
            else receive_timestamp_ms
        ),
        confidence=metadata.confidence,
        valid=metadata.valid,
        quality_reason=quality_reason,
        payload=payload,
    )
