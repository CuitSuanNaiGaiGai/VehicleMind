from __future__ import annotations

import math

from copy import deepcopy
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ObservationEnvelope:
    """跨感知域统一使用的观测封装。"""

    source: str
    sensor_id: str | None
    model_id: str | None
    model_version: str | None
    sequence: int | None
    frame_id: str | None
    capture_timestamp_ms: int
    receive_timestamp_ms: int
    confidence: float | None
    valid: bool
    quality_reason: str | None
    payload: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be nonempty")
        for name in ("capture_timestamp_ms", "receive_timestamp_ms"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.sequence is not None and (
            type(self.sequence) is not int or self.sequence < 0
        ):
            raise ValueError("sequence must be null or a nonnegative integer")
        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(
                self.confidence, int | float
            ):
                raise TypeError("confidence must be numeric or null")
            if (
                not math.isfinite(float(self.confidence))
                or not 0 <= self.confidence <= 1
            ):
                raise ValueError("confidence must be finite and within [0, 1]")
        if type(self.valid) is not bool:
            raise TypeError("valid must be a boolean")
        if not isinstance(self.payload, dict):
            raise TypeError("payload must be a dictionary")
        object.__setattr__(self, "payload", deepcopy(self.payload))

    def to_dict(self) -> dict[str, Any]:
        """返回可序列化的独立副本。"""

        return {
            "source": self.source,
            "sensor_id": self.sensor_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "sequence": self.sequence,
            "frame_id": self.frame_id,
            "capture_timestamp_ms": self.capture_timestamp_ms,
            "receive_timestamp_ms": self.receive_timestamp_ms,
            "confidence": self.confidence,
            "valid": self.valid,
            "quality_reason": self.quality_reason,
            "payload": deepcopy(self.payload),
        }
