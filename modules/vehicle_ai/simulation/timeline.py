from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4


@dataclass(frozen=True)
class SimulationTimelineEvent:
    event_id: str
    timestamp_ms: int
    event_type: str
    payload: dict = field(default_factory=dict)

    @classmethod
    def create(cls, timestamp_ms: int, event_type: str, payload: dict | None = None):
        return cls(uuid4().hex, timestamp_ms, event_type, payload or {})


class SimulationTimeline:
    def __init__(self) -> None:
        self.events: list[SimulationTimelineEvent] = []

    def append(self, event: SimulationTimelineEvent) -> None:
        self.events.append(event)

    def to_dict(self) -> list[dict]:
        return [
            {
                "event_id": item.event_id,
                "timestamp_ms": item.timestamp_ms,
                "event_type": item.event_type,
                "payload": item.payload,
            }
            for item in self.events
        ]
