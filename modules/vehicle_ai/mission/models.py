from __future__ import annotations

import time

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4


class MissionStatus(StrEnum):
    CREATED = "CREATED"
    PROPOSED = "PROPOSED"
    ACCEPTED = "ACCEPTED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    BLOCKED = "BLOCKED"
    WAITING_USER = "WAITING_USER"
    RECOVERING = "RECOVERING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"


@dataclass
class Mission:
    """跨轮次持久化的任务实例。"""

    mission_id: str = field(default_factory=lambda: uuid4().hex)
    mission_type: str = "generic"
    goal: str = ""
    status: MissionStatus = MissionStatus.CREATED
    priority: int = 0
    created_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    updated_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    task_id: str | None = None
    current_step_id: str | None = None
    trigger_event_id: str | None = None
    owner: str = "mission_manager"
    recovery_budget: int = 1
    user_intervention_required: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "mission_type": self.mission_type,
            "goal": self.goal,
            "status": self.status.value,
            "priority": self.priority,
            "created_at_ms": self.created_at_ms,
            "updated_at_ms": self.updated_at_ms,
            "task_id": self.task_id,
            "current_step_id": self.current_step_id,
            "trigger_event_id": self.trigger_event_id,
            "owner": self.owner,
            "recovery_budget": self.recovery_budget,
            "user_intervention_required": self.user_intervention_required,
            "metadata": self.metadata,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MissionTimelineEvent:
    """Mission 的统一时间线事件。"""

    event_id: str
    mission_id: str
    timestamp_ms: int
    event_type: str
    source: str
    world_version: int | None
    action_id: str | None
    step_id: str | None
    payload: dict[str, Any]

    @classmethod
    def create(
        cls,
        mission_id: str,
        event_type: str,
        *,
        source: str = "mission_manager",
        world_version: int | None = None,
        action_id: str | None = None,
        step_id: str | None = None,
        payload: dict[str, Any] | None = None,
        timestamp_ms: int | None = None,
    ) -> "MissionTimelineEvent":
        return cls(
            event_id=uuid4().hex,
            mission_id=mission_id,
            timestamp_ms=int(time.time() * 1000)
            if timestamp_ms is None
            else timestamp_ms,
            event_type=event_type,
            source=source,
            world_version=world_version,
            action_id=action_id,
            step_id=step_id,
            payload=payload or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "mission_id": self.mission_id,
            "timestamp_ms": self.timestamp_ms,
            "event_type": self.event_type,
            "source": self.source,
            "world_version": self.world_version,
            "action_id": self.action_id,
            "step_id": self.step_id,
            "payload": self.payload,
        }
