from __future__ import annotations

import time

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import uuid4


class ActionStatus(StrEnum):
    PLANNED = "PLANNED"
    PREPARED = "PREPARED"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    DISPATCHED = "DISPATCHED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    EXECUTING = "EXECUTING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    OUTCOME_UNKNOWN = "OUTCOME_UNKNOWN"
    CANCELLED = "CANCELLED"
    RECONCILED = "RECONCILED"


_TRANSITIONS = {
    ActionStatus.PLANNED: {ActionStatus.PREPARED, ActionStatus.CANCELLED},
    ActionStatus.PREPARED: {
        ActionStatus.AWAITING_CONFIRMATION,
        ActionStatus.DISPATCHED,
        ActionStatus.FAILED,
        ActionStatus.CANCELLED,
    },
    ActionStatus.AWAITING_CONFIRMATION: {
        ActionStatus.DISPATCHED,
        ActionStatus.FAILED,
        ActionStatus.CANCELLED,
    },
    ActionStatus.DISPATCHED: {
        ActionStatus.ACKNOWLEDGED,
        ActionStatus.EXECUTING,
        ActionStatus.SUCCEEDED,
        ActionStatus.FAILED,
        ActionStatus.OUTCOME_UNKNOWN,
    },
    ActionStatus.ACKNOWLEDGED: {
        ActionStatus.EXECUTING,
        ActionStatus.SUCCEEDED,
        ActionStatus.FAILED,
        ActionStatus.OUTCOME_UNKNOWN,
    },
    ActionStatus.EXECUTING: {
        ActionStatus.SUCCEEDED,
        ActionStatus.FAILED,
        ActionStatus.OUTCOME_UNKNOWN,
    },
    ActionStatus.OUTCOME_UNKNOWN: {ActionStatus.RECONCILED, ActionStatus.CANCELLED},
    ActionStatus.SUCCEEDED: {ActionStatus.RECONCILED},
    ActionStatus.FAILED: set(),
    ActionStatus.CANCELLED: set(),
    ActionStatus.RECONCILED: set(),
}


@dataclass
class ActionRecord:
    """一个动作从计划到验证的完整状态记录。"""

    action_id: str = field(default_factory=lambda: uuid4().hex)
    skill_name: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)
    world_version: int = 0
    risk_level: str = "REVERSIBLE_WRITE"
    requires_confirmation: bool = False
    confirmation_expires_at_ms: int | None = None
    idempotency_key: str = ""
    status: ActionStatus = ActionStatus.PLANNED
    created_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    updated_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    attempts: int = 0
    result: dict[str, Any] | None = None
    verification_error: str | None = None
    user_intent: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "skill_name": self.skill_name,
            "parameters": self.parameters,
            "world_version": self.world_version,
            "risk_level": self.risk_level,
            "requires_confirmation": self.requires_confirmation,
            "confirmation_expires_at_ms": self.confirmation_expires_at_ms,
            "idempotency_key": self.idempotency_key,
            "status": self.status.value,
            "created_at_ms": self.created_at_ms,
            "updated_at_ms": self.updated_at_ms,
            "attempts": self.attempts,
            "result": self.result,
            "verification_error": self.verification_error,
            "user_intent": self.user_intent,
        }


def can_transition(current: ActionStatus, target: ActionStatus) -> bool:
    return target in _TRANSITIONS[current]
