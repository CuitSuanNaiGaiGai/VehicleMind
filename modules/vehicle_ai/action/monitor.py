from __future__ import annotations

import time

from dataclasses import dataclass
from typing import Any

from modules.vehicle_ai.action.lifecycle import ActionLifecycleStore
from modules.vehicle_ai.action.models import ActionStatus
from modules.vehicle_ai.tools.base import ToolResult


@dataclass(frozen=True)
class VerificationResult:
    verified: bool
    reason: str
    observed: dict[str, Any] | None = None


class ExecutionMonitor:
    """把 ToolResult 转换为动作生命周期和验证结果。"""

    def __init__(self, lifecycle: ActionLifecycleStore) -> None:
        self.lifecycle = lifecycle

    def observe(
        self,
        action_id: str,
        result: ToolResult,
        *,
        verification: VerificationResult | None = None,
        now_ms: int | None = None,
    ):
        now = int(time.time() * 1000) if now_ms is None else now_ms
        self.lifecycle.increment_attempts(action_id)
        if result.data.get("outcome_unknown"):
            return self.lifecycle.transition(
                action_id,
                ActionStatus.OUTCOME_UNKNOWN,
                result=result.to_dict(),
                now_ms=now,
            )
        if not result.success:
            return self.lifecycle.transition(
                action_id,
                ActionStatus.FAILED,
                result=result.to_dict(),
                now_ms=now,
            )
        if verification is not None and not verification.verified:
            return self.lifecycle.transition(
                action_id,
                ActionStatus.FAILED,
                result=result.to_dict(),
                verification_error=verification.reason,
                now_ms=now,
            )
        record = self.lifecycle.transition(
            action_id,
            ActionStatus.SUCCEEDED,
            result=result.to_dict(),
            now_ms=now,
        )
        if verification is not None:
            record = self.lifecycle.transition(
                action_id,
                ActionStatus.RECONCILED,
                now_ms=now,
            )
        return record
