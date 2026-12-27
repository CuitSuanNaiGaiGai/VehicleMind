from __future__ import annotations

from copy import deepcopy
import time
from typing import Any, Mapping

from modules.vehicle_ai.tools.base import ToolExecutionRecord, ToolResult


class RegistryRecordingMixin:
    """集中保存 ToolRegistry 的兼容执行轨迹。"""

    def _record(
        self,
        *,
        name: str,
        arguments: Mapping[str, Any],
        requires_confirmation: bool,
        confirmed: bool,
        result: ToolResult,
        user_intent: str,
        policy: dict[str, Any],
        started_at: float | None = None,
        policy_latency_ms: float | None = None,
        trace_correlation_id: str | None = None,
    ) -> ToolResult:
        result.policy = deepcopy(policy)
        self._execution_history.append(
            ToolExecutionRecord(
                name=name,
                arguments=deepcopy(dict(arguments)),
                requires_confirmation=requires_confirmation,
                confirmed=confirmed,
                success=result.success,
                error=result.error,
                result_data=deepcopy(result.data),
                user_intent=user_intent,
                policy=deepcopy(policy),
            )
        )
        if self._trace_recorder is not None:
            correlation = (
                {"correlation_id": trace_correlation_id}
                if trace_correlation_id is not None
                else {}
            )
            self._trace_recorder.emit(
                "policy_decision",
                latency_ms=policy_latency_ms,
                attributes={
                    **correlation,
                    "tool_name": name,
                    "decision": policy.get("decision"),
                    "risk": policy.get("risk"),
                    "reason": policy.get("reason"),
                },
            )
            self._trace_recorder.emit(
                "tool_result",
                latency_ms=(
                    (time.perf_counter() - started_at) * 1000
                    if started_at is not None
                    else None
                ),
                attributes={
                    **correlation,
                    "tool_name": name,
                    "success": result.success,
                    "error": result.error,
                    "requires_confirmation": requires_confirmation,
                    "confirmed": confirmed,
                },
            )
        return result


def record_compatibility_result(
    registry,
    name: str,
    arguments: Mapping[str, Any],
    result: ToolResult,
    *,
    requires_confirmation: bool,
    user_intent: str = "",
    policy: dict[str, Any] | None = None,
) -> ToolResult:
    """记录新执行层结果，保持旧 ToolRegistry 轨迹接口兼容。"""

    registry._execution_history.append(
        ToolExecutionRecord(
            name=name,
            arguments=deepcopy(dict(arguments)),
            requires_confirmation=requires_confirmation,
            confirmed=False,
            success=result.success,
            error=result.error,
            result_data=deepcopy(result.data),
            user_intent=user_intent,
            policy=deepcopy(policy),
        )
    )
    return result


def apply_safety_guard(
    registry,
    name: str,
    arguments: dict[str, Any],
    confirmation: object | None,
    *,
    user_intent: str,
    started_at: float,
    trace_correlation_id: str | None,
) -> ToolResult | None:
    """执行旧入口的安全监督回调并记录拒绝结果。"""

    if registry._safety_guard is None:
        return None
    guarded = registry._safety_guard(name, arguments, confirmation)
    if guarded is None:
        return None
    registry._retire_live_confirmation(confirmation)
    tool = registry._tools[name]
    return registry._record(
        name=name,
        arguments=arguments,
        requires_confirmation=tool.requires_confirmation,
        confirmed=False,
        result=guarded,
        user_intent=user_intent,
        started_at=started_at,
        policy_latency_ms=0.0,
        trace_correlation_id=trace_correlation_id,
        policy={
            "decision": "DENY",
            "reason": guarded.message,
            "risk": None,
            "warnings": [],
        },
    )
