from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable

from modules.vehicle_ai.tools.base import ToolDefinition, ToolResult
from modules.vehicle_ai.world.state import WorldState


class SkillRisk(StrEnum):
    READ_ONLY = "READ_ONLY"
    REVERSIBLE_WRITE = "REVERSIBLE_WRITE"
    CONFIRMATION_REQUIRED = "CONFIRMATION_REQUIRED"


Precondition = Callable[[WorldState, dict[str, Any]], tuple[bool, str]]
Effect = Callable[[WorldState, dict[str, Any], ToolResult], None]


@dataclass(frozen=True)
class SkillDefinition:
    """一个拥有前置条件、效果和验证描述的可执行技能。"""

    name: str
    description: str
    input_schema: dict[str, Any]
    risk_level: SkillRisk
    requires_confirmation: bool
    preconditions: tuple[Precondition, ...] = ()
    effects: tuple[Effect, ...] = ()
    timeout_ms: int = 10_000
    idempotency_key_fields: tuple[str, ...] = ()
    verification_query: str | None = None
    cancel_supported: bool = False
    safe_stop_behavior: str = "stop"
    tool_name: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("skill name must be nonempty")
        if type(self.timeout_ms) is not int or self.timeout_ms <= 0:
            raise ValueError("timeout_ms must be a positive integer")
        if self.requires_confirmation != (
            self.risk_level is SkillRisk.CONFIRMATION_REQUIRED
        ):
            raise ValueError("confirmation requirement conflicts with skill risk")

    @classmethod
    def from_tool(
        cls,
        tool: ToolDefinition,
        *,
        risk_level: SkillRisk | None = None,
        preconditions: tuple[Precondition, ...] = (),
        effects: tuple[Effect, ...] = (),
        timeout_ms: int = 10_000,
        idempotency_key_fields: tuple[str, ...] = (),
        verification_query: str | None = None,
        cancel_supported: bool = False,
        safe_stop_behavior: str = "stop",
    ) -> SkillDefinition:
        if risk_level is None:
            risk_level = (
                SkillRisk.READ_ONLY
                if tool.read_only
                else SkillRisk.CONFIRMATION_REQUIRED
                if tool.requires_confirmation
                else SkillRisk.REVERSIBLE_WRITE
            )
        return cls(
            name=tool.name,
            description=tool.description,
            input_schema=tool.parameters,
            risk_level=risk_level,
            requires_confirmation=tool.requires_confirmation,
            preconditions=preconditions,
            effects=effects,
            timeout_ms=timeout_ms,
            idempotency_key_fields=idempotency_key_fields,
            verification_query=verification_query,
            cancel_supported=cancel_supported,
            safe_stop_behavior=safe_stop_behavior,
            tool_name=tool.name,
        )

    def llm_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }
