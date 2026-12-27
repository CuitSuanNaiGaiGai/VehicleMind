from __future__ import annotations

from typing import Any

from modules.vehicle_ai.skills.models import SkillDefinition
from modules.vehicle_ai.skills.registry import SkillRegistry
from modules.vehicle_ai.tools.base import ToolResult
from modules.vehicle_ai.tools.registry import ToolRegistry


class SkillExecutor:
    """通过现有 ToolRegistry 执行技能，避免出现第二套工具后端。"""

    def __init__(self, tools: ToolRegistry, skills: SkillRegistry) -> None:
        self.tools = tools
        self.skills = skills

    def definition(self, name: str) -> SkillDefinition:
        return self.skills.get(name)

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        user_intent: str = "",
        confirmation: object | None = None,
    ) -> ToolResult:
        skill = self.skills.get(name)
        tool_name = skill.tool_name or skill.name
        return self.tools.execute(
            tool_name,
            arguments,
            confirmation=confirmation,
            user_intent=user_intent,
            safety_checked=True,
        )
