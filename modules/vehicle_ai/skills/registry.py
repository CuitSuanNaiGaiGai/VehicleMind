from __future__ import annotations

from copy import deepcopy

from modules.vehicle_ai.skills.models import SkillDefinition
from modules.vehicle_ai.skills.preconditions import vehicle_parked
from modules.vehicle_ai.tools.registry import ToolRegistry


class SkillRegistry:
    """技能目录，保留现有 ToolRegistry 作为底层执行后端。"""

    def __init__(self) -> None:
        self._skills: dict[str, SkillDefinition] = {}

    @classmethod
    def from_tool_registry(cls, tools: ToolRegistry) -> SkillRegistry:
        registry = cls()
        for name in tools.names():
            preconditions = (
                (vehicle_parked,)
                if name in {"set_window", "set_door", "set_trunk", "set_driver_window"}
                else ()
            )
            registry.register(
                SkillDefinition.from_tool(
                    tools.get(name),
                    preconditions=preconditions,
                    verification_query=(
                        "get_vehicle_status"
                        if name
                        in {
                            "set_window",
                            "set_driver_window",
                            "start_navigation",
                            "cancel_navigation",
                        }
                        else "get_climate_status"
                        if name in {"set_temperature", "set_ac", "set_fan"}
                        else None
                    ),
                    cancel_supported=name in {"start_navigation", "set_window"},
                )
            )
        return registry

    def register(self, skill: SkillDefinition) -> None:
        if skill.name in self._skills:
            raise ValueError(f"Skill already registered: {skill.name}")
        self._skills[skill.name] = skill

    def get(self, name: str) -> SkillDefinition:
        try:
            return self._skills[name]
        except KeyError as error:
            raise KeyError(f"Unknown skill: {name}") from error

    def names(self) -> list[str]:
        return sorted(self._skills)

    def llm_schemas(self) -> list[dict]:
        return [self._skills[name].llm_schema() for name in self.names()]

    def definitions(self) -> dict[str, SkillDefinition]:
        return deepcopy(self._skills)
