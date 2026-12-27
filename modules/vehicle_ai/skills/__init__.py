"""可兼容现有 ToolRegistry 的类型化技能层。"""

from modules.vehicle_ai.skills.executor import SkillExecutor
from modules.vehicle_ai.skills.models import SkillDefinition, SkillRisk
from modules.vehicle_ai.skills.registry import SkillRegistry

__all__ = ["SkillDefinition", "SkillExecutor", "SkillRegistry", "SkillRisk"]
