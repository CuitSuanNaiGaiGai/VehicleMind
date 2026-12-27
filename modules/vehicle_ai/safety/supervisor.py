from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from modules.vehicle_ai.action.lifecycle import ActionLifecycleStore
from modules.vehicle_ai.skills.models import SkillDefinition, SkillRisk
from modules.vehicle_ai.tools.validation import valid_arguments
from modules.vehicle_ai.world.state import WorldState


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    reason_code: str
    message: str
    requires_confirmation: bool
    safe_stop: bool


class SafetySupervisor:
    """在技能执行前执行确定性参数、状态和确认检查。"""

    def __init__(self, lifecycle: ActionLifecycleStore | None = None) -> None:
        self.lifecycle = lifecycle

    def evaluate(
        self,
        skill: SkillDefinition,
        parameters: dict[str, Any],
        world_state: WorldState,
        *,
        action_id: str | None = None,
        confirmation: bool = False,
        confirmed_world_version: int | None = None,
        now_ms: int | None = None,
    ) -> SafetyDecision:
        if not valid_arguments(parameters, skill.input_schema):
            return SafetyDecision(
                False, "INVALID_ARGUMENTS", "技能参数不符合输入契约。", False, True
            )
        if skill.name in {"set_window", "set_door", "set_trunk", "set_driver_window"}:
            speed = world_state.vehicle.get("speed_kmh", 0)
            if isinstance(speed, (int, float)) and speed > 0:
                return SafetyDecision(
                    False,
                    "VEHICLE_MOVING",
                    "车辆行驶中，禁止执行该车身动作。",
                    False,
                    True,
                )
        for precondition in skill.preconditions:
            passed, reason = precondition(world_state, parameters)
            if not passed:
                return SafetyDecision(False, "PRECONDITION_FAILED", reason, False, True)
        if (
            skill.risk_level is SkillRisk.CONFIRMATION_REQUIRED
            and "vehicle_state" in world_state.stale_sources
        ):
            return SafetyDecision(
                False,
                "STALE_WORLD_STATE",
                "车辆状态已过期，敏感动作需要新的车辆观测。",
                False,
                True,
            )
        if (
            skill.requires_confirmation
            or skill.risk_level is SkillRisk.CONFIRMATION_REQUIRED
        ):
            if not confirmation:
                return SafetyDecision(
                    False,
                    "CONFIRMATION_REQUIRED",
                    "该技能需要用户明确确认。",
                    True,
                    False,
                )
            if confirmed_world_version != world_state.world_version:
                return SafetyDecision(
                    False,
                    "WORLD_VERSION_CHANGED",
                    "确认后世界状态已变化，需要重新确认。",
                    True,
                    False,
                )
        if action_id is not None and self.lifecycle is not None:
            record = self.lifecycle.get(action_id)
            if record is None:
                return SafetyDecision(
                    False, "UNKNOWN_ACTION", "动作不存在。", False, True
                )
            if record.skill_name != skill.name or record.parameters != parameters:
                return SafetyDecision(
                    False,
                    "ACTION_PARAMETER_MISMATCH",
                    "动作参数与登记动作不一致。",
                    False,
                    True,
                )
        return SafetyDecision(True, "ALLOW", "安全检查通过。", False, False)
