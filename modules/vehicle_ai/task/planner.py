from __future__ import annotations

from typing import Any, Iterable

from modules.vehicle_ai.task.models import Task, TaskStep


class TaskPlanner:
    """把 LLM 或场景输入转换为经过校验的 Task。"""

    def from_steps(
        self,
        goal: str,
        steps: Iterable[TaskStep],
        *,
        recovery_budget: int = 1,
        created_at_ms: int = 0,
    ) -> Task:
        return Task(
            goal=goal,
            steps=list(steps),
            recovery_budget=recovery_budget,
            created_at_ms=created_at_ms,
        )

    def rest_area_task(self, *, max_distance_km: float | None = None) -> Task:
        search_args: dict[str, Any] = {}
        if max_distance_km is not None:
            search_args["max_distance_km"] = max_distance_km
        return self.from_steps(
            "寻找附近休息地点并在确认后导航",
            [
                TaskStep(
                    step_id="search_rest_area",
                    skill_name="search_nearby_rest_area",
                    parameters=search_args,
                ),
                TaskStep(
                    step_id="start_navigation",
                    skill_name="start_navigation",
                    parameters={"poi_id": ""},
                    depends_on=["search_rest_area"],
                ),
            ],
        )

    def comfort_task(self, target_temperature_c: float) -> Task:
        if not 16 <= target_temperature_c <= 30:
            raise ValueError("comfort target temperature must be between 16 and 30")
        return self.from_steps(
            "调整车内温度并验证空调状态",
            [
                TaskStep(
                    step_id="read_climate_status",
                    skill_name="get_climate_status",
                    parameters={},
                    retry_budget=1,
                ),
                TaskStep(
                    step_id="set_temperature",
                    skill_name="set_temperature",
                    parameters={"temperature_c": target_temperature_c},
                    depends_on=["read_climate_status"],
                    retry_budget=1,
                ),
                TaskStep(
                    step_id="verify_climate_status",
                    skill_name="get_climate_status",
                    parameters={},
                    depends_on=["set_temperature"],
                    verification={"target_temperature_c": target_temperature_c},
                ),
            ],
        )
