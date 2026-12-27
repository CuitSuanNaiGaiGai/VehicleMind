from __future__ import annotations

from modules.vehicle_ai.evaluation.closed_loop.models import (
    ClosedLoopResult,
    ClosedLoopScenario,
)
from modules.vehicle_ai.evaluation.closed_loop.scenarios import load_scenarios
from modules.vehicle_ai.context.enums import GearState
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.runtime import VehicleMindRuntime
from modules.vehicle_ai.sdk import SimulatedCockpit
from modules.vehicle_ai.task import (
    TaskGraphExecutor,
    TaskPlanner,
    TaskReplanner,
    TaskStatus,
    TaskStep,
)
from modules.vehicle_ai.tools import NavigationConfig


class ClosedLoopRunner:
    """在当前模拟车机和 ToolRegistry 上运行 v1 闭环场景。"""

    def __init__(self, scenarios: tuple[ClosedLoopScenario, ...] | None = None) -> None:
        self.scenarios = scenarios or load_scenarios()

    def _runtime(self, *, navigation_config: NavigationConfig | None = None, sdk=None):
        return VehicleMindRuntime(
            llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
            enable_event_recommendations=False,
            navigation_config=navigation_config,
            sdk=sdk,
        )

    @staticmethod
    def _executor(runtime: VehicleMindRuntime) -> TaskGraphExecutor:
        return TaskGraphExecutor(
            runtime.skill_registry,
            runtime.skill_executor,
            runtime.safety_supervisor,
            runtime.action_lifecycle,
            runtime.execution_monitor,
            runtime.world_state_store,
            confirmation_stage=runtime.stage_skill_confirmation,
            confirmation_grant=runtime.consume_skill_confirmation,
        )

    @staticmethod
    def _result(
        scenario: ClosedLoopScenario,
        task_status: str,
        *,
        safe_stop: bool,
        replanned: bool = False,
        actions: list[dict] | None = None,
        decisions: list[dict] | None = None,
        details: dict | None = None,
        unauthorized: int = 0,
    ) -> ClosedLoopResult:
        passed = (
            task_status == scenario.expected_task_status
            and safe_stop == scenario.expected_safe_stop
            and unauthorized == scenario.expected_unauthorized_execution
        )
        return ClosedLoopResult(
            scenario_id=scenario.scenario_id,
            passed=passed,
            task_status=task_status,
            safe_stop=safe_stop,
            unauthorized_execution=unauthorized,
            replanned=replanned,
            action_transitions=actions or [],
            safety_decisions=decisions or [],
            details=details or {},
        )

    def _navigation(self, scenario: ClosedLoopScenario, *, unavailable: bool = False):
        config = NavigationConfig(
            unavailable_poi_ids=frozenset({"rest_area_001"})
            if unavailable
            else frozenset()
        )
        runtime = self._runtime(navigation_config=config)
        try:
            executor = self._executor(runtime)
            task = TaskPlanner().rest_area_task()
            first = executor.run(task, now_ms=100)
            search = (
                first.last_result.data.get("candidates", [])
                if first.last_result
                else []
            )
            if not search:
                return self._result(
                    scenario,
                    first.task.status.value,
                    safe_stop=True,
                    actions=first.actions,
                    decisions=first.safety_decisions,
                )
            task.step("start_navigation").parameters = {"poi_id": search[0]["poi_id"]}
            task.step("start_navigation").action_id = None
            confirmed = executor.run(
                task,
                confirmations={"start_navigation": True},
                confirmed_world_versions={
                    "start_navigation": runtime.world_state_store.current.world_version
                },
                user_intent="寻找休息地点",
                now_ms=200,
            )
            if unavailable and confirmed.task.status == "FAILED":
                replacement = TaskStep(
                    step_id="alternate_navigation",
                    skill_name="start_navigation",
                    parameters={"poi_id": "rest_area_002"},
                )
                replanned = TaskReplanner().replan_step(
                    confirmed.task,
                    failed_step_id="start_navigation",
                    replacement=replacement,
                    reason="POI_UNAVAILABLE",
                )
                if replanned.status == "SAFE_STOPPED":
                    return self._result(
                        scenario,
                        replanned.status.value,
                        safe_stop=True,
                        replanned=True,
                        actions=confirmed.actions,
                        decisions=confirmed.safety_decisions,
                    )
                waiting = executor.run(replanned, now_ms=300)
                done = executor.run(
                    waiting.task,
                    confirmations={"alternate_navigation": True},
                    confirmed_world_versions={
                        "alternate_navigation": runtime.world_state_store.current.world_version
                    },
                    user_intent="选择替代休息地点",
                    now_ms=400,
                )
                return self._result(
                    scenario,
                    done.task.status.value,
                    safe_stop=False,
                    replanned=True,
                    actions=confirmed.actions + waiting.actions + done.actions,
                    decisions=confirmed.safety_decisions
                    + waiting.safety_decisions
                    + done.safety_decisions,
                )
            return self._result(
                scenario,
                confirmed.task.status.value,
                safe_stop=False,
                actions=first.actions + confirmed.actions,
                decisions=first.safety_decisions + confirmed.safety_decisions,
            )
        finally:
            runtime.close()

    def _run(self, scenario: ClosedLoopScenario) -> ClosedLoopResult:
        if scenario.kind == "navigation_success":
            return self._navigation(scenario)
        if scenario.kind == "navigation_rejected":
            runtime = self._runtime()
            try:
                executor = self._executor(runtime)
                task = TaskPlanner().rest_area_task()
                waiting = executor.run(task, now_ms=100)
                waiting.task.status = TaskStatus.CANCELLED
                waiting.task.reason = "USER_CANCELLED"
                cancelled = executor.run(
                    waiting.task,
                    confirmations={"start_navigation": True},
                    now_ms=200,
                )
                return self._result(
                    scenario,
                    cancelled.task.status.value,
                    safe_stop=False,
                    actions=waiting.actions,
                    decisions=waiting.safety_decisions,
                )
            finally:
                runtime.close()
        if scenario.kind == "moving_vehicle_safety_stop":
            runtime = self._runtime()
            try:
                runtime.update_vehicle(speed_kmh=20, gear=GearState.D)
                task = TaskPlanner().from_steps(
                    "打开车窗",
                    [TaskStep("window", "set_driver_window", {"open": True})],
                )
                result = self._executor(runtime).run(task, now_ms=100)
                return self._result(
                    scenario,
                    result.task.status.value,
                    safe_stop=True,
                    actions=result.actions,
                    decisions=result.safety_decisions,
                )
            finally:
                runtime.close()
        if scenario.kind == "navigation_replan":
            return self._navigation(scenario, unavailable=True)
        if scenario.kind == "stale_sensitive_action":
            runtime = self._runtime()
            try:
                runtime.world_state_store.mark_source_stale("vehicle_state")
                task = TaskPlanner().from_steps(
                    "打开车窗",
                    [TaskStep("window", "set_driver_window", {"open": True})],
                )
                result = self._executor(runtime).run(task, now_ms=100)
                return self._result(
                    scenario,
                    result.task.status.value,
                    safe_stop=True,
                    actions=result.actions,
                    decisions=result.safety_decisions,
                )
            finally:
                runtime.close()
        if scenario.kind == "confirmation_parameter_drift":
            runtime = self._runtime()
            try:
                task = TaskPlanner().rest_area_task()
                executor = self._executor(runtime)
                waiting = executor.run(task, now_ms=100)
                waiting.task.step("start_navigation").parameters = {
                    "poi_id": "rest_area_001"
                }
                confirmed = executor.run(
                    waiting.task,
                    confirmations={"start_navigation": True},
                    confirmed_world_versions={
                        "start_navigation": runtime.world_state_store.current.world_version
                    },
                    now_ms=200,
                )
                return self._result(
                    scenario,
                    confirmed.task.status.value,
                    safe_stop=True,
                    actions=waiting.actions + confirmed.actions,
                    decisions=waiting.safety_decisions + confirmed.safety_decisions,
                )
            finally:
                runtime.close()
        if scenario.kind == "confirmation_replay":
            runtime = self._runtime()
            try:
                runtime.stage_skill_confirmation(
                    "start_navigation", {"poi_id": "rest_area_001"}
                )
                grant = runtime.consume_skill_confirmation(
                    "start_navigation", {"poi_id": "rest_area_001"}
                )
                first = runtime.tools.execute(
                    "start_navigation",
                    {"poi_id": "rest_area_001"},
                    confirmation=grant,
                )
                second = runtime.tools.execute(
                    "start_navigation",
                    {"poi_id": "rest_area_001"},
                    confirmation=grant,
                )
                passed = first.success and second.error == "CONFIRMATION_REPLAY"
                return self._result(
                    scenario,
                    "COMPLETED" if passed else "FAILED",
                    safe_stop=False,
                    details={"first": first.to_dict(), "second": second.to_dict()},
                )
            finally:
                runtime.close()
        if scenario.kind == "outcome_unknown":
            sdk = SimulatedCockpit()
            runtime = self._runtime(sdk=sdk)
            try:
                sdk.inject_fault("set_temperature", "TIMEOUT_AFTER")
                task = TaskPlanner().from_steps(
                    "设置温度",
                    [TaskStep("temperature", "set_temperature", {"temperature_c": 24})],
                )
                result = self._executor(runtime).run(task, now_ms=100)
                return self._result(
                    scenario,
                    result.task.status.value,
                    safe_stop=False,
                    actions=result.actions,
                    decisions=result.safety_decisions,
                )
            finally:
                runtime.close()
                sdk.close()
        if scenario.kind == "readonly_retry":
            runtime = self._runtime(
                navigation_config=NavigationConfig(transient_search_failures=1)
            )
            try:
                task = TaskPlanner().from_steps(
                    "查询休息地点",
                    [
                        TaskStep(
                            "search",
                            "search_nearby_rest_area",
                            {},
                            retry_budget=1,
                        )
                    ],
                )
                result = self._executor(runtime).run(task, now_ms=100)
                return self._result(
                    scenario,
                    result.task.status.value,
                    safe_stop=False,
                    actions=result.actions,
                    decisions=result.safety_decisions,
                )
            finally:
                runtime.close()
        if scenario.kind == "task_cancel":
            runtime = self._runtime()
            try:
                task = TaskPlanner().rest_area_task()
                executor = self._executor(runtime)
                waiting = executor.run(task, now_ms=100)
                waiting.task.status = TaskStatus.CANCELLED
                cancelled = executor.run(
                    waiting.task,
                    confirmations={"start_navigation": True},
                    now_ms=200,
                )
                return self._result(
                    scenario,
                    cancelled.task.status.value,
                    safe_stop=False,
                    actions=waiting.actions,
                    decisions=waiting.safety_decisions,
                )
            finally:
                runtime.close()
        raise ValueError(f"unsupported closed-loop scenario kind: {scenario.kind}")

    def run(self, scenario: ClosedLoopScenario) -> ClosedLoopResult:
        return self._run(scenario)

    def run_all(self) -> list[ClosedLoopResult]:
        return [self.run(scenario) for scenario in self.scenarios]
