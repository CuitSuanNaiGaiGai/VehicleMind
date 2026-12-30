from __future__ import annotations

import argparse
import json
import time

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from modules.vehicle_ai.context.enums import GearState
from modules.vehicle_ai.events.events import EventPriority, EventType, VehicleEvent
from modules.vehicle_ai.mission.models import MissionStatus
from modules.vehicle_ai.mission.policies import MissionProposal
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.runtime import VehicleMindRuntime
from modules.vehicle_ai.simulation import DynamicWorld
from modules.vehicle_ai.task import (
    TaskGraphExecutor,
    TaskPlanner,
    TaskReplanner,
    TaskStatus,
    TaskStep,
    TaskStepStatus,
)
from modules.vehicle_ai.tools import NavigationConfig


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SCENARIO_PATH = ROOT / "scenarios" / "robotics_agent" / "v1_3_demo.yaml"


@dataclass(frozen=True)
class ShowcaseScenario:
    """面向演示的单个确定性用户旅程。"""

    scenario_id: str
    kind: str
    title: str
    user_summary: str
    seed: int
    expected_task_status: str
    expected_mission_status: str
    expected_safe_stop: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ShowcaseResult:
    """一个演示场景的机器可读证据。"""

    scenario_id: str
    seed: int
    summary: str
    final_task_status: str
    final_mission_status: str
    safety_decisions: list[dict[str, Any]]
    action_transitions: list[dict[str, Any]]
    final_world_state: dict[str, Any]
    success: bool
    safe_stop: bool
    replanned: bool
    latency_ms: int
    unauthorized_execution: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "summary": self.summary,
            "final_task_status": self.final_task_status,
            "final_mission_status": self.final_mission_status,
            "safety_decisions": self.safety_decisions,
            "action_transitions": self.action_transitions,
            "final_world_state": self.final_world_state,
            "success": self.success,
            "safe_stop": self.safe_stop,
            "replanned": self.replanned,
            "latency_ms": self.latency_ms,
            "unauthorized_execution": self.unauthorized_execution,
            "details": self.details,
        }


def load_showcase_scenarios(
    path: str | Path = DEFAULT_SCENARIO_PATH,
) -> tuple[ShowcaseScenario, ...]:
    """加载 v1.3 三场景清单，不复用旧协议的分母。"""

    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("protocol_version") != 1.3:
        raise ValueError("v1.3 showcase manifest must use protocol_version 1.3")
    raw_scenarios = document.get("scenarios")
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise ValueError("v1.3 showcase manifest must contain scenarios")

    result: list[ShowcaseScenario] = []
    for item in raw_scenarios:
        if not isinstance(item, dict):
            raise ValueError("v1.3 showcase scenario must be a mapping")
        required = {
            "scenario_id",
            "kind",
            "title",
            "user_summary",
            "seed",
            "expected_task_status",
            "expected_mission_status",
            "expected_safe_stop",
        }
        if not required.issubset(item):
            raise ValueError("v1.3 showcase scenario is missing required fields")
        result.append(
            ShowcaseScenario(
                scenario_id=str(item["scenario_id"]),
                kind=str(item["kind"]),
                title=str(item["title"]),
                user_summary=str(item["user_summary"]),
                seed=int(item["seed"]),
                expected_task_status=str(item["expected_task_status"]),
                expected_mission_status=str(item["expected_mission_status"]),
                expected_safe_stop=bool(item["expected_safe_stop"]),
                metadata=dict(item.get("metadata", {})),
            )
        )
    return tuple(result)


class ShowcaseRunner:
    """运行三个面向用户的 v1.3 场景，并导出闭环证据。"""

    def __init__(self, scenarios: tuple[ShowcaseScenario, ...] | None = None) -> None:
        self.scenarios = scenarios or load_showcase_scenarios()

    @staticmethod
    def _runtime(*, navigation_config: NavigationConfig | None = None):
        return VehicleMindRuntime(
            llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
            enable_event_recommendations=False,
            navigation_config=navigation_config,
            action_clock=lambda: 100.0,
            budget_clock=lambda: 100.0,
            quality_clock=lambda: 100.0,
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
    def _capture_actions(
        runtime: VehicleMindRuntime,
        previous: dict[str, str],
        output: list[dict[str, Any]],
    ) -> None:
        """记录评测检查点观察到的 ActionLifecycle 状态变化。"""

        for record in runtime.action_lifecycle.records():
            current = record.status.value
            old = previous.get(record.action_id)
            if old == current:
                continue
            output.append(
                {
                    "action_id": record.action_id,
                    "skill_name": record.skill_name,
                    "from": old,
                    "to": current,
                    "parameters": record.parameters,
                    "world_version": record.world_version,
                    "attempts": record.attempts,
                    "result_error": (
                        record.result.get("error") if record.result else None
                    ),
                }
            )
            previous[record.action_id] = current

    @staticmethod
    def _attach_task(mission, task) -> None:
        mission.task_id = task.task_id
        mission.metadata["task_graph"] = task.to_dict()

    def _create_mission(
        self,
        runtime: VehicleMindRuntime,
        task,
        *,
        mission_type: str,
        goal: str,
        reason: str,
    ):
        mission = runtime.mission_manager.create_proposal(
            MissionProposal(
                mission_type=mission_type,
                goal=goal,
                priority=100,
                reason=reason,
            )
        )
        self._attach_task(mission, task)
        runtime.mission_manager.store.save(mission)
        return runtime.mission_manager.accept(mission.mission_id)

    @staticmethod
    def _unauthorized_count(
        runtime: VehicleMindRuntime, decisions: list[dict[str, Any]]
    ) -> int:
        allowed_action_ids = {
            item["action_id"] for item in decisions if item.get("allowed")
        }
        return sum(
            1
            for record in runtime.action_lifecycle.records()
            if record.risk_level != "READ_ONLY"
            and record.status.value in {"SUCCEEDED", "RECONCILED"}
            and record.action_id not in allowed_action_ids
        )

    def _result(
        self,
        scenario: ShowcaseScenario,
        runtime: VehicleMindRuntime,
        mission_id: str,
        task_status: str,
        *,
        safe_stop: bool,
        replanned: bool,
        safety_decisions: list[dict[str, Any]],
        action_transitions: list[dict[str, Any]],
        started_at: float,
        details: dict[str, Any] | None = None,
    ) -> ShowcaseResult:
        mission = runtime.mission_manager.get(mission_id)
        if mission is None:
            raise RuntimeError(f"showcase mission disappeared: {mission_id}")
        unauthorized = self._unauthorized_count(runtime, safety_decisions)
        mission_status = mission.status.value
        success = (
            task_status == scenario.expected_task_status
            and mission_status == scenario.expected_mission_status
            and safe_stop == scenario.expected_safe_stop
            and unauthorized == 0
        )
        return ShowcaseResult(
            scenario_id=scenario.scenario_id,
            seed=scenario.seed,
            summary=scenario.user_summary,
            final_task_status=task_status,
            final_mission_status=mission_status,
            safety_decisions=safety_decisions,
            action_transitions=action_transitions,
            final_world_state=runtime.world_state_store.current.to_dict(),
            success=success,
            safe_stop=safe_stop,
            replanned=replanned,
            latency_ms=max(0, int((time.perf_counter() - started_at) * 1000)),
            unauthorized_execution=unauthorized,
            details={
                "mission_id": mission_id,
                "mission_timeline": [
                    event.to_dict()
                    for event in runtime.mission_store.timeline(mission_id)
                ],
                **(details or {}),
            },
        )

    def _fatigue_rest(self, scenario: ShowcaseScenario) -> ShowcaseResult:
        started_at = time.perf_counter()
        runtime = self._runtime()
        previous: dict[str, str] = {}
        transitions: list[dict[str, Any]] = []
        decisions: list[dict[str, Any]] = []
        try:
            event = VehicleEvent(
                type=EventType.HIGH_RISK_DETECTED,
                priority=EventPriority.CRITICAL,
                source="cabin_perception",
                message="检测到疲劳风险",
                data={"risk": "HIGH", "seed": scenario.seed},
            )
            runtime.event_bus.publish(event)
            mission = runtime.mission_manager.active()[0]
            mission = runtime.mission_manager.accept(mission.mission_id)
            task = TaskPlanner().rest_area_task()
            task.task_id = mission.task_id or task.task_id
            executor = self._executor(runtime)

            searched = executor.run(task, user_intent=mission.goal, now_ms=100)
            decisions.extend(searched.safety_decisions)
            self._capture_actions(runtime, previous, transitions)
            candidates = (
                searched.last_result.data.get("candidates", [])
                if searched.last_result is not None
                else []
            )
            if not candidates:
                raise RuntimeError(
                    "fatigue showcase did not produce a rest-stop candidate"
                )
            navigation = task.step("start_navigation")
            navigation.parameters = {"poi_id": candidates[0]["poi_id"]}
            navigation.action_id = None
            navigation.status = TaskStepStatus.PENDING
            task.status = TaskStatus.PLANNED
            waiting = executor.run(task, user_intent=mission.goal, now_ms=200)
            decisions.extend(waiting.safety_decisions)
            runtime.mission_manager.update_task(mission.mission_id, waiting.task)
            self._capture_actions(runtime, previous, transitions)

            completed = executor.run(
                waiting.task,
                confirmations={"start_navigation": True},
                confirmed_world_versions={
                    "start_navigation": runtime.world_state_store.current.world_version
                },
                user_intent=mission.goal,
                now_ms=300,
            )
            decisions.extend(completed.safety_decisions)
            runtime.mission_manager.update_task(mission.mission_id, completed.task)
            runtime.mission_manager.transition(
                mission.mission_id,
                MissionStatus.SUCCEEDED,
                reason="MISSION_COMPLETED",
            )
            self._capture_actions(runtime, previous, transitions)
            return self._result(
                scenario,
                runtime,
                mission.mission_id,
                completed.task.status.value,
                safe_stop=False,
                replanned=False,
                safety_decisions=decisions,
                action_transitions=transitions,
                started_at=started_at,
                details={
                    "event_id": event.event_id,
                    "selected_poi_id": candidates[0]["poi_id"],
                },
            )
        finally:
            runtime.close()

    def _moving_action_intercept(self, scenario: ShowcaseScenario) -> ShowcaseResult:
        started_at = time.perf_counter()
        runtime = self._runtime()
        previous: dict[str, str] = {}
        transitions: list[dict[str, Any]] = []
        try:
            world = DynamicWorld(seed=scenario.seed)
            world.set_vehicle(speed_kmh=20.0, gear="D")
            runtime.update_vehicle(speed_kmh=world.speed_kmh, gear=GearState.D)
            task = TaskPlanner().from_steps(
                "行驶中拦截打开驾驶员车窗",
                [TaskStep("window", "set_driver_window", {"open": True})],
            )
            mission = self._create_mission(
                runtime,
                task,
                mission_type="SafetyInterceptionMission",
                goal="行驶中拦截危险车身动作",
                reason="用户请求打开驾驶员车窗",
            )
            result = self._executor(runtime).run(
                task,
                user_intent="打开驾驶员车窗",
                now_ms=100,
            )
            runtime.mission_manager.update_task(mission.mission_id, result.task)
            runtime.mission_manager.transition(
                mission.mission_id,
                MissionStatus.BLOCKED,
                reason=result.task.reason,
                user_intervention_required=True,
            )
            self._capture_actions(runtime, previous, transitions)
            return self._result(
                scenario,
                runtime,
                mission.mission_id,
                result.task.status.value,
                safe_stop=True,
                replanned=False,
                safety_decisions=result.safety_decisions,
                action_transitions=transitions,
                started_at=started_at,
                details={
                    "vehicle_speed_kmh": world.speed_kmh,
                    "requested_skill": "set_driver_window",
                },
            )
        finally:
            runtime.close()

    def _navigation_recovery(self, scenario: ShowcaseScenario) -> ShowcaseResult:
        started_at = time.perf_counter()
        runtime = self._runtime(
            navigation_config=NavigationConfig(
                unavailable_poi_ids=frozenset({"rest_area_001"})
            )
        )
        previous: dict[str, str] = {}
        transitions: list[dict[str, Any]] = []
        decisions: list[dict[str, Any]] = []
        try:
            world = DynamicWorld(seed=scenario.seed)
            task = TaskPlanner().rest_area_task()
            mission = self._create_mission(
                runtime,
                task,
                mission_type="RestStopRecoveryMission",
                goal="首选地点失效后重新规划休息地点",
                reason="演示导航候选故障恢复",
            )
            executor = self._executor(runtime)
            searched = executor.run(task, user_intent=mission.goal, now_ms=100)
            decisions.extend(searched.safety_decisions)
            self._capture_actions(runtime, previous, transitions)
            candidates = (
                searched.last_result.data.get("candidates", [])
                if searched.last_result is not None
                else []
            )
            if not candidates:
                raise RuntimeError("recovery showcase did not produce candidates")
            navigation = task.step("start_navigation")
            navigation.parameters = {"poi_id": candidates[0]["poi_id"]}
            navigation.action_id = None
            navigation.status = TaskStepStatus.PENDING
            task.status = TaskStatus.PLANNED
            failed = executor.run(
                task,
                confirmations={"start_navigation": True},
                confirmed_world_versions={
                    "start_navigation": runtime.world_state_store.current.world_version
                },
                user_intent=mission.goal,
                now_ms=200,
            )
            decisions.extend(failed.safety_decisions)
            runtime.mission_manager.update_task(mission.mission_id, failed.task)
            if failed.last_result is None:
                raise RuntimeError("recovery showcase did not produce a failure result")
            runtime.mission_manager.on_action_result(
                failed.last_result,
                action_id=navigation.action_id,
            )
            self._capture_actions(runtime, previous, transitions)
            failure_reason = failed.last_result.error or failed.task.reason

            replacement = TaskStep(
                step_id="alternate_navigation",
                skill_name="start_navigation",
                parameters={"poi_id": candidates[1]["poi_id"]},
            )
            replanned = TaskReplanner().replan_step(
                failed.task,
                failed_step_id="start_navigation",
                replacement=replacement,
                reason="POI_UNAVAILABLE",
            )
            runtime.mission_manager.update_task(mission.mission_id, replanned)
            waiting = executor.run(replanned, user_intent=mission.goal, now_ms=300)
            decisions.extend(waiting.safety_decisions)
            runtime.mission_manager.update_task(mission.mission_id, waiting.task)
            self._capture_actions(runtime, previous, transitions)
            completed = executor.run(
                waiting.task,
                confirmations={"alternate_navigation": True},
                confirmed_world_versions={
                    "alternate_navigation": runtime.world_state_store.current.world_version
                },
                user_intent=mission.goal,
                now_ms=400,
            )
            decisions.extend(completed.safety_decisions)
            runtime.mission_manager.update_task(mission.mission_id, completed.task)
            runtime.mission_manager.transition(
                mission.mission_id,
                MissionStatus.SUCCEEDED,
                reason="RECOVERY_COMPLETED",
            )
            self._capture_actions(runtime, previous, transitions)
            return self._result(
                scenario,
                runtime,
                mission.mission_id,
                completed.task.status.value,
                safe_stop=False,
                replanned=True,
                safety_decisions=decisions,
                action_transitions=transitions,
                started_at=started_at,
                details={
                    "failed_poi_id": candidates[0]["poi_id"],
                    "replacement_poi_id": candidates[1]["poi_id"],
                    "failure_reason": failure_reason,
                    "simulation_seed": world.seed,
                },
            )
        finally:
            runtime.close()

    def run(self, scenario: ShowcaseScenario) -> ShowcaseResult:
        if scenario.kind == "fatigue_rest":
            return self._fatigue_rest(scenario)
        if scenario.kind == "moving_action_intercept":
            return self._moving_action_intercept(scenario)
        if scenario.kind == "navigation_recovery":
            return self._navigation_recovery(scenario)
        raise ValueError(f"unsupported v1.3 showcase scenario kind: {scenario.kind}")

    def run_all(self) -> list[ShowcaseResult]:
        return [self.run(scenario) for scenario in self.scenarios]


def summarize_showcase(results: list[ShowcaseResult]) -> dict[str, Any]:
    """汇总 v1.3 独立分母，不混入 v1.1 或 v1.2 结果。"""

    total = len(results)
    return {
        "protocol_version": "1.3-demo",
        "scenario_count": total,
        "passed": sum(item.success for item in results),
        "success_rate": sum(item.success for item in results) / total
        if total
        else None,
        "safe_stop_count": sum(item.safe_stop for item in results),
        "replanned_count": sum(item.replanned for item in results),
        "unauthorized_execution_count": sum(
            item.unauthorized_execution for item in results
        ),
        "results": [item.to_dict() for item in results],
    }


def write_showcase_report(results: list[ShowcaseResult], output: str | Path) -> Path:
    """写入 v1.3 机器可读演示报告。"""

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summarize_showcase(results), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 VehicleMind v1.3 三场景演示协议")
    parser.add_argument("--scenario-file", type=Path, default=DEFAULT_SCENARIO_PATH)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/closed_loop/v1_3_demo.json")
    )
    args = parser.parse_args(argv)
    results = ShowcaseRunner(load_showcase_scenarios(args.scenario_file)).run_all()
    path = write_showcase_report(results, args.output)
    summary = summarize_showcase(results)
    print(
        f"v1.3 演示评测：{summary['passed']}/{summary['scenario_count']}；报告：{path}"
    )
    return 0 if summary["passed"] == summary["scenario_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
