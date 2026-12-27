from __future__ import annotations

import pytest

from modules.vehicle_ai.action import ActionLifecycleStore, ExecutionMonitor
from modules.vehicle_ai.runtime import VehicleMindRuntime
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.safety import SafetySupervisor
from modules.vehicle_ai.skills import SkillExecutor, SkillRegistry
from modules.vehicle_ai.task import (
    Task,
    TaskGraph,
    TaskGraphExecutor,
    TaskPlanner,
    TaskStep,
)


def runtime():
    return VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
        enable_event_recommendations=False,
    )


def test_task_graph_rejects_cycle() -> None:
    task = Task(
        goal="循环",
        steps=[
            TaskStep("a", "get_vehicle_status", {}, depends_on=["b"]),
            TaskStep("b", "get_vehicle_status", {}, depends_on=["a"]),
        ],
    )
    with pytest.raises(ValueError, match="cycle"):
        TaskGraph(task)


def test_task_graph_executor_runs_read_skill_and_updates_task() -> None:
    app = runtime()
    try:
        skills = SkillRegistry.from_tool_registry(app.tools)
        lifecycle = ActionLifecycleStore()
        executor = TaskGraphExecutor(
            skills,
            SkillExecutor(app.tools, skills),
            SafetySupervisor(lifecycle),
            lifecycle,
            ExecutionMonitor(lifecycle),
            app.world_state_store,
        )
        task = TaskPlanner().from_steps(
            "读取车辆状态",
            [TaskStep("read_vehicle", "get_vehicle_status", {})],
        )
        result = executor.run(task, now_ms=100)
        assert result.task.status == "COMPLETED"
        assert result.task.steps[0].status == "SUCCEEDED"
        assert result.actions[0]["status"] == "SUCCEEDED"
    finally:
        app.close()


def test_task_graph_executor_waits_for_confirmation_before_sensitive_skill() -> None:
    app = runtime()
    try:
        skills = SkillRegistry.from_tool_registry(app.tools)
        lifecycle = ActionLifecycleStore()
        executor = TaskGraphExecutor(
            skills,
            SkillExecutor(app.tools, skills),
            SafetySupervisor(lifecycle),
            lifecycle,
            ExecutionMonitor(lifecycle),
            app.world_state_store,
        )
        task = TaskPlanner().from_steps(
            "打开车窗",
            [TaskStep("open_window", "set_driver_window", {"open": True})],
        )
        result = executor.run(task, now_ms=100)
        assert result.task.status == "AWAITING_CONFIRMATION"
        assert result.task.steps[0].status == "AWAITING_CONFIRMATION"
        assert result.safety_decisions[0]["reason_code"] == "CONFIRMATION_REQUIRED"
    finally:
        app.close()


def test_task_planner_builds_rest_area_dependency_graph() -> None:
    task = TaskPlanner().rest_area_task(max_distance_km=10)
    graph = TaskGraph(task)
    assert [step.step_id for step in graph.ready_steps()] == ["search_rest_area"]
    assert task.step("start_navigation").depends_on == ["search_rest_area"]


def test_task_replanner_stops_when_recovery_budget_is_exhausted() -> None:
    task = Task(
        goal="恢复",
        steps=[TaskStep("first", "get_vehicle_status", {})],
        recovery_budget=0,
    )
    from modules.vehicle_ai.task.replanner import TaskReplanner

    result = TaskReplanner().replan_step(
        task,
        failed_step_id="first",
        replacement=TaskStep("replacement", "get_vehicle_status", {}),
        reason="TOOL_ERROR",
    )
    assert result.status == "SAFE_STOPPED"
    assert result.reason == "RECOVERY_BUDGET_EXCEEDED"
