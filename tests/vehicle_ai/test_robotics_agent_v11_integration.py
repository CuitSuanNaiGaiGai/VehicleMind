from __future__ import annotations

from modules.vehicle_ai.context.enums import GearState
from modules.vehicle_ai.evaluation.closed_loop.runner import ClosedLoopRunner
from modules.vehicle_ai.evaluation.closed_loop.scenarios import load_scenarios
from modules.vehicle_ai.llm.base import LLMToolCall
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.runtime import VehicleMindRuntime


def test_normal_dialogue_executes_a_skill_through_task_graph() -> None:
    llm = ScriptedLLMClient(
        (
            ScriptedResponse(
                content=None,
                tool_calls=(
                    LLMToolCall(
                        "temperature",
                        "set_temperature",
                        {"temperature_c": 24},
                        '{"temperature_c": 24}',
                    ),
                ),
            ),
            ScriptedResponse(content="目标温度已设置为 24 度。"),
        )
    )
    runtime = VehicleMindRuntime(llm=llm, enable_event_recommendations=False)
    try:
        answer = runtime.chat("把空调目标温度设为 24 度", debug=False)
        assert "24" in answer
        assert runtime.context_manager.get_context().vehicle.target_temperature_c == 24
        assert runtime.world_state_store.current.vehicle["target_temperature_c"] == 24
        assert runtime.action_lifecycle.records()[-1].skill_name == "set_temperature"
        assert runtime.action_lifecycle.records()[-1].status.value == "SUCCEEDED"
    finally:
        runtime.close()


def test_high_risk_dialogue_uses_pending_action_and_task_graph_confirmation() -> None:
    llm = ScriptedLLMClient(
        (
            ScriptedResponse(
                content=None,
                tool_calls=(
                    LLMToolCall(
                        "window",
                        "set_driver_window",
                        {"open": True},
                        '{"open": true}',
                    ),
                ),
            ),
        )
    )
    runtime = VehicleMindRuntime(llm=llm, enable_event_recommendations=False)
    try:
        answer = runtime.chat("打开驾驶员车窗", debug=False)
        pending = runtime.agent.pending_actions.get()
        assert pending is not None
        assert "待确认" in answer
        assert runtime.context_manager.get_context().vehicle.driver_window_open is False

        result = runtime.agent.confirm_pending(pending.action_id)
        assert result.success is True
        assert runtime.context_manager.get_context().vehicle.driver_window_open is True
        assert runtime.world_state_store.current.vehicle["driver_window_open"] is True
        assert runtime.action_lifecycle.records()[-1].status.value == "SUCCEEDED"
    finally:
        runtime.close()


def test_world_state_is_present_in_normal_agent_context() -> None:
    llm = ScriptedLLMClient((ScriptedResponse(content="当前车速已记录。"),))
    runtime = VehicleMindRuntime(llm=llm, enable_event_recommendations=False)
    try:
        runtime.update_vehicle(speed_kmh=40, gear=GearState.D)
        runtime.chat("现在车速是多少", debug=False)
        prompt = llm.requests[0].messages[1]["content"]
        assert "CURRENT WORLD STATE" in prompt
        assert '"world_version"' in prompt
        assert '"field_evidence"' in prompt
        assert "vehicle_state" in prompt
    finally:
        runtime.close()


def test_legacy_tool_registry_cannot_bypass_safety_supervisor() -> None:
    runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
        enable_event_recommendations=False,
    )
    try:
        result = runtime.tools.execute("set_driver_window", {"open": True})
        assert result.success is False
        assert result.error == "CONFIRMATION_REQUIRED"
        assert runtime.context_manager.get_context().vehicle.driver_window_open is False
    finally:
        runtime.close()


def test_world_state_change_triggers_replanning_and_completion() -> None:
    scenario = next(item for item in load_scenarios() if item.scenario_id == "R04")
    result = ClosedLoopRunner().run(scenario)
    assert result.passed is True
    assert result.replanned is True
    assert result.task_status == "COMPLETED"


def test_old_and_new_execution_paths_end_with_same_temperature_state() -> None:
    new_runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient(
            (
                ScriptedResponse(
                    content=None,
                    tool_calls=(
                        LLMToolCall(
                            "temperature",
                            "set_temperature",
                            {"temperature_c": 24},
                            '{"temperature_c": 24}',
                        ),
                    ),
                ),
                ScriptedResponse(content="完成"),
            )
        ),
        enable_event_recommendations=False,
    )
    old_runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
        enable_event_recommendations=False,
    )
    try:
        new_runtime.chat("设置温度到 24 度", debug=False)
        old_result = old_runtime.tools.execute("set_temperature", {"temperature_c": 24})
        assert old_result.success is True
        assert (
            new_runtime.context_manager.get_context().vehicle.target_temperature_c
            == old_runtime.context_manager.get_context().vehicle.target_temperature_c
            == 24
        )
    finally:
        new_runtime.close()
        old_runtime.close()
