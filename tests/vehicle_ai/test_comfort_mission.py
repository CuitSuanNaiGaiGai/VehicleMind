from __future__ import annotations

from modules.vehicle_ai.events.events import EventPriority, EventType, VehicleEvent
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.runtime import VehicleMindRuntime
from modules.vehicle_ai.sdk import SimulatedCockpit
from modules.vehicle_ai.tools.base import ToolResult


def _runtime(*, sdk=None) -> VehicleMindRuntime:
    return VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="完成"),)),
        enable_event_recommendations=False,
        sdk=sdk,
    )


def _comfort_event(temperature_c: float) -> VehicleEvent:
    return VehicleEvent(
        type=EventType.CABIN_TEMPERATURE_UNCOMFORTABLE,
        priority=EventPriority.MEDIUM,
        source="vehicle_state",
        message="车内温度不舒适",
        data={"temperature_c": temperature_c},
    )


def test_high_temperature_creates_comfort_mission_from_observation() -> None:
    runtime = _runtime()
    try:
        runtime.update_vehicle(cabin_temperature_c=30.0, target_temperature_c=22.0)
        mission = runtime.mission_manager.view()["active"]
        assert mission is not None
        assert mission["mission_type"] == "ComfortMission"
        assert mission["status"] == "PROPOSED"
        assert mission["metadata"]["preferred_temperature_c"] == 22.0
    finally:
        runtime.close()


def test_low_temperature_creates_comfort_mission() -> None:
    runtime = _runtime()
    try:
        runtime._on_mission_event(_comfort_event(10.0))
        mission = runtime.mission_manager.view()["active"]
        assert mission is not None
        assert mission["mission_type"] == "ComfortMission"
        assert mission["metadata"]["target_temperature_c"] == 22
    finally:
        runtime.close()


def test_same_target_comfort_mission_is_deduplicated() -> None:
    runtime = _runtime()
    try:
        runtime._on_mission_event(_comfort_event(30.0))
        runtime._on_mission_event(_comfort_event(30.0))
        missions = runtime.mission_manager.store.list()
        assert len(missions) == 1
    finally:
        runtime.close()


def test_accepting_comfort_mission_runs_read_set_and_verify_steps() -> None:
    runtime = _runtime()
    try:
        runtime._on_mission_event(_comfort_event(30.0))
        mission_id = runtime.mission_manager.view()["active"]["mission_id"]
        answer = runtime.chat("接受建议", debug=False)
        mission = runtime.mission_manager.get(mission_id)
        assert "已接受 Mission" in answer
        assert mission is not None
        assert mission.status.value == "SUCCEEDED"
        assert mission.metadata["task_graph"]["status"] == "COMPLETED"
        assert [record.skill_name for record in runtime.action_lifecycle.records()] == [
            "set_temperature",
        ]
        assert runtime.world_state_store.current.vehicle["target_temperature_c"] == 24
    finally:
        runtime.close()


def test_explicit_temperature_request_creates_and_completes_comfort_mission() -> None:
    from modules.vehicle_ai.llm.base import LLMToolCall

    runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient(
            (
                ScriptedResponse(
                    content=None,
                    tool_calls=(
                        LLMToolCall(
                            "temperature",
                            "set_temperature",
                            {"temperature_c": 25},
                            '{"temperature_c": 25}',
                        ),
                    ),
                ),
                ScriptedResponse(content="已完成"),
            )
        ),
        enable_event_recommendations=False,
    )
    try:
        runtime.chat("把温度设为 25 度", debug=False)
        mission = next(
            item
            for item in runtime.mission_manager.view()["missions"]
            if item["mission_type"] == "ComfortMission"
        )
        assert mission is not None
        assert mission["mission_type"] == "ComfortMission"
        assert mission["status"] == "SUCCEEDED"
        assert mission["metadata"]["target_temperature_c"] == 25.0
    finally:
        runtime.close()


def test_temperature_before_timeout_is_retried_once() -> None:
    sdk = SimulatedCockpit()
    runtime = _runtime(sdk=sdk)
    try:
        sdk.inject_fault("set_temperature", "TIMEOUT_BEFORE")
        runtime._on_mission_event(_comfort_event(30.0))
        mission_id = runtime.mission_manager.view()["active"]["mission_id"]
        runtime.accept_mission(mission_id)
        mission = runtime.mission_manager.get(mission_id)
        assert mission is not None
        assert mission.status.value == "SUCCEEDED"
        attempts = [
            action
            for action in runtime.action_lifecycle.records()
            if action.skill_name == "set_temperature"
        ]
        assert len(attempts) == 2
    finally:
        runtime.close()
        sdk.close()


def test_repeated_temperature_failure_safe_stops_after_retry_budget() -> None:
    sdk = SimulatedCockpit()
    runtime = _runtime(sdk=sdk)
    try:
        sdk.inject_fault("set_temperature", "DEVICE_UNAVAILABLE", count=2)
        runtime._on_mission_event(_comfort_event(30.0))
        mission_id = runtime.mission_manager.view()["active"]["mission_id"]
        runtime.accept_mission(mission_id)
        mission = runtime.mission_manager.get(mission_id)
        assert mission is not None
        assert mission.status.value == "FAILED"
        assert mission.reason == "DEVICE_UNAVAILABLE"
        assert (
            len(
                [
                    action
                    for action in runtime.action_lifecycle.records()
                    if action.skill_name == "set_temperature"
                ]
            )
            == 2
        )
    finally:
        runtime.close()
        sdk.close()


def test_outcome_unknown_waits_for_reconciliation() -> None:
    sdk = SimulatedCockpit()
    runtime = _runtime(sdk=sdk)
    try:
        sdk.inject_fault("set_temperature", "TIMEOUT_AFTER")
        runtime._on_mission_event(_comfort_event(30.0))
        mission_id = runtime.mission_manager.view()["active"]["mission_id"]
        runtime.accept_mission(mission_id)
        mission = runtime.mission_manager.get(mission_id)
        assert mission is not None
        assert mission.status.value == "WAITING_USER"
        assert mission.reason == "OUTCOME_UNKNOWN"
    finally:
        runtime.close()
        sdk.close()


def test_climate_verification_mismatch_fails_mission() -> None:
    runtime = _runtime()
    original = runtime.tools.get("get_climate_status").handler

    def mismatched_status() -> ToolResult:
        return ToolResult(
            True,
            "已读取空调状态",
            data={
                "cabin_temperature_c": 24.0,
                "target_temperature_c": 21.0,
                "ac_enabled": True,
            },
        )

    runtime.tools.get("get_climate_status").handler = mismatched_status
    try:
        runtime._on_mission_event(_comfort_event(30.0))
        mission_id = runtime.mission_manager.view()["active"]["mission_id"]
        runtime.accept_mission(mission_id)
        mission = runtime.mission_manager.get(mission_id)
        assert mission is not None
        assert mission.status.value == "FAILED"
        assert mission.reason == "VERIFY_MISMATCH"
        assert runtime.mission_manager.get(mission_id).reason == "VERIFY_MISMATCH"
    finally:
        runtime.tools.get("get_climate_status").handler = original
        runtime.close()
