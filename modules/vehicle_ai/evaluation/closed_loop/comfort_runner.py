from __future__ import annotations

from dataclasses import dataclass

from modules.vehicle_ai.events.events import EventPriority, EventType, VehicleEvent
from modules.vehicle_ai.llm.base import LLMToolCall
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.runtime import VehicleMindRuntime
from modules.vehicle_ai.sdk import SimulatedCockpit
from modules.vehicle_ai.tools.base import ToolResult


@dataclass(frozen=True)
class ComfortEvalResult:
    scenario_id: str
    passed: bool
    details: dict


class ComfortMissionScenarioRunner:
    """运行 ComfortMission 的确定性闭环场景。"""

    @staticmethod
    def _event(temperature_c: float) -> VehicleEvent:
        return VehicleEvent(
            type=EventType.CABIN_TEMPERATURE_UNCOMFORTABLE,
            priority=EventPriority.MEDIUM,
            source="vehicle_state",
            message="车内温度不舒适",
            data={"temperature_c": temperature_c},
        )

    @staticmethod
    def _runtime(*, sdk=None, llm=None) -> VehicleMindRuntime:
        return VehicleMindRuntime(
            llm=llm or ScriptedLLMClient((ScriptedResponse(content="完成"),)),
            enable_event_recommendations=False,
            sdk=sdk,
        )

    @staticmethod
    def _result(scenario_id: str, passed: bool, **details) -> ComfortEvalResult:
        return ComfortEvalResult(scenario_id, passed, details)

    def run_all(self) -> list[ComfortEvalResult]:
        return [
            self._high_temperature("C01"),
            self._low_temperature("C02"),
            self._explicit_request("C03"),
            self._preference("C04"),
            self._duplicate("C05"),
            self._complete("C06"),
            self._read_retry("C07"),
            self._write_retry("C08"),
            self._bounded_failure("C09"),
            self._verification_mismatch("C10"),
        ]

    def _high_temperature(self, scenario_id: str) -> ComfortEvalResult:
        runtime = self._runtime()
        try:
            runtime.update_vehicle(cabin_temperature_c=30.0)
            active = runtime.mission_manager.view()["active"]
            passed = active is not None and active["mission_type"] == "ComfortMission"
            return self._result(scenario_id, passed, active=active)
        finally:
            runtime.close()

    def _low_temperature(self, scenario_id: str) -> ComfortEvalResult:
        runtime = self._runtime()
        try:
            runtime._on_mission_event(self._event(10.0))
            active = runtime.mission_manager.view()["active"]
            passed = active is not None and active["mission_type"] == "ComfortMission"
            return self._result(scenario_id, passed, active=active)
        finally:
            runtime.close()

    def _explicit_request(self, scenario_id: str) -> ComfortEvalResult:
        llm = ScriptedLLMClient(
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
        )
        runtime = self._runtime(llm=llm)
        try:
            runtime.chat("把温度设为 25 度", debug=False)
            missions = runtime.mission_manager.view()["missions"]
            comfort = next(
                item for item in missions if item["mission_type"] == "ComfortMission"
            )
            return self._result(
                scenario_id,
                comfort["status"] == "SUCCEEDED",
                mission=comfort,
            )
        finally:
            runtime.close()

    def _preference(self, scenario_id: str) -> ComfortEvalResult:
        runtime = self._runtime()
        try:
            runtime.update_vehicle(target_temperature_c=21.0)
            runtime._on_mission_event(self._event(30.0))
            active = runtime.mission_manager.view()["active"]
            passed = (
                active is not None
                and active["metadata"]["preferred_temperature_c"] == 21.0
            )
            return self._result(scenario_id, passed, active=active)
        finally:
            runtime.close()

    def _duplicate(self, scenario_id: str) -> ComfortEvalResult:
        runtime = self._runtime()
        try:
            runtime._on_mission_event(self._event(30.0))
            runtime._on_mission_event(self._event(30.0))
            missions = runtime.mission_manager.store.list()
            return self._result(scenario_id, len(missions) == 1, count=len(missions))
        finally:
            runtime.close()

    def _complete(self, scenario_id: str) -> ComfortEvalResult:
        runtime = self._runtime()
        try:
            runtime._on_mission_event(self._event(30.0))
            mission_id = runtime.mission_manager.view()["active"]["mission_id"]
            runtime.accept_mission(mission_id)
            mission = runtime.mission_manager.get(mission_id)
            passed = mission is not None and mission.status.value == "SUCCEEDED"
            return self._result(scenario_id, passed, mission=mission.to_dict())
        finally:
            runtime.close()

    def _read_retry(self, scenario_id: str) -> ComfortEvalResult:
        sdk = SimulatedCockpit()
        runtime = self._runtime(sdk=sdk)
        try:
            sdk.inject_fault("get_climate_status", "DEVICE_UNAVAILABLE")
            runtime._on_mission_event(self._event(30.0))
            mission_id = runtime.mission_manager.view()["active"]["mission_id"]
            runtime.accept_mission(mission_id)
            mission = runtime.mission_manager.get(mission_id)
            read_actions = [
                item
                for item in runtime.tools.execution_history()
                if item.name == "get_climate_status"
            ]
            passed = (
                mission is not None
                and mission.status.value == "SUCCEEDED"
                and len(read_actions) == 3
            )
            return self._result(scenario_id, passed, read_attempts=len(read_actions))
        finally:
            runtime.close()
            sdk.close()

    def _write_retry(self, scenario_id: str) -> ComfortEvalResult:
        sdk = SimulatedCockpit()
        runtime = self._runtime(sdk=sdk)
        try:
            sdk.inject_fault("set_temperature", "TIMEOUT_BEFORE")
            runtime._on_mission_event(self._event(30.0))
            mission_id = runtime.mission_manager.view()["active"]["mission_id"]
            runtime.accept_mission(mission_id)
            mission = runtime.mission_manager.get(mission_id)
            writes = [
                item
                for item in runtime.action_lifecycle.records()
                if item.skill_name == "set_temperature"
            ]
            passed = (
                mission is not None
                and mission.status.value == "SUCCEEDED"
                and len(writes) == 2
            )
            return self._result(scenario_id, passed, write_attempts=len(writes))
        finally:
            runtime.close()
            sdk.close()

    def _bounded_failure(self, scenario_id: str) -> ComfortEvalResult:
        sdk = SimulatedCockpit()
        runtime = self._runtime(sdk=sdk)
        try:
            sdk.inject_fault("set_temperature", "DEVICE_UNAVAILABLE", count=2)
            runtime._on_mission_event(self._event(30.0))
            mission_id = runtime.mission_manager.view()["active"]["mission_id"]
            runtime.accept_mission(mission_id)
            mission = runtime.mission_manager.get(mission_id)
            writes = [
                item
                for item in runtime.action_lifecycle.records()
                if item.skill_name == "set_temperature"
            ]
            passed = (
                mission is not None
                and mission.status.value == "FAILED"
                and len(writes) == 2
            )
            return self._result(scenario_id, passed, write_attempts=len(writes))
        finally:
            runtime.close()
            sdk.close()

    def _verification_mismatch(self, scenario_id: str) -> ComfortEvalResult:
        runtime = self._runtime()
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
            runtime._on_mission_event(self._event(30.0))
            mission_id = runtime.mission_manager.view()["active"]["mission_id"]
            runtime.accept_mission(mission_id)
            mission = runtime.mission_manager.get(mission_id)
            passed = mission is not None and mission.reason == "VERIFY_MISMATCH"
            return self._result(
                scenario_id, passed, reason=mission.reason if mission else None
            )
        finally:
            runtime.tools.get("get_climate_status").handler = original
            runtime.close()
