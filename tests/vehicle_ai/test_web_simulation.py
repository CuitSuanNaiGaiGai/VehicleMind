from __future__ import annotations

from apps.vehicle_ai_demo.web_simulation import apply_simulation
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.runtime import VehicleMindRuntime
from modules.vehicle_ai.sdk import SimulatedCockpit


def test_web_temperature_simulation_creates_comfort_mission() -> None:
    sdk = SimulatedCockpit()
    runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
        enable_event_recommendations=False,
        sdk=sdk,
    )
    try:
        apply_simulation(runtime, {"action": "high_temperature"})
        active = runtime.mission_manager.view()["active"]
        assert active is not None
        assert active["mission_type"] == "ComfortMission"
        assert active["status"] == "PROPOSED"
    finally:
        runtime.close()
        sdk.close()
