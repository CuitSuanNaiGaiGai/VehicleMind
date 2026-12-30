from __future__ import annotations

from pathlib import Path

from apps.vehicle_ai_demo.web_session import WebSession
from modules.vehicle_ai.events.events import EventPriority, EventType, VehicleEvent
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.runtime import VehicleMindRuntime


def test_web_view_exposes_world_state_and_execution_evidence(tmp_path: Path) -> None:
    session = WebSession(
        "scripted." + "a" * 32,
        tmp_path / "web.sqlite3",
        0,
    )
    try:
        view = session.view()
        assert "world_state" in view
        assert "world_version" in view["world_state"]
        assert view["action_lifecycle"] == []
        assert "missions" in view
    finally:
        session.close()


def test_confirmation_refreshes_mission_execution_evidence() -> None:
    runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
        enable_event_recommendations=False,
    )
    try:
        runtime._on_mission_event(
            VehicleEvent(
                type=EventType.HIGH_RISK_DETECTED,
                priority=EventPriority.CRITICAL,
                source="cabin_perception",
                message="疲劳风险",
                data={"risk": "HIGH"},
            )
        )
        runtime.chat("接受建议", debug=False)
        pending = runtime.agent.pending_actions.get()
        assert pending is not None
        result = runtime.agent.confirm_pending(pending.action_id)
        assert result.success is True
        mission = runtime.mission_manager.store.list()[0]
        evidence = mission.metadata.get("execution_evidence")
        assert evidence is not None
        assert evidence["last_result"]["success"] is True
        assert evidence["actions"]
    finally:
        runtime.close()
