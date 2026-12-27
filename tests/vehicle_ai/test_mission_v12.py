from __future__ import annotations

from pathlib import Path

from modules.vehicle_ai.events.events import EventPriority, EventType, VehicleEvent
from modules.vehicle_ai.mission import (
    MissionManager,
    MissionStatus,
    MissionStore,
    ProactiveMissionAgent,
)
from modules.vehicle_ai.mission.policies import MissionProposal
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.runtime import VehicleMindRuntime
from modules.vehicle_ai.world import WorldStateStore


def high_risk_event() -> VehicleEvent:
    return VehicleEvent(
        type=EventType.HIGH_RISK_DETECTED,
        priority=EventPriority.CRITICAL,
        source="cabin_perception",
        message="High driver risk",
        data={"risk": "HIGH"},
    )


def test_mission_store_persists_mission_and_timeline(tmp_path: Path) -> None:
    database = tmp_path / "missions.sqlite3"
    store = MissionStore(database)
    manager = MissionManager(store, WorldStateStore())
    try:
        mission = manager.create_proposal(
            MissionProposal(
                mission_type="RestStopMission",
                goal="寻找休息地点",
                priority=100,
                reason="疲劳",
            ),
            trigger_event_id="event-1",
        )
        assert mission.status is MissionStatus.PROPOSED
        assert mission.task_id is not None
        assert mission.metadata["task_graph"]["steps"]
        assert store.get(mission.mission_id).goal == "寻找休息地点"
        assert store.timeline(mission.mission_id)[0].event_type == "mission_proposed"
    finally:
        store.close()


def test_proactive_agent_deduplicates_active_rest_mission() -> None:
    store = MissionStore()
    manager = MissionManager(store, WorldStateStore())
    try:
        proactive = ProactiveMissionAgent(manager)
        first = proactive.on_event(high_risk_event())
        second = proactive.on_event(high_risk_event())
        assert first is not None
        assert second is None
        assert len(manager.active()) == 1
    finally:
        store.close()


def test_mission_commands_pause_resume_cancel() -> None:
    store = MissionStore()
    manager = MissionManager(store, WorldStateStore())
    try:
        proactive = ProactiveMissionAgent(manager)
        mission = proactive.on_event(high_risk_event())
        assert mission is not None
        assert "已接受" in manager.handle_text("接受建议")
        assert manager.get(mission.mission_id).status is MissionStatus.RUNNING
        assert "已暂停" in manager.handle_text("暂停当前任务")
        assert manager.get(mission.mission_id).status is MissionStatus.PAUSED
        assert "RUNNING" in manager.handle_text("恢复当前任务")
        assert "已取消" in manager.handle_text("取消当前任务")
        assert manager.get(mission.mission_id).status is MissionStatus.CANCELLED
    finally:
        store.close()


def test_runtime_event_creates_persistent_mission() -> None:
    runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
        enable_event_recommendations=False,
    )
    try:
        runtime._on_mission_event(high_risk_event())
        mission_view = runtime.mission_manager.view()
        assert mission_view["active"]["mission_type"] == "RestStopMission"
        assert mission_view["active"]["status"] == "PROPOSED"
        assert mission_view["timeline"]
    finally:
        runtime.close()


def test_accepting_rest_mission_starts_task_graph_and_waits_for_confirmation() -> None:
    runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
        enable_event_recommendations=False,
    )
    try:
        runtime._on_mission_event(high_risk_event())
        answer = runtime.chat("接受建议", debug=False)
        view = runtime.mission_manager.view()
        assert "已接受 Mission" in answer
        assert view["active"]["status"] == "WAITING_USER"
        mission_id = view["active"]["mission_id"]
        pending = runtime.agent.pending_actions.get()
        assert pending is not None
        result = runtime.agent.confirm_pending(pending.action_id)
        assert result.success is True
        assert runtime.mission_manager.get(mission_id).status.value == "SUCCEEDED"
    finally:
        runtime.close()
