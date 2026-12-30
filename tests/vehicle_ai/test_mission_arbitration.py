from __future__ import annotations

from modules.vehicle_ai.action import (
    ActionLifecycleStore,
    ActionStatus,
    ExecutionMonitor,
)
from modules.vehicle_ai.mission import MissionManager, MissionStatus, MissionStore
from modules.vehicle_ai.mission.policies import MissionProposal
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.runtime import VehicleMindRuntime
from modules.vehicle_ai.safety import SafetySupervisor
from modules.vehicle_ai.skills import SkillExecutor, SkillRegistry
from modules.vehicle_ai.task import TaskGraphExecutor, TaskPlanner, TaskStep
from modules.vehicle_ai.world import WorldStateStore


def _manager() -> tuple[MissionStore, MissionManager]:
    store = MissionStore()
    return store, MissionManager(store, WorldStateStore())


def test_higher_priority_mission_blocks_lower_priority_mission() -> None:
    store, manager = _manager()
    try:
        low = manager.create_proposal(
            MissionProposal("ComfortMission", "调节温度", 50, "舒适任务")
        )
        manager.accept(low.mission_id)
        high = manager.create_proposal(
            MissionProposal("SafetyMission", "安全处置", 100, "安全事件")
        )
        accepted = manager.accept(high.mission_id)
        assert accepted.status is MissionStatus.RUNNING
        blocked = manager.get(low.mission_id)
        assert blocked is not None
        assert blocked.status is MissionStatus.BLOCKED
        assert blocked.metadata["blocked_by_mission_id"] == high.mission_id
    finally:
        store.close()


def test_blocked_mission_cannot_execute_a_skill() -> None:
    runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
        enable_event_recommendations=False,
    )
    try:
        low = runtime.mission_manager.create_proposal(
            MissionProposal("ComfortMission", "调节温度", 50, "舒适任务")
        )
        runtime.mission_manager.accept(low.mission_id)
        high = runtime.mission_manager.create_proposal(
            MissionProposal("SafetyMission", "安全处置", 100, "安全事件")
        )
        runtime.mission_manager.accept(high.mission_id)
        skills = SkillRegistry.from_tool_registry(runtime.tools)
        lifecycle = ActionLifecycleStore()
        executor = TaskGraphExecutor(
            skills,
            SkillExecutor(runtime.tools, skills),
            SafetySupervisor(lifecycle),
            lifecycle,
            ExecutionMonitor(lifecycle),
            runtime.world_state_store,
            arbitrator=runtime.mission_manager.arbitrator,
            mission_id=low.mission_id,
        )
        result = executor.run(
            TaskPlanner().from_steps(
                "被阻塞的任务", [TaskStep("read", "get_vehicle_status", {})]
            ),
            now_ms=100,
        )
        assert result.task.status.value == "FAILED"
        assert result.safety_decisions[0]["reason_code"] == "MISSION_BLOCKED"
        assert runtime.tools.execution_history() == ()
        lifecycle.close()
    finally:
        runtime.close()


def test_completed_high_priority_mission_unblocks_lower_priority_mission() -> None:
    store, manager = _manager()
    try:
        low = manager.create_proposal(
            MissionProposal("NavigationMission", "导航", 60, "导航任务")
        )
        manager.accept(low.mission_id)
        high = manager.create_proposal(
            MissionProposal("VehicleControlMission", "车身控制", 80, "车辆任务")
        )
        manager.accept(high.mission_id)
        assert manager.get(low.mission_id).status is MissionStatus.BLOCKED
        manager.transition(high.mission_id, MissionStatus.SUCCEEDED, reason="DONE")
        assert manager.get(low.mission_id).status is MissionStatus.PAUSED
        resumed = manager.resume(low.mission_id)
        assert resumed.status is MissionStatus.RUNNING
    finally:
        store.close()


def test_completed_action_is_kept_when_mission_is_preempted() -> None:
    store, manager = _manager()
    lifecycle = ActionLifecycleStore()
    try:
        low = manager.create_proposal(
            MissionProposal("NavigationMission", "导航", 60, "导航任务")
        )
        manager.accept(low.mission_id)
        action = lifecycle.create(
            skill_name="play_music",
            parameters={"title": "demo"},
            world_version=0,
            risk_level="REVERSIBLE_WRITE",
            requires_confirmation=False,
        )
        lifecycle.transition(action.action_id, ActionStatus.PREPARED)
        lifecycle.transition(action.action_id, ActionStatus.DISPATCHED)
        lifecycle.transition(
            action.action_id,
            ActionStatus.SUCCEEDED,
            result={"success": True},
        )
        high = manager.create_proposal(
            MissionProposal("SafetyMission", "安全处置", 100, "安全事件")
        )
        manager.accept(high.mission_id)
        assert lifecycle.get(action.action_id).status is ActionStatus.SUCCEEDED
    finally:
        lifecycle.close()
        store.close()


def test_paused_high_priority_mission_does_not_block_new_mission() -> None:
    store, manager = _manager()
    try:
        high = manager.create_proposal(
            MissionProposal("SafetyMission", "安全处置", 100, "安全事件")
        )
        manager.accept(high.mission_id)
        manager.pause(high.mission_id)
        low = manager.create_proposal(
            MissionProposal("ComfortMission", "调节温度", 50, "舒适任务")
        )
        accepted = manager.accept(low.mission_id)
        assert accepted.status is MissionStatus.RUNNING
    finally:
        store.close()


def test_arbitration_transitions_preserve_real_update_timestamps() -> None:
    store, manager = _manager()
    try:
        low = manager.create_proposal(
            MissionProposal("ComfortMission", "调节温度", 50, "舒适任务")
        )
        manager.accept(low.mission_id)
        high = manager.create_proposal(
            MissionProposal("SafetyMission", "安全处置", 100, "安全事件")
        )
        manager.accept(high.mission_id)
        blocked = manager.get(low.mission_id)
        assert blocked is not None
        assert blocked.updated_at_ms > 0
        manager.transition(high.mission_id, MissionStatus.SUCCEEDED, reason="DONE")
        unblocked = manager.get(low.mission_id)
        assert unblocked is not None
        assert unblocked.updated_at_ms > 0
    finally:
        store.close()
