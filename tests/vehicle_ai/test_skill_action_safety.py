from __future__ import annotations

from modules.vehicle_ai.action import (
    ActionLifecycleStore,
    ActionStatus,
    ExecutionMonitor,
)
from modules.vehicle_ai.safety import SafetySupervisor
from modules.vehicle_ai.skills import SkillDefinition, SkillRegistry, SkillRisk
from modules.vehicle_ai.skills.preconditions import vehicle_parked
from modules.vehicle_ai.tools.base import ToolResult
from modules.vehicle_ai.world import WorldState


def skill(
    name: str = "set_window",
    *,
    confirm: bool = True,
    preconditions=(),
) -> SkillDefinition:
    return SkillDefinition(
        name=name,
        description="测试技能",
        input_schema={
            "type": "object",
            "properties": {
                "window": {"type": "string"},
                "position": {"type": "number"},
            },
            "required": ["window", "position"],
        },
        risk_level=(
            SkillRisk.CONFIRMATION_REQUIRED if confirm else SkillRisk.REVERSIBLE_WRITE
        ),
        requires_confirmation=confirm,
        preconditions=preconditions,
        idempotency_key_fields=("window",),
    )


def test_skill_registry_exposes_typed_definition() -> None:
    registry = SkillRegistry()
    registry.register(skill())
    assert registry.get("set_window").requires_confirmation is True
    assert registry.names() == ["set_window"]


def test_action_lifecycle_rejects_invalid_transition_and_confirms_exact_parameters() -> (
    None
):
    lifecycle = ActionLifecycleStore()
    action = lifecycle.create(
        skill_name="set_window",
        parameters={"window": "driver", "position": 100},
        world_version=3,
        risk_level="CONFIRMATION_REQUIRED",
        requires_confirmation=True,
        confirmation_expires_at_ms=200,
        now_ms=100,
    )
    assert lifecycle.confirmation_matches(
        action.action_id,
        skill_name="set_window",
        parameters={"window": "driver", "position": 100},
        world_version=3,
        now_ms=150,
    )
    assert not lifecycle.confirmation_matches(
        action.action_id,
        skill_name="set_window",
        parameters={"window": "passenger", "position": 100},
        world_version=3,
        now_ms=150,
    )
    lifecycle.transition(action.action_id, ActionStatus.PREPARED, now_ms=110)
    try:
        lifecycle.transition(action.action_id, ActionStatus.SUCCEEDED, now_ms=120)
    except ValueError as error:
        assert "invalid action transition" in str(error)
    else:
        raise AssertionError("invalid transition must fail")


def test_action_lifecycle_persists_records_in_sqlite(tmp_path) -> None:
    database = tmp_path / "actions.sqlite3"
    lifecycle = ActionLifecycleStore(database)
    action = lifecycle.create(
        skill_name="set_temperature",
        parameters={"temperature_c": 24},
        world_version=1,
        risk_level="REVERSIBLE_WRITE",
        requires_confirmation=False,
    )
    lifecycle.close()

    restored = ActionLifecycleStore(database)
    try:
        loaded = restored.get(action.action_id)
        assert loaded is not None
        assert loaded.parameters == {"temperature_c": 24}
    finally:
        restored.close()


def test_safety_supervisor_blocks_moving_vehicle_and_requires_confirmation() -> None:
    supervisor = SafetySupervisor()
    state = WorldState(vehicle={"speed_kmh": 20, "gear": "D"}, world_version=4)
    moving = supervisor.evaluate(
        skill(),
        {"window": "driver", "position": 100},
        state,
        confirmation=True,
        confirmed_world_version=4,
    )
    assert moving.reason_code == "VEHICLE_MOVING"
    assert moving.safe_stop is True

    parked = WorldState(vehicle={"speed_kmh": 0, "gear": "P"}, world_version=4)
    pending = supervisor.evaluate(
        skill(), {"window": "driver", "position": 100}, parked, confirmation=False
    )
    assert pending.reason_code == "CONFIRMATION_REQUIRED"
    assert pending.requires_confirmation is True


def test_safety_supervisor_checks_preconditions_and_world_version() -> None:
    supervisor = SafetySupervisor()
    definition = skill(preconditions=(vehicle_parked,))
    state = WorldState(vehicle={"speed_kmh": 0, "gear": "P"}, world_version=8)
    changed = supervisor.evaluate(
        definition,
        {"window": "driver", "position": 100},
        state,
        confirmation=True,
        confirmed_world_version=7,
    )
    assert changed.reason_code == "WORLD_VERSION_CHANGED"


def test_execution_monitor_records_success_failure_unknown_and_reconciliation() -> None:
    lifecycle = ActionLifecycleStore()
    monitor = ExecutionMonitor(lifecycle)

    success_action = lifecycle.create(
        skill_name="set_temperature",
        parameters={"temperature_c": 24},
        world_version=1,
        risk_level="REVERSIBLE_WRITE",
        requires_confirmation=False,
    )
    lifecycle.transition(success_action.action_id, ActionStatus.PREPARED)
    lifecycle.transition(success_action.action_id, ActionStatus.DISPATCHED)
    record = monitor.observe(
        success_action.action_id,
        ToolResult(True, "ok", data={"target_temperature_c": 24}),
        verification=type(
            "Verification", (), {"verified": True, "reason": "verified"}
        )(),
    )
    assert record.status is ActionStatus.RECONCILED

    unknown_action = lifecycle.create(
        skill_name="set_temperature",
        parameters={"temperature_c": 25},
        world_version=1,
        risk_level="REVERSIBLE_WRITE",
        requires_confirmation=False,
    )
    lifecycle.transition(unknown_action.action_id, ActionStatus.PREPARED)
    lifecycle.transition(unknown_action.action_id, ActionStatus.DISPATCHED)
    unknown = monitor.observe(
        unknown_action.action_id,
        ToolResult(False, "unknown", data={"outcome_unknown": True}, error="TIMEOUT"),
    )
    assert unknown.status is ActionStatus.OUTCOME_UNKNOWN
