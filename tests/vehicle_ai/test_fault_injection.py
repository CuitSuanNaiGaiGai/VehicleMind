from __future__ import annotations

from modules.vehicle_ai.sdk import SimulatedCockpit
from modules.vehicle_ai.simulation import DynamicWorld, FaultInjector


def test_fault_plan_is_reproducible_for_same_seed() -> None:
    first = FaultInjector(seed=7).plan(
        ["set_temperature", "start_navigation"],
        ["TIMEOUT_BEFORE", "DEVICE_UNAVAILABLE"],
        count=4,
    )
    second = FaultInjector(seed=7).plan(
        ["set_temperature", "start_navigation"],
        ["TIMEOUT_BEFORE", "DEVICE_UNAVAILABLE"],
        count=4,
    )
    assert first == second


def test_fault_injector_respects_scheduled_step() -> None:
    injector = FaultInjector(seed=3)
    injector.inject("set_temperature", "TIMEOUT_BEFORE", at_step=2)
    assert injector.pop("set_temperature") is None
    injector.advance(2)
    fault = injector.pop("set_temperature")
    assert fault is not None
    assert fault.mode == "TIMEOUT_BEFORE"


def test_simulated_cockpit_records_fault_injection_and_trigger_timeline() -> None:
    sdk = SimulatedCockpit(seed=11)
    try:
        sdk.inject_fault("set_temperature", "TIMEOUT_BEFORE", count=2)
        first = sdk.execute("set_temperature", {"temperature_c": 24})
        second = sdk.execute("set_temperature", {"temperature_c": 24})
        assert first["error"] == "TIMEOUT_BEFORE"
        assert second["error"] == "TIMEOUT_BEFORE"
        timeline = sdk.simulation_timeline()
        assert [item["event_type"] for item in timeline] == [
            "fault_injected",
            "fault_triggered",
            "fault_triggered",
        ]
        assert all(item["payload"]["seed"] == 11 for item in timeline)
    finally:
        sdk.close()


def test_dynamic_world_replays_same_state_updates() -> None:
    first = DynamicWorld(seed=5)
    second = DynamicWorld(seed=5)
    for world in (first, second):
        world.set_vehicle(speed_kmh=60, gear="D")
        world.set_driver_risk("HIGH")
        world.set_road_entities([{"track_id": "t1", "category": "car"}])
        world.advance(2.5)
    assert first == second
