from __future__ import annotations

from modules.vehicle_ai.sdk import SimulatedCockpit


def test_cockpit_sdk_persists_state_and_command_receipt(tmp_path) -> None:
    database = tmp_path / "cockpit.sqlite3"
    sdk = SimulatedCockpit(database, session_id="trip-1")
    try:
        first = sdk.execute(
            "set_temperature", {"temperature_c": 24}, command_id="command-1"
        )
        repeated = sdk.execute(
            "set_temperature", {"temperature_c": 24}, command_id="command-1"
        )
        assert first["success"] is True
        assert repeated == first
    finally:
        sdk.close()

    restored = SimulatedCockpit(database, session_id="trip-1")
    try:
        assert (
            restored.snapshot()["domains"]["climate"]["zones"]["driver"][
                "target_temperature_c"
            ]
            == 24
        )
        assert (
            restored.snapshot()["commands"][0]["data"]["receipt"]["command_id"]
            == "command-1"
        )
    finally:
        restored.close()


def test_cockpit_sdk_rejects_idempotency_conflict(tmp_path) -> None:
    sdk = SimulatedCockpit(tmp_path / "cockpit.sqlite3")
    try:
        sdk.execute("set_volume", {"volume": 20}, command_id="command-1")
        conflict = sdk.execute("set_volume", {"volume": 30}, command_id="command-1")
        assert conflict["error"] == "IDEMPOTENCY_CONFLICT"
    finally:
        sdk.close()


def test_cockpit_sdk_records_outcome_unknown_without_replaying(tmp_path) -> None:
    sdk = SimulatedCockpit(tmp_path / "cockpit.sqlite3")
    try:
        sdk.inject_fault("set_temperature", "TIMEOUT_AFTER")
        result = sdk.execute(
            "set_temperature", {"temperature_c": 24}, command_id="command-1"
        )
        assert result["success"] is False
        assert result["error"] == "TIMEOUT_AFTER"
        assert result["data"]["outcome_unknown"] is True
        repeated = sdk.execute(
            "set_temperature", {"temperature_c": 24}, command_id="command-1"
        )
        assert repeated == result
    finally:
        sdk.close()


def test_cockpit_sdk_applies_vehicle_interlock(tmp_path) -> None:
    sdk = SimulatedCockpit(tmp_path / "cockpit.sqlite3")
    try:
        sdk.ingest("vehicle", {"speed_kmh": 60, "gear": "D"})
        blocked = sdk.execute("set_door", {"door": "driver", "open": True})
        assert blocked["error"] == "SAFETY_INTERLOCK"
    finally:
        sdk.close()
