"""浏览器仿真控制入口：只改变环境，不绕过 Agent 执行车机命令。"""

from modules.vehicle_ai.tools.cockpit import sync_cockpit


FIELDS = {
    "advance": {"action", "seconds"},
    "driving": {"action", "enabled"},
    "plug": {"action", "enabled"},
    "low_battery": {"action"},
    "fatigue": {"action"},
    "normal": {"action"},
    "high_temperature": {"action"},
    "low_temperature": {"action"},
    "incoming_call": {"action"},
    "fault": {"action", "tool", "mode"},
    "mission": {"action", "command", "mission_id"},
}


def apply_simulation(runtime, payload: dict):
    action = payload.get("action")
    if (
        not isinstance(action, str)
        or action not in FIELDS
        or set(payload) != FIELDS[action]
    ):
        raise ValueError("仿真操作或参数无效")
    sdk = runtime.sdk
    if action in {"driving", "plug"} and type(payload["enabled"]) is not bool:
        raise ValueError("enabled 必须是布尔值")
    if action == "advance":
        seconds = payload["seconds"]
        if type(seconds) not in (float, int) or not 0 < seconds <= 3600:
            raise ValueError("每次仿真推进必须在 0 到 3600 秒之间")
        sdk.advance(seconds)
    elif action == "driving":
        sdk.ingest(
            "vehicle",
            {
                "speed_kmh": 60 if payload["enabled"] else 0,
                "gear": "D" if payload["enabled"] else "P",
            },
        )
    elif action == "plug":
        sdk.ingest("energy", {"plugged_in": payload["enabled"]})
    elif action == "low_battery":
        sdk.ingest("energy", {"battery_percent": 12})
    elif action in {"fatigue", "normal"}:
        fatigue = action == "fatigue"
        sdk.ingest(
            "perception",
            {"kind": "driver_state", "value": "DROWSY" if fatigue else "NORMAL"},
        )
        runtime.update_cabin(
            presence="PRESENT",
            driver_state="DROWSY" if fatigue else "NORMAL",
            risk="HIGH" if fatigue else "LOW",
        )
    elif action in {"high_temperature", "low_temperature"}:
        sdk.ingest(
            "climate",
            {"current_temperature_c": 30 if action == "high_temperature" else 15},
        )
        runtime.update_vehicle()
    elif action == "incoming_call":
        sdk.ingest("communication", {"incoming_contact_id": "contact_001"})
    elif action == "mission":
        mission_id = payload["mission_id"]
        command = payload["command"]
        if command == "accept":
            runtime.accept_mission(mission_id)
        elif command == "pause":
            runtime.mission_manager.pause(mission_id)
        elif command == "resume":
            runtime.mission_manager.resume(mission_id)
        elif command == "cancel":
            runtime.mission_manager.cancel(mission_id)
        else:
            raise ValueError("Mission 命令无效")
    else:
        if not isinstance(payload["tool"], str) or not isinstance(payload["mode"], str):
            raise ValueError("故障工具与模式必须是字符串")
        sdk.inject_fault(payload["tool"], payload["mode"])
    sync_cockpit(sdk, runtime.context_manager)
