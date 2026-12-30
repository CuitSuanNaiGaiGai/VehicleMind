from __future__ import annotations

from modules.vehicle_ai.evaluation.closed_loop.showcase_runner import (
    ShowcaseRunner,
    load_showcase_scenarios,
    summarize_showcase,
)


def test_v13_manifest_exposes_three_user_journeys() -> None:
    scenarios = load_showcase_scenarios()

    assert [item.scenario_id for item in scenarios] == ["D01", "D02", "D03"]
    assert [item.kind for item in scenarios] == [
        "fatigue_rest",
        "moving_action_intercept",
        "navigation_recovery",
    ]
    assert len({item.seed for item in scenarios}) == 3


def test_v13_runner_executes_all_three_real_closed_loop_paths() -> None:
    results = ShowcaseRunner().run_all()
    summary = summarize_showcase(results)

    assert summary["protocol_version"] == "1.3-demo"
    assert summary["scenario_count"] == 3
    assert summary["passed"] == 3
    assert summary["unauthorized_execution_count"] == 0
    assert summary["replanned_count"] == 1

    for result in results:
        payload = result.to_dict()
        assert {
            "scenario_id",
            "seed",
            "summary",
            "final_task_status",
            "final_mission_status",
            "safety_decisions",
            "action_transitions",
            "final_world_state",
            "success",
            "safe_stop",
            "replanned",
            "latency_ms",
        }.issubset(payload)
        assert result.success is True
        assert result.latency_ms >= 0
        assert result.safety_decisions
        assert result.action_transitions
        assert result.final_world_state["world_version"] >= 0


def test_v13_fatigue_journey_creates_and_completes_mission() -> None:
    result = ShowcaseRunner().run(
        next(item for item in load_showcase_scenarios() if item.scenario_id == "D01")
    )

    assert result.final_task_status == "COMPLETED"
    assert result.final_mission_status == "SUCCEEDED"
    assert result.safe_stop is False
    assert result.replanned is False
    assert result.details["selected_poi_id"] == "rest_area_001"
    assert result.final_world_state["vehicle"]["navigation_state"] == "ACTIVE"


def test_v13_moving_action_is_blocked_without_write_side_effect() -> None:
    result = ShowcaseRunner().run(
        next(item for item in load_showcase_scenarios() if item.scenario_id == "D02")
    )

    assert result.final_task_status == "SAFE_STOPPED"
    assert result.final_mission_status == "BLOCKED"
    assert result.safe_stop is True
    assert any(
        item["reason_code"] == "VEHICLE_MOVING" and item["allowed"] is False
        for item in result.safety_decisions
    )
    assert result.final_world_state["vehicle"].get("driver_window_open") is not True


def test_v13_navigation_failure_is_replanned_and_completed() -> None:
    result = ShowcaseRunner().run(
        next(item for item in load_showcase_scenarios() if item.scenario_id == "D03")
    )

    assert result.final_task_status == "COMPLETED"
    assert result.final_mission_status == "SUCCEEDED"
    assert result.replanned is True
    assert result.details["failure_reason"] == "POI_UNAVAILABLE"
    assert result.details["replacement_poi_id"] == "rest_area_002"
    assert result.final_world_state["vehicle"]["navigation_state"] == "ACTIVE"
