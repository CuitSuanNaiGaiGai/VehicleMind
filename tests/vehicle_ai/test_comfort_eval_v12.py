from modules.vehicle_ai.evaluation.closed_loop.comfort_runner import (
    ComfortMissionScenarioRunner,
)


def test_comfort_mission_has_ten_passing_scenarios() -> None:
    results = ComfortMissionScenarioRunner().run_all()
    assert len(results) == 10
    assert all(item.passed for item in results), results
