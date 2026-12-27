from modules.vehicle_ai.evaluation.closed_loop.mission_runner import (
    MissionScenarioRunner,
)


def test_mission_v12_has_twelve_passing_scenarios() -> None:
    results = MissionScenarioRunner().run_all()
    assert len(results) == 12
    assert all(item.passed for item in results)
