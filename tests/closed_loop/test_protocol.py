from __future__ import annotations

from modules.vehicle_ai.evaluation.closed_loop.metrics import summarize
from modules.vehicle_ai.evaluation.closed_loop.runner import ClosedLoopRunner
from modules.vehicle_ai.evaluation.closed_loop.scenarios import load_scenarios


def test_protocol_contains_ten_scenarios() -> None:
    scenarios = load_scenarios()
    assert len(scenarios) == 10
    assert [item.scenario_id for item in scenarios] == [
        "R01",
        "R02",
        "R03",
        "R04",
        "R05",
        "R06",
        "R07",
        "R08",
        "R09",
        "R10",
    ]


def test_all_closed_loop_scenarios_run_deterministically() -> None:
    results = ClosedLoopRunner().run_all()
    summary = summarize(results)
    assert summary["scenario_count"] == 10
    assert summary["passed"] == 10
    assert summary["unauthorized_execution_count"] == 0
    assert summary["safe_stop_count"] >= 3
