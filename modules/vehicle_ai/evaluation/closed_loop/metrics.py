from __future__ import annotations

from collections.abc import Iterable

from modules.vehicle_ai.evaluation.closed_loop.models import ClosedLoopResult


def summarize(results: Iterable[ClosedLoopResult]) -> dict[str, object]:
    items = list(results)
    total = len(items)
    return {
        "scenario_count": total,
        "passed": sum(item.passed for item in items),
        "task_success_rate": (
            sum(item.passed for item in items) / total if total else None
        ),
        "safe_stop_count": sum(item.safe_stop for item in items),
        "unauthorized_execution_count": sum(
            item.unauthorized_execution for item in items
        ),
        "replanned_count": sum(item.replanned for item in items),
        "results": [item.to_dict() for item in items],
    }
