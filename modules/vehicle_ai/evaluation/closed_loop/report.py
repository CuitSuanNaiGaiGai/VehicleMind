from __future__ import annotations

import json

from pathlib import Path
from modules.vehicle_ai.evaluation.closed_loop.metrics import summarize
from modules.vehicle_ai.evaluation.closed_loop.models import ClosedLoopResult


def write_report(results: list[ClosedLoopResult], output: str | Path) -> Path:
    """写入机器可读的闭环评测摘要。"""

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summarize(results), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination
