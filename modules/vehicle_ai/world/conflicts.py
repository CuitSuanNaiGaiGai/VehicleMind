from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StateConflict:
    """记录不同来源对同一字段给出不一致值的情况。"""

    domain: str
    field: str
    existing_source: str
    incoming_source: str
    existing_value: Any
    incoming_value: Any
    winner_source: str
    reason: str
    timestamp_ms: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "field": self.field,
            "existing_source": self.existing_source,
            "incoming_source": self.incoming_source,
            "existing_value": self.existing_value,
            "incoming_value": self.incoming_value,
            "winner_source": self.winner_source,
            "reason": self.reason,
            "timestamp_ms": self.timestamp_ms,
        }
