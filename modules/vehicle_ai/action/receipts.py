from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ActionReceipt:
    """动作后端返回的可追溯收据。"""

    action_id: str
    idempotency_key: str
    status: str
    observed_at_ms: int
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "idempotency_key": self.idempotency_key,
            "status": self.status,
            "observed_at_ms": self.observed_at_ms,
            "payload": self.payload,
        }
