from __future__ import annotations

import time

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class PreferenceRecord:
    """一条已经经过用户明确确认的偏好。"""

    key: str
    value: Any
    source: str
    updated_at_ms: int
    expires_at_ms: int | None = None
    conversation_id: str | None = None

    def is_expired(self, now_ms: int | None = None) -> bool:
        if self.expires_at_ms is None:
            return False
        now = int(time.time() * 1000) if now_ms is None else now_ms
        return now >= self.expires_at_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "source": self.source,
            "updated_at_ms": self.updated_at_ms,
            "expires_at_ms": self.expires_at_ms,
            "conversation_id": self.conversation_id,
        }


@dataclass(frozen=True)
class PreferenceConflict:
    """记录同一偏好被不同确认值覆盖的事实。"""

    conflict_id: str = field(default_factory=lambda: uuid4().hex)
    key: str = ""
    existing_value: Any = None
    incoming_value: Any = None
    existing_source: str = ""
    incoming_source: str = ""
    detected_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "key": self.key,
            "existing_value": self.existing_value,
            "incoming_value": self.incoming_value,
            "existing_source": self.existing_source,
            "incoming_source": self.incoming_source,
            "detected_at_ms": self.detected_at_ms,
        }


@dataclass(frozen=True)
class PreferenceProposal:
    """等待用户确认的偏好候选，不代表已经写入偏好存储。"""

    proposal_id: str = field(default_factory=lambda: uuid4().hex)
    key: str = ""
    value: Any = None
    source: str = "user_text"
    conversation_id: str = ""
    created_at_ms: int = field(default_factory=lambda: int(time.time() * 1000))
    expires_at_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "key": self.key,
            "value": self.value,
            "source": self.source,
            "conversation_id": self.conversation_id,
            "created_at_ms": self.created_at_ms,
            "expires_at_ms": self.expires_at_ms,
        }
