from __future__ import annotations

import time

from dataclasses import dataclass
from enum import StrEnum
from typing import Callable

from modules.vehicle_ai.world.observation import ObservationEnvelope


class ObservationStatus(StrEnum):
    ACCEPTED = "ACCEPTED"
    DUPLICATE = "DUPLICATE"
    OUT_OF_ORDER = "OUT_OF_ORDER"
    STALE = "STALE"
    INVALID = "INVALID"


@dataclass(frozen=True)
class QualityDecision:
    """一次观测质量判定。"""

    status: ObservationStatus
    reason: str
    age_ms: int
    previous_sequence: int | None
    previous_capture_timestamp_ms: int | None

    @property
    def accepted(self) -> bool:
        return self.status is ObservationStatus.ACCEPTED


@dataclass
class _SourceReceipt:
    sequence: int | None
    capture_timestamp_ms: int
    receive_timestamp_ms: int


class ObservationQualityTracker:
    """按来源检查观测有效性、重复、乱序和过期。"""

    def __init__(
        self,
        max_age_ms: dict[str, int] | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self.max_age_ms = dict(
            max_age_ms
            or {
                "cabin_perception": 2_000,
                "driving_perception": 1_000,
                "vehicle_state": 2_000,
                "replay": 120_000,
            }
        )
        if any(
            type(value) is not int or value < 0 for value in self.max_age_ms.values()
        ):
            raise ValueError("max_age_ms values must be nonnegative integers")
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._receipts: dict[str, _SourceReceipt] = {}

    def evaluate(
        self,
        envelope: ObservationEnvelope,
        *,
        now_ms: int | None = None,
        commit: bool = True,
    ) -> QualityDecision:
        """判定观测质量，只有接受的观测才推进来源游标。"""

        current = self._clock_ms() if now_ms is None else now_ms
        if type(current) is not int or current < 0:
            raise ValueError("now_ms must be a nonnegative integer")
        age_ms = max(0, current - envelope.receive_timestamp_ms)
        previous = self._receipts.get(envelope.source)
        previous_sequence = previous.sequence if previous else None
        previous_capture = previous.capture_timestamp_ms if previous else None

        if not envelope.valid:
            return QualityDecision(
                ObservationStatus.INVALID,
                envelope.quality_reason or "observation marked invalid",
                age_ms,
                previous_sequence,
                previous_capture,
            )
        if previous is not None:
            if (
                envelope.sequence is not None
                and previous.sequence is not None
                and envelope.sequence == previous.sequence
            ):
                return QualityDecision(
                    ObservationStatus.DUPLICATE,
                    "sequence already accepted",
                    age_ms,
                    previous_sequence,
                    previous_capture,
                )
            if envelope.sequence is not None and previous.sequence is not None:
                if envelope.sequence < previous.sequence:
                    return QualityDecision(
                        ObservationStatus.OUT_OF_ORDER,
                        "sequence is older than the accepted source sequence",
                        age_ms,
                        previous_sequence,
                        previous_capture,
                    )
            elif envelope.capture_timestamp_ms < previous.capture_timestamp_ms:
                return QualityDecision(
                    ObservationStatus.OUT_OF_ORDER,
                    "capture timestamp is older than the accepted source timestamp",
                    age_ms,
                    previous_sequence,
                    previous_capture,
                )

        limit = self.max_age_ms.get(envelope.source)
        if limit is not None and age_ms > limit:
            return QualityDecision(
                ObservationStatus.STALE,
                f"observation age {age_ms}ms exceeds {limit}ms",
                age_ms,
                previous_sequence,
                previous_capture,
            )

        decision = QualityDecision(
            ObservationStatus.ACCEPTED,
            "observation accepted",
            age_ms,
            previous_sequence,
            previous_capture,
        )
        if commit:
            self._receipts[envelope.source] = _SourceReceipt(
                sequence=envelope.sequence,
                capture_timestamp_ms=envelope.capture_timestamp_ms,
                receive_timestamp_ms=envelope.receive_timestamp_ms,
            )
        return decision

    def source_status(
        self, source: str, *, now_ms: int | None = None
    ) -> ObservationStatus:
        """返回来源当前的新鲜度状态。"""

        receipt = self._receipts.get(source)
        if receipt is None:
            return ObservationStatus.STALE
        current = self._clock_ms() if now_ms is None else now_ms
        limit = self.max_age_ms.get(source)
        if limit is not None and current - receipt.receive_timestamp_ms > limit:
            return ObservationStatus.STALE
        return ObservationStatus.ACCEPTED

    def receipts(self) -> dict[str, dict[str, int | None]]:
        """返回来源游标的独立副本。"""

        return {
            source: {
                "sequence": receipt.sequence,
                "capture_timestamp_ms": receipt.capture_timestamp_ms,
                "receive_timestamp_ms": receipt.receive_timestamp_ms,
            }
            for source, receipt in self._receipts.items()
        }
