from __future__ import annotations

import time

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from threading import RLock
from typing import Any

from modules.vehicle_ai.world.conflicts import StateConflict
from modules.vehicle_ai.world.entities import RoadEntityTracker
from modules.vehicle_ai.world.observation import ObservationEnvelope
from modules.vehicle_ai.world.quality import (
    ObservationQualityTracker,
    ObservationStatus,
    QualityDecision,
)
from modules.vehicle_ai.world.state import WorldState


@dataclass(frozen=True)
class StateUpdateResult:
    """一次 WorldState 更新的结果。"""

    accepted: bool
    decision: QualityDecision
    world_version: int
    changed_fields: tuple[str, ...]
    conflict_count: int


@dataclass
class _FieldEvidence:
    source: str
    sequence: int | None
    timestamp_ms: int
    confidence: float | None


def _rank(evidence: _FieldEvidence) -> tuple[int, int, int, int]:
    """优先使用可比较的序号，其次使用置信度和时间。"""

    return (
        1 if evidence.sequence is not None else 0,
        evidence.sequence if evidence.sequence is not None else -1,
        1 if evidence.confidence is not None else 0,
        evidence.timestamp_ms,
    )


class WorldStateStore:
    """保存当前 WorldState、有限版本历史和字段级来源证据。"""

    def __init__(
        self,
        *,
        history_size: int = 100,
        quality_tracker: ObservationQualityTracker | None = None,
        entity_tracker: RoadEntityTracker | None = None,
    ) -> None:
        if type(history_size) is not int or history_size < 1:
            raise ValueError("history_size must be a positive integer")
        self._lock = RLock()
        self._state = WorldState()
        self._history: deque[WorldState] = deque(maxlen=history_size)
        self.quality = quality_tracker or ObservationQualityTracker()
        self.entity_tracker = entity_tracker or RoadEntityTracker()
        self._evidence: dict[tuple[str, str], _FieldEvidence] = {}

    @property
    def current(self) -> WorldState:
        with self._lock:
            return self._state.clone()

    def history(self, limit: int = 20) -> list[WorldState]:
        if limit <= 0:
            return []
        with self._lock:
            return [item.clone() for item in list(self._history)[-limit:]]

    def get_version(self, world_version: int) -> WorldState | None:
        with self._lock:
            if self._state.world_version == world_version:
                return self._state.clone()
            for item in self._history:
                if item.world_version == world_version:
                    return item.clone()
        return None

    def ingest(
        self,
        envelope: ObservationEnvelope,
        *,
        domain: str,
        payload: dict[str, Any],
        now_ms: int | None = None,
    ) -> StateUpdateResult:
        if domain not in {"driver", "vehicle", "road", "navigation"}:
            raise ValueError(f"unsupported world domain: {domain}")
        decision = self.quality.evaluate(envelope, now_ms=now_ms)
        with self._lock:
            if not decision.accepted:
                if decision.status is ObservationStatus.STALE:
                    if envelope.source not in self._state.stale_sources:
                        self._state.stale_sources.append(envelope.source)
                if decision.status is ObservationStatus.INVALID:
                    if envelope.source not in self._state.invalid_sources:
                        self._state.invalid_sources.append(envelope.source)
                return StateUpdateResult(
                    accepted=False,
                    decision=decision,
                    world_version=self._state.world_version,
                    changed_fields=(),
                    conflict_count=len(self._state.conflicts),
                )
            changed: list[str] = []
            conflicts: list[StateConflict] = []
            target = getattr(self._state, domain)
            incoming = deepcopy(payload)
            entities = incoming.pop("road_entities", None)
            for field, value in incoming.items():
                evidence_key = (domain, field)
                existing_evidence = self._evidence.get(evidence_key)
                if (
                    field in target
                    and target[field] != value
                    and existing_evidence is not None
                ):
                    winner = envelope.source
                    reason = "incoming evidence has equal or stronger ordering"
                    incoming_evidence = _FieldEvidence(
                        source=envelope.source,
                        sequence=envelope.sequence,
                        timestamp_ms=envelope.capture_timestamp_ms,
                        confidence=envelope.confidence,
                    )
                    if _rank(existing_evidence) > _rank(incoming_evidence):
                        winner = existing_evidence.source
                        reason = "existing evidence has stronger ordering"
                    conflict = StateConflict(
                        domain=domain,
                        field=field,
                        existing_source=existing_evidence.source,
                        incoming_source=envelope.source,
                        existing_value=deepcopy(target[field]),
                        incoming_value=deepcopy(value),
                        winner_source=winner,
                        reason=reason,
                        timestamp_ms=envelope.capture_timestamp_ms,
                    )
                    conflicts.append(conflict)
                    if winner != envelope.source:
                        continue
                if field not in target or target[field] != value:
                    target[field] = deepcopy(value)
                    changed.append(f"{domain}.{field}")
                self._evidence[evidence_key] = _FieldEvidence(
                    source=envelope.source,
                    sequence=envelope.sequence,
                    timestamp_ms=envelope.capture_timestamp_ms,
                    confidence=envelope.confidence,
                )
            if entities is not None:
                tracked = self.entity_tracker.update(
                    entities,
                    timestamp_ms=envelope.capture_timestamp_ms,
                    source=envelope.source,
                )
                if [item.to_dict() for item in self._state.road_entities] != [
                    item.to_dict() for item in tracked
                ]:
                    self._state.road_entities = deepcopy(tracked)
                    changed.append("road_entities")
            if envelope.source in self._state.stale_sources:
                self._state.stale_sources.remove(envelope.source)
            if envelope.source in self._state.invalid_sources:
                self._state.invalid_sources.remove(envelope.source)
            if conflicts:
                self._state.conflicts.extend(conflicts)
                del self._state.conflicts[:-100]
            if changed or conflicts:
                self._state.world_version += 1
                self._state.updated_at_ms = envelope.receive_timestamp_ms
                self._history.append(self._state.clone())
            return StateUpdateResult(
                accepted=True,
                decision=decision,
                world_version=self._state.world_version,
                changed_fields=tuple(changed),
                conflict_count=len(self._state.conflicts),
            )

    def mark_source_stale(self, source: str) -> None:
        with self._lock:
            if source not in self._state.stale_sources:
                self._state.stale_sources.append(source)

    def source_status(
        self, source: str, *, now_ms: int | None = None
    ) -> ObservationStatus:
        with self._lock:
            return self.quality.source_status(source, now_ms=now_ms)

    def field_evidence(self) -> list[dict[str, Any]]:
        """返回当前 WorldState 字段的来源、时间和置信度证据。"""

        with self._lock:
            return [
                {
                    "domain": domain,
                    "field": field,
                    "source": evidence.source,
                    "sequence": evidence.sequence,
                    "timestamp_ms": evidence.timestamp_ms,
                    "confidence": evidence.confidence,
                }
                for (domain, field), evidence in sorted(self._evidence.items())
            ]

    def prompt_payload(self) -> dict[str, Any]:
        """返回适合注入 Agent 上下文的完整状态和证据。"""

        state = self.current.to_dict()
        for source in self.quality.receipts():
            if self.quality.source_status(source) is ObservationStatus.STALE:
                if source not in state["stale_sources"]:
                    state["stale_sources"].append(source)
        stale_domains = {
            "cabin_perception": "driver",
            "driving_perception": "road",
            "vehicle_state": "vehicle",
        }
        for source in state["stale_sources"]:
            domain = stale_domains.get(source)
            if domain is not None:
                state[domain] = {"quality_status": "STALE", "source": source}
        for source in state["invalid_sources"]:
            domain = stale_domains.get(source)
            if domain is not None:
                state[domain] = {"quality_status": "INVALID", "source": source}
        state["field_evidence"] = self.field_evidence()
        return state

    def apply_tool_result(
        self, result: dict[str, Any], *, at_ms: int | None = None
    ) -> WorldState:
        """把工具结果中明确给出的状态字段写回世界状态。"""

        now = int(time.time() * 1000) if at_ms is None else at_ms
        data = result.get("data") if isinstance(result, dict) else None
        if not isinstance(data, dict):
            return self.current
        payload = data.get("verified_state")
        if not isinstance(payload, dict):
            payload = {
                key: value
                for key, value in data.items()
                if key
                in {
                    "speed_kmh",
                    "gear",
                    "navigation_state",
                    "navigation_destination_id",
                    "navigation_destination",
                    "media_playing",
                    "media_title",
                    "volume",
                    "target_temperature_c",
                    "ac_enabled",
                    "driver_window_open",
                }
            }
        if payload:
            envelope = ObservationEnvelope(
                source="tool_result",
                sensor_id=None,
                model_id=None,
                model_version=None,
                sequence=None,
                frame_id=None,
                capture_timestamp_ms=now,
                receive_timestamp_ms=now,
                confidence=None,
                valid=True,
                quality_reason=None,
                payload=payload,
            )
            self.ingest(envelope, domain="vehicle", payload=payload, now_ms=now)
        return self.current
