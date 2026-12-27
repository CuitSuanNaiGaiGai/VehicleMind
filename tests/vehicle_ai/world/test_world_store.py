from __future__ import annotations

from modules.vehicle_ai.world import (
    ObservationEnvelope,
    ObservationQualityTracker,
    ObservationStatus,
    WorldStateStore,
)


def make_envelope(
    *,
    source: str,
    sequence: int | None,
    timestamp_ms: int,
    confidence: float | None = None,
) -> ObservationEnvelope:
    return ObservationEnvelope(
        source=source,
        sensor_id=None,
        model_id=None,
        model_version=None,
        sequence=sequence,
        frame_id=None,
        capture_timestamp_ms=timestamp_ms,
        receive_timestamp_ms=timestamp_ms,
        confidence=confidence,
        valid=True,
        quality_reason=None,
        payload={},
    )


def test_store_versions_updates_and_keeps_history() -> None:
    store = WorldStateStore(
        quality_tracker=ObservationQualityTracker(
            max_age_ms={"sensor": 1000}, clock_ms=lambda: 100
        )
    )
    first = store.ingest(
        make_envelope(source="sensor", sequence=1, timestamp_ms=10),
        domain="vehicle",
        payload={"speed_kmh": 20},
        now_ms=10,
    )
    second = store.ingest(
        make_envelope(source="sensor", sequence=2, timestamp_ms=20),
        domain="vehicle",
        payload={"speed_kmh": 30},
        now_ms=20,
    )
    assert first.accepted and second.accepted
    assert second.world_version == 2
    assert store.current.vehicle["speed_kmh"] == 30
    assert [item.world_version for item in store.history()] == [1, 2]
    assert store.get_version(1).vehicle["speed_kmh"] == 20


def test_store_rejects_duplicate_without_version_bump() -> None:
    store = WorldStateStore(
        quality_tracker=ObservationQualityTracker(max_age_ms={"sensor": 1000})
    )
    envelope = make_envelope(source="sensor", sequence=1, timestamp_ms=10)
    store.ingest(envelope, domain="driver", payload={"state": "NORMAL"}, now_ms=10)
    duplicate = store.ingest(
        envelope, domain="driver", payload={"state": "DROWSY"}, now_ms=10
    )
    assert duplicate.decision.status is ObservationStatus.DUPLICATE
    assert duplicate.world_version == 1
    assert store.current.driver["state"] == "NORMAL"


def test_store_records_conflict_and_uses_stronger_sequence() -> None:
    store = WorldStateStore(
        quality_tracker=ObservationQualityTracker(
            max_age_ms={"camera_a": 1000, "camera_b": 1000}
        )
    )
    store.ingest(
        make_envelope(source="camera_a", sequence=10, timestamp_ms=100),
        domain="road",
        payload={"traffic_level": "LIGHT"},
        now_ms=100,
    )
    result = store.ingest(
        make_envelope(source="camera_b", sequence=9, timestamp_ms=110),
        domain="road",
        payload={"traffic_level": "HEAVY"},
        now_ms=110,
    )
    assert result.conflict_count == 1
    assert store.current.road["traffic_level"] == "LIGHT"
    assert store.current.conflicts[0].winner_source == "camera_a"


def test_store_tracks_road_entities_with_stable_ids() -> None:
    store = WorldStateStore(
        quality_tracker=ObservationQualityTracker(max_age_ms={"road": 1000})
    )
    first = store.ingest(
        make_envelope(source="road", sequence=1, timestamp_ms=100),
        domain="road",
        payload={
            "vehicle_count": 1,
            "road_entities": [
                {"class_name": "car", "bbox": (0, 0, 100, 100), "confidence": 0.8}
            ],
        },
        now_ms=100,
    )
    first_id = store.current.road_entities[0].track_id
    second = store.ingest(
        make_envelope(source="road", sequence=2, timestamp_ms=200),
        domain="road",
        payload={
            "vehicle_count": 1,
            "road_entities": [
                {"class_name": "car", "bbox": (2, 2, 102, 102), "confidence": 0.9}
            ],
        },
        now_ms=200,
    )
    assert first.accepted and second.accepted
    assert store.current.road_entities[0].track_id == first_id
    assert store.current.road_entities[0].confidence == 0.9
