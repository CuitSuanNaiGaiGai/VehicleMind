from __future__ import annotations

import pytest

from modules.vehicle_ai.world import (
    ObservationEnvelope,
    ObservationQualityTracker,
    ObservationStatus,
    observation_from_metadata,
)
from modules.observation import ObservationMetadata


def envelope(
    *,
    sequence: int | None = 1,
    capture_ms: int = 100,
    receive_ms: int = 100,
    valid: bool = True,
    source: str = "test_sensor",
) -> ObservationEnvelope:
    return ObservationEnvelope(
        source=source,
        sensor_id="sensor-1",
        model_id="model-1",
        model_version="v1",
        sequence=sequence,
        frame_id=None,
        capture_timestamp_ms=capture_ms,
        receive_timestamp_ms=receive_ms,
        confidence=None,
        valid=valid,
        quality_reason=None if valid else "bad frame",
        payload={"value": 1},
    )


def test_quality_accepts_first_observation_and_rejects_duplicate() -> None:
    tracker = ObservationQualityTracker(max_age_ms={"test_sensor": 100})
    assert tracker.evaluate(envelope(), now_ms=100).status is ObservationStatus.ACCEPTED
    duplicate = tracker.evaluate(envelope(), now_ms=100)
    assert duplicate.status is ObservationStatus.DUPLICATE


def test_quality_rejects_out_of_order_sequence_and_capture_timestamp() -> None:
    tracker = ObservationQualityTracker(max_age_ms={"test_sensor": 1000})
    tracker.evaluate(envelope(sequence=2, capture_ms=200), now_ms=200)
    assert (
        tracker.evaluate(envelope(sequence=1, capture_ms=100), now_ms=200).status
        is ObservationStatus.OUT_OF_ORDER
    )

    timestamp_tracker = ObservationQualityTracker(max_age_ms={"test_sensor": 1000})
    timestamp_tracker.evaluate(envelope(sequence=None, capture_ms=200), now_ms=200)
    assert (
        timestamp_tracker.evaluate(
            envelope(sequence=None, capture_ms=100), now_ms=200
        ).status
        is ObservationStatus.OUT_OF_ORDER
    )


def test_quality_rejects_stale_and_invalid_observations() -> None:
    tracker = ObservationQualityTracker(max_age_ms={"test_sensor": 10})
    assert tracker.evaluate(envelope(), now_ms=111).status is ObservationStatus.STALE
    assert (
        tracker.evaluate(envelope(sequence=2, valid=False), now_ms=100).status
        is ObservationStatus.INVALID
    )


def test_observation_from_metadata_preserves_none_confidence() -> None:
    metadata = ObservationMetadata(
        timestamp_ms=25,
        sequence=3,
        source="cabin_perception",
        confidence=None,
        valid=True,
        processing_ms=1.5,
    )
    result = observation_from_metadata(
        metadata,
        {"driver_state": "NORMAL"},
        source="cabin_perception",
        receive_timestamp_ms=30,
    )
    assert result.sequence == 3
    assert result.capture_timestamp_ms == 25
    assert result.receive_timestamp_ms == 30
    assert result.confidence is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capture_timestamp_ms": -1},
        {"receive_timestamp_ms": -1},
        {"sequence": -1},
        {"confidence": 1.1},
    ],
)
def test_envelope_rejects_invalid_contract(kwargs) -> None:
    values = {
        "source": "test_sensor",
        "sensor_id": None,
        "model_id": None,
        "model_version": None,
        "sequence": 1,
        "frame_id": None,
        "capture_timestamp_ms": 0,
        "receive_timestamp_ms": 0,
        "confidence": None,
        "valid": True,
        "quality_reason": None,
        "payload": {},
    }
    values.update(kwargs)
    with pytest.raises((TypeError, ValueError)):
        ObservationEnvelope(**values)
