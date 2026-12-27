from __future__ import annotations

import math

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass
class RoadEntity:
    """道路目标的轻量级跨帧表示。"""

    track_id: str
    category: str
    bbox: tuple[float, float, float, float] | None
    confidence: float | None
    relative_position: tuple[float, float] | None
    estimated_speed: float | None
    first_seen_ms: int
    last_seen_ms: int
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "category": self.category,
            "bbox": self.bbox,
            "confidence": self.confidence,
            "relative_position": self.relative_position,
            "estimated_speed": self.estimated_speed,
            "first_seen_ms": self.first_seen_ms,
            "last_seen_ms": self.last_seen_ms,
            "source": self.source,
        }


def _bbox(value: Any) -> tuple[float, float, float, float] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 4:
        result = tuple(float(item) for item in value)
        if all(math.isfinite(item) for item in result):
            return result[0], result[1], result[2], result[3]
    return None


def _iou(
    left: tuple[float, float, float, float], right: tuple[float, float, float, float]
) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


class RoadEntityTracker:
    """使用类别和 IoU 的确定性短时目标跟踪器。"""

    def __init__(self, *, iou_threshold: float = 0.3, max_gap_ms: int = 1_500) -> None:
        if not 0 < iou_threshold <= 1:
            raise ValueError("iou_threshold must be within (0, 1]")
        if type(max_gap_ms) is not int or max_gap_ms <= 0:
            raise ValueError("max_gap_ms must be a positive integer")
        self.iou_threshold = iou_threshold
        self.max_gap_ms = max_gap_ms
        self._tracks: dict[str, RoadEntity] = {}
        self._next_id = 1

    def _new_id(self) -> str:
        track_id = f"road_track_{self._next_id:06d}"
        self._next_id += 1
        return track_id

    def update(
        self,
        objects: Iterable[Any],
        *,
        timestamp_ms: int,
        source: str,
    ) -> list[RoadEntity]:
        if type(timestamp_ms) is not int or timestamp_ms < 0:
            raise ValueError("timestamp_ms must be a nonnegative integer")
        normalized: list[
            tuple[str, tuple[float, float, float, float] | None, float | None]
        ] = []
        for item in objects:
            if isinstance(item, dict):
                category = str(item.get("class_name", item.get("category", "unknown")))
                box = _bbox(item.get("bbox"))
                confidence = item.get("confidence")
            else:
                category = str(getattr(item, "class_name", "unknown"))
                box = _bbox(
                    (
                        getattr(item, "x1", None),
                        getattr(item, "y1", None),
                        getattr(item, "x2", None),
                        getattr(item, "y2", None),
                    )
                )
                confidence = getattr(item, "confidence", None)
            if confidence is not None:
                confidence = float(confidence)
            normalized.append((category, box, confidence))

        unmatched = set(self._tracks)
        updated: list[RoadEntity] = []
        for category, box, confidence in normalized:
            best_id = None
            best_score = 0.0
            if box is not None:
                for track_id in unmatched:
                    track = self._tracks[track_id]
                    if track.category != category or track.bbox is None:
                        continue
                    score = _iou(track.bbox, box)
                    if score > best_score:
                        best_id, best_score = track_id, score
            if best_id is not None and best_score >= self.iou_threshold:
                track = self._tracks[best_id]
                track.bbox = box
                track.confidence = confidence
                track.last_seen_ms = timestamp_ms
                unmatched.remove(best_id)
                updated.append(track)
            else:
                track = RoadEntity(
                    track_id=self._new_id(),
                    category=category,
                    bbox=box,
                    confidence=confidence,
                    relative_position=None,
                    estimated_speed=None,
                    first_seen_ms=timestamp_ms,
                    last_seen_ms=timestamp_ms,
                    source=source,
                )
                self._tracks[track.track_id] = track
                updated.append(track)

        self._tracks = {
            track_id: track
            for track_id, track in self._tracks.items()
            if timestamp_ms - track.last_seen_ms <= self.max_gap_ms
        }
        return [track for track in updated if track.track_id in self._tracks]

    def active_tracks(self, *, timestamp_ms: int) -> list[RoadEntity]:
        return [
            track
            for track in self._tracks.values()
            if timestamp_ms - track.last_seen_ms <= self.max_gap_ms
        ]
