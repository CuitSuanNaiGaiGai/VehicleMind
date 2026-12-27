from __future__ import annotations

import json
import sqlite3

from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import List

from modules.vehicle_ai.mission.models import (
    Mission,
    MissionStatus,
    MissionTimelineEvent,
)


class MissionStore:
    """SQLite Mission 和 MissionTimeline 持久化。"""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self._lock = RLock()
        self._closed = False
        if str(database) != ":memory:":
            path = Path(database).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            database = path
        self._connection = sqlite3.connect(str(database), check_same_thread=False)
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS vehiclemind_missions "
            "(mission_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS vehiclemind_mission_timeline "
            "(event_id TEXT PRIMARY KEY, mission_id TEXT NOT NULL, "
            "timestamp_ms INTEGER NOT NULL, payload TEXT NOT NULL)"
        )
        self._connection.commit()

    def save(self, mission: Mission) -> Mission:
        with self._lock:
            self._connection.execute(
                "INSERT OR REPLACE INTO vehiclemind_missions(mission_id,payload) VALUES (?,?)",
                (
                    mission.mission_id,
                    json.dumps(mission.to_dict(), ensure_ascii=False),
                ),
            )
            self._connection.commit()
        return deepcopy(mission)

    def get(self, mission_id: str) -> Mission | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT payload FROM vehiclemind_missions WHERE mission_id=?",
                (mission_id,),
            ).fetchone()
        if row is None:
            return None
        return self._from_payload(json.loads(row[0]))

    def list(self, *, statuses: set[MissionStatus] | None = None) -> list[Mission]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT payload FROM vehiclemind_missions ORDER BY rowid DESC"
            ).fetchall()
        missions = [self._from_payload(json.loads(row[0])) for row in rows]
        if statuses is not None:
            missions = [mission for mission in missions if mission.status in statuses]
        return missions

    def append_timeline(self, event: MissionTimelineEvent) -> MissionTimelineEvent:
        with self._lock:
            self._connection.execute(
                "INSERT OR REPLACE INTO vehiclemind_mission_timeline "
                "(event_id,mission_id,timestamp_ms,payload) VALUES (?,?,?,?)",
                (
                    event.event_id,
                    event.mission_id,
                    event.timestamp_ms,
                    json.dumps(event.to_dict(), ensure_ascii=False),
                ),
            )
            self._connection.commit()
        return event

    def timeline(
        self, mission_id: str, *, limit: int = 100
    ) -> List[MissionTimelineEvent]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT payload FROM vehiclemind_mission_timeline "
                "WHERE mission_id=? ORDER BY timestamp_ms DESC LIMIT ?",
                (mission_id, limit),
            ).fetchall()
        events = [self._event_from_payload(json.loads(row[0])) for row in rows]
        return list(reversed(events))

    @staticmethod
    def _from_payload(payload: dict) -> Mission:
        payload = dict(payload)
        payload["status"] = MissionStatus(payload["status"])
        return Mission(**payload)

    @staticmethod
    def _event_from_payload(payload: dict) -> MissionTimelineEvent:
        return MissionTimelineEvent(**payload)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._connection.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
