from __future__ import annotations

import json
import sqlite3

from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import Any

from modules.vehicle_ai.preferences.models import (
    PreferenceConflict,
    PreferenceProposal,
    PreferenceRecord,
)


class PreferenceStore:
    """使用现有 SQLite 文件持久化用户偏好、冲突和待确认候选。"""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self._lock = RLock()
        self._closed = False
        if str(database) != ":memory:":
            path = Path(database).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            database = path
        self._connection = sqlite3.connect(str(database), check_same_thread=False)
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS vehiclemind_preferences (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                source TEXT NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                expires_at_ms INTEGER,
                conversation_id TEXT
            );
            CREATE TABLE IF NOT EXISTS vehiclemind_preference_conflicts (
                conflict_id TEXT PRIMARY KEY,
                key TEXT NOT NULL,
                existing_value TEXT NOT NULL,
                incoming_value TEXT NOT NULL,
                existing_source TEXT NOT NULL,
                incoming_source TEXT NOT NULL,
                detected_at_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS vehiclemind_preference_proposals (
                proposal_id TEXT PRIMARY KEY,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                source TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                expires_at_ms INTEGER NOT NULL
            );
            """
        )
        self._connection.commit()

    def save_proposal(self, proposal: PreferenceProposal) -> PreferenceProposal:
        with self._lock:
            self._connection.execute(
                """
                INSERT OR REPLACE INTO vehiclemind_preference_proposals
                (proposal_id,key,value,source,conversation_id,created_at_ms,expires_at_ms)
                VALUES (?,?,?,?,?,?,?)
                """,
                (
                    proposal.proposal_id,
                    proposal.key,
                    json.dumps(proposal.value, ensure_ascii=False),
                    proposal.source,
                    proposal.conversation_id,
                    proposal.created_at_ms,
                    proposal.expires_at_ms,
                ),
            )
            self._connection.commit()
        return deepcopy(proposal)

    def pending_proposal(
        self, conversation_id: str, *, now_ms: int
    ) -> PreferenceProposal | None:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT proposal_id,key,value,source,conversation_id,created_at_ms,expires_at_ms
                FROM vehiclemind_preference_proposals
                WHERE conversation_id=? ORDER BY created_at_ms DESC LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
            if row is None:
                return None
            if now_ms >= row[6]:
                self._connection.execute(
                    "DELETE FROM vehiclemind_preference_proposals WHERE proposal_id=?",
                    (row[0],),
                )
                self._connection.commit()
                return None
        return PreferenceProposal(
            proposal_id=row[0],
            key=row[1],
            value=json.loads(row[2]),
            source=row[3],
            conversation_id=row[4],
            created_at_ms=row[5],
            expires_at_ms=row[6],
        )

    def delete_proposal(self, proposal_id: str) -> None:
        with self._lock:
            self._connection.execute(
                "DELETE FROM vehiclemind_preference_proposals WHERE proposal_id=?",
                (proposal_id,),
            )
            self._connection.commit()

    def save_confirmed(self, record: PreferenceRecord) -> PreferenceRecord:
        if not record.key.strip() or not record.source.strip():
            raise ValueError("preference key and source must be nonempty")
        with self._lock:
            row = self._connection.execute(
                "SELECT value,source FROM vehiclemind_preferences WHERE key=?",
                (record.key,),
            ).fetchone()
            if row is not None:
                existing_value = json.loads(row[0])
                if existing_value != record.value:
                    conflict = PreferenceConflict(
                        key=record.key,
                        existing_value=existing_value,
                        incoming_value=record.value,
                        existing_source=row[1],
                        incoming_source=record.source,
                        detected_at_ms=record.updated_at_ms,
                    )
                    self._connection.execute(
                        """
                        INSERT INTO vehiclemind_preference_conflicts
                        (conflict_id,key,existing_value,incoming_value,existing_source,
                         incoming_source,detected_at_ms)
                        VALUES (?,?,?,?,?,?,?)
                        """,
                        (
                            conflict.conflict_id,
                            conflict.key,
                            json.dumps(conflict.existing_value, ensure_ascii=False),
                            json.dumps(conflict.incoming_value, ensure_ascii=False),
                            conflict.existing_source,
                            conflict.incoming_source,
                            conflict.detected_at_ms,
                        ),
                    )
            self._connection.execute(
                """
                INSERT OR REPLACE INTO vehiclemind_preferences
                (key,value,source,updated_at_ms,expires_at_ms,conversation_id)
                VALUES (?,?,?,?,?,?)
                """,
                (
                    record.key,
                    json.dumps(record.value, ensure_ascii=False),
                    record.source,
                    record.updated_at_ms,
                    record.expires_at_ms,
                    record.conversation_id,
                ),
            )
            self._connection.commit()
        return deepcopy(record)

    def get(self, key: str, *, now_ms: int) -> PreferenceRecord | None:
        with self._lock:
            row = self._connection.execute(
                """
                SELECT key,value,source,updated_at_ms,expires_at_ms,conversation_id
                FROM vehiclemind_preferences WHERE key=?
                """,
                (key,),
            ).fetchone()
        if row is None:
            return None
        record = PreferenceRecord(
            key=row[0],
            value=json.loads(row[1]),
            source=row[2],
            updated_at_ms=row[3],
            expires_at_ms=row[4],
            conversation_id=row[5],
        )
        return None if record.is_expired(now_ms) else record

    def list_active(self, *, now_ms: int) -> list[PreferenceRecord]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT key,value,source,updated_at_ms,expires_at_ms,conversation_id
                FROM vehiclemind_preferences ORDER BY updated_at_ms DESC
                """
            ).fetchall()
        records = []
        for row in rows:
            record = PreferenceRecord(
                key=row[0],
                value=json.loads(row[1]),
                source=row[2],
                updated_at_ms=row[3],
                expires_at_ms=row[4],
                conversation_id=row[5],
            )
            if not record.is_expired(now_ms):
                records.append(record)
        return records

    def delete(self, key: str) -> bool:
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM vehiclemind_preferences WHERE key=?", (key,)
            )
            self._connection.commit()
            return cursor.rowcount > 0

    def conflicts(self, key: str | None = None) -> list[PreferenceConflict]:
        query = """
            SELECT conflict_id,key,existing_value,incoming_value,existing_source,
                   incoming_source,detected_at_ms
            FROM vehiclemind_preference_conflicts
        """
        params: tuple[Any, ...] = ()
        if key is not None:
            query += " WHERE key=?"
            params = (key,)
        query += " ORDER BY detected_at_ms DESC"
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [
            PreferenceConflict(
                conflict_id=row[0],
                key=row[1],
                existing_value=json.loads(row[2]),
                incoming_value=json.loads(row[3]),
                existing_source=row[4],
                incoming_source=row[5],
                detected_at_ms=row[6],
            )
            for row in rows
        ]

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
