from __future__ import annotations

import hashlib
import json
import sqlite3
import time

from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import Any

from modules.vehicle_ai.action.models import ActionRecord, ActionStatus, can_transition


class ActionLifecycleStore:
    """内存中的动作生命周期存储，后续可接入现有 SQLite execution table。"""

    def __init__(self, database: str | Path = ":memory:") -> None:
        self._closed = False
        self._lock = RLock()
        self._actions: dict[str, ActionRecord] = {}
        if str(database) != ":memory:":
            path = Path(database).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            database = path
        self._connection = sqlite3.connect(str(database), check_same_thread=False)
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS vehiclemind_actions "
            "(action_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        self._connection.commit()
        for row in self._connection.execute("SELECT payload FROM vehiclemind_actions"):
            payload = json.loads(row[0])
            payload["status"] = ActionStatus(payload["status"])
            self._actions[payload["action_id"]] = ActionRecord(**payload)

    def _persist(self, record: ActionRecord) -> None:
        self._connection.execute(
            "INSERT OR REPLACE INTO vehiclemind_actions(action_id,payload) VALUES (?,?)",
            (record.action_id, json.dumps(record.to_dict(), ensure_ascii=False)),
        )
        self._connection.commit()

    @staticmethod
    def make_idempotency_key(
        skill_name: str, parameters: dict[str, Any], world_version: int
    ) -> str:
        payload = json.dumps(
            [skill_name, parameters, world_version],
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def create(
        self,
        *,
        skill_name: str,
        parameters: dict[str, Any],
        world_version: int,
        risk_level: str,
        requires_confirmation: bool,
        confirmation_expires_at_ms: int | None = None,
        user_intent: str = "",
        now_ms: int | None = None,
    ) -> ActionRecord:
        now = int(time.time() * 1000) if now_ms is None else now_ms
        record = ActionRecord(
            skill_name=skill_name,
            parameters=deepcopy(parameters),
            world_version=world_version,
            risk_level=risk_level,
            requires_confirmation=requires_confirmation,
            confirmation_expires_at_ms=confirmation_expires_at_ms,
            idempotency_key=self.make_idempotency_key(
                skill_name, parameters, world_version
            ),
            created_at_ms=now,
            updated_at_ms=now,
            user_intent=user_intent,
        )
        with self._lock:
            self._actions[record.action_id] = record
            self._persist(record)
        return deepcopy(record)

    def get(self, action_id: str) -> ActionRecord | None:
        with self._lock:
            record = self._actions.get(action_id)
            return deepcopy(record) if record else None

    def transition(
        self,
        action_id: str,
        status: ActionStatus,
        *,
        result: dict[str, Any] | None = None,
        verification_error: str | None = None,
        now_ms: int | None = None,
    ) -> ActionRecord:
        now = int(time.time() * 1000) if now_ms is None else now_ms
        with self._lock:
            if action_id not in self._actions:
                raise KeyError(f"unknown action: {action_id}")
            record = self._actions[action_id]
            if record.status != status and not can_transition(record.status, status):
                raise ValueError(
                    f"invalid action transition {record.status} -> {status}"
                )
            record.status = status
            record.updated_at_ms = now
            if result is not None:
                record.result = deepcopy(result)
            if verification_error is not None:
                record.verification_error = verification_error
            self._persist(record)
            return deepcopy(record)

    def increment_attempts(self, action_id: str) -> ActionRecord:
        with self._lock:
            record = self._actions[action_id]
            record.attempts += 1
            record.updated_at_ms = int(time.time() * 1000)
            self._persist(record)
            return deepcopy(record)

    def confirmation_matches(
        self,
        action_id: str,
        *,
        skill_name: str,
        parameters: dict[str, Any],
        world_version: int,
        now_ms: int | None = None,
    ) -> bool:
        record = self.get(action_id)
        if record is None or record.skill_name != skill_name:
            return False
        if record.parameters != parameters or record.world_version != world_version:
            return False
        if record.confirmation_expires_at_ms is None:
            return True
        now = int(time.time() * 1000) if now_ms is None else now_ms
        return now < record.confirmation_expires_at_ms

    def records(self) -> list[ActionRecord]:
        with self._lock:
            return [deepcopy(item) for item in self._actions.values()]

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._connection.close()

    def __del__(self):
        """在旧测试未显式关闭时释放动作数据库连接。"""
        try:
            self.close()
        except Exception:
            pass
