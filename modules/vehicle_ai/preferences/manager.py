from __future__ import annotations

import re
import time

from typing import Any

from modules.vehicle_ai.preferences.models import (
    PreferenceProposal,
    PreferenceRecord,
)
from modules.vehicle_ai.preferences.store import PreferenceStore


class UserPreferenceManager:
    """解析偏好候选，并把写入权限限制在明确确认之后。"""

    DEFAULT_TTL_MS = 30 * 24 * 60 * 60 * 1000
    PROPOSAL_TTL_MS = 10 * 60 * 1000

    def __init__(self, store: PreferenceStore) -> None:
        self.store = store

    def propose_from_text(
        self, text: str, *, conversation_id: str, now_ms: int | None = None
    ) -> PreferenceProposal | None:
        value = self._parse(text)
        if value is None:
            return None
        now = int(time.time() * 1000) if now_ms is None else now_ms
        proposal = PreferenceProposal(
            key=value[0],
            value=value[1],
            source="user_text",
            conversation_id=conversation_id,
            created_at_ms=now,
            expires_at_ms=now + self.PROPOSAL_TTL_MS,
        )
        return self.store.save_proposal(proposal)

    def confirm_pending(
        self,
        *,
        conversation_id: str,
        now_ms: int | None = None,
        expires_at_ms: int | None = None,
    ) -> PreferenceRecord | None:
        now = int(time.time() * 1000) if now_ms is None else now_ms
        proposal = self.store.pending_proposal(conversation_id, now_ms=now)
        if proposal is None:
            return None
        record = PreferenceRecord(
            key=proposal.key,
            value=proposal.value,
            source="explicit_user_confirmation",
            updated_at_ms=now,
            expires_at_ms=(
                now + self.DEFAULT_TTL_MS if expires_at_ms is None else expires_at_ms
            ),
            conversation_id=conversation_id,
        )
        saved = self.store.save_confirmed(record)
        self.store.delete_proposal(proposal.proposal_id)
        return saved

    def reject_pending(
        self, *, conversation_id: str, now_ms: int | None = None
    ) -> bool:
        now = int(time.time() * 1000) if now_ms is None else now_ms
        proposal = self.store.pending_proposal(conversation_id, now_ms=now)
        if proposal is None:
            return False
        self.store.delete_proposal(proposal.proposal_id)
        return True

    def candidate(self, key: str, default: Any, *, now_ms: int | None = None) -> Any:
        now = int(time.time() * 1000) if now_ms is None else now_ms
        record = self.store.get(key, now_ms=now)
        return default if record is None else record.value

    def get(self, key: str, *, now_ms: int | None = None) -> PreferenceRecord | None:
        now = int(time.time() * 1000) if now_ms is None else now_ms
        return self.store.get(key, now_ms=now)

    def delete(self, key: str) -> bool:
        return self.store.delete(key)

    def handle_text(self, text: str, *, conversation_id: str) -> str | None:
        normalized = text.strip().casefold()
        if normalized in {"确认保存偏好", "确认保存", "记住这个偏好"}:
            record = self.confirm_pending(conversation_id=conversation_id)
            return (
                f"已保存偏好：{self._display(record.key, record.value)}。"
                if record is not None
                else "当前没有等待确认的偏好。"
            )
        if normalized in {"拒绝保存偏好", "不要保存偏好", "取消保存"}:
            return (
                "已放弃待保存的偏好。"
                if self.reject_pending(conversation_id=conversation_id)
                else "当前没有等待确认的偏好。"
            )
        delete_key = self._parse_delete(text)
        if delete_key is not None:
            return (
                f"已删除偏好：{self._display_key(delete_key)}。"
                if self.delete(delete_key)
                else f"没有找到偏好：{self._display_key(delete_key)}。"
            )
        if normalized in {"查看用户偏好", "查看偏好", "我的偏好"}:
            records = self.store.list_active(now_ms=int(time.time() * 1000))
            if not records:
                return "当前没有已保存的用户偏好。"
            return "当前偏好：" + "；".join(
                self._display(item.key, item.value) for item in records
            )
        proposal = self.propose_from_text(text, conversation_id=conversation_id)
        if proposal is None:
            return None
        return (
            f"检测到偏好候选：{self._display(proposal.key, proposal.value)}。"
            "回复“确认保存偏好”后才会写入。"
        )

    @staticmethod
    def _parse(text: str) -> tuple[str, Any] | None:
        normalized = text.casefold()
        if not any(
            word in normalized for word in ("记住", "喜欢", "习惯", "默认", "常用")
        ):
            return None
        temperature = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:度|°c|摄氏度)", normalized)
        if temperature is not None:
            value = float(temperature.group(1))
            if 16 <= value <= 30:
                return "temperature_c", value
        fan = re.search(r"(?:风量|风速)\s*(?:为|设为|调到)?\s*(\d+)\s*档?", normalized)
        if fan is not None:
            value = int(fan.group(1))
            if 0 <= value <= 7:
                return "fan_speed", value
        if "空调" in normalized and any(
            word in normalized for word in ("打开", "开启")
        ):
            return "ac_enabled", True
        if "空调" in normalized and any(
            word in normalized for word in ("关闭", "关掉")
        ):
            return "ac_enabled", False
        if "主动建议" in normalized:
            if any(word in normalized for word in ("不接受", "关闭", "不要")):
                return "proactive_suggestions", False
            if any(word in normalized for word in ("接受", "开启", "打开")):
                return "proactive_suggestions", True
        media = re.search(
            r"(?:媒体|音乐)(?:来源)?\s*(?:为|用|设为)?\s*([\w.-]+)", normalized
        )
        if media is not None:
            return "media_source", media.group(1)
        return None

    @staticmethod
    def _parse_delete(text: str) -> str | None:
        normalized = text.casefold()
        if not any(word in normalized for word in ("删除", "忘记")):
            return None
        if "温度" in normalized:
            return "temperature_c"
        if "风量" in normalized or "风速" in normalized:
            return "fan_speed"
        if "空调" in normalized:
            return "ac_enabled"
        if "媒体" in normalized or "音乐" in normalized:
            return "media_source"
        if "主动建议" in normalized:
            return "proactive_suggestions"
        return None

    @staticmethod
    def _display_key(key: str) -> str:
        return {
            "temperature_c": "常用温度",
            "fan_speed": "常用风量",
            "ac_enabled": "空调开关偏好",
            "media_source": "常用媒体来源",
            "proactive_suggestions": "主动建议偏好",
        }.get(key, key)

    @classmethod
    def _display(cls, key: str, value: Any) -> str:
        label = cls._display_key(key)
        if key == "temperature_c":
            return f"{label} {value:g} 度"
        if key == "ac_enabled":
            return f"{label} {'打开' if value else '关闭'}"
        if key == "fan_speed":
            return f"{label} {value} 档"
        return f"{label} {value}"
