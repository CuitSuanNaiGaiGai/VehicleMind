from __future__ import annotations

from pathlib import Path

import pytest

from modules.vehicle_ai.preferences import PreferenceStore, UserPreferenceManager
from modules.vehicle_ai.replay.models import ScriptedResponse
from modules.vehicle_ai.replay.scripted_llm import ScriptedLLMClient
from modules.vehicle_ai.runtime import VehicleMindRuntime


def test_unconfirmed_preference_is_not_written(tmp_path: Path) -> None:
    store = PreferenceStore(tmp_path / "preferences.sqlite3")
    manager = UserPreferenceManager(store)
    try:
        response = manager.handle_text(
            "记住我喜欢 22 度", conversation_id="conversation-1"
        )
        assert response is not None and "确认保存" in response
        assert manager.get("temperature_c", now_ms=1) is None
        assert store.pending_proposal("conversation-1", now_ms=1) is not None
    finally:
        store.close()


def test_confirmed_preference_persists_source_and_update_time(tmp_path: Path) -> None:
    database = tmp_path / "preferences.sqlite3"
    store = PreferenceStore(database)
    manager = UserPreferenceManager(store)
    try:
        manager.propose_from_text(
            "以后空调温度默认 23 度",
            conversation_id="conversation-1",
            now_ms=100,
        )
        saved = manager.confirm_pending(conversation_id="conversation-1", now_ms=200)
        assert saved is not None
        assert saved.value == 23.0
        assert saved.source == "explicit_user_confirmation"
        assert saved.updated_at_ms == 200
    finally:
        store.close()
    reopened = PreferenceStore(database)
    try:
        record = UserPreferenceManager(reopened).get("temperature_c", now_ms=300)
        assert record is not None
        assert record.value == 23.0
    finally:
        reopened.close()


def test_expired_preference_does_not_supply_candidate() -> None:
    store = PreferenceStore()
    manager = UserPreferenceManager(store)
    try:
        manager.propose_from_text("记住我喜欢 21 度", conversation_id="c", now_ms=100)
        manager.confirm_pending(conversation_id="c", now_ms=200, expires_at_ms=300)
        assert manager.candidate("temperature_c", 24.0, now_ms=299) == 21.0
        assert manager.candidate("temperature_c", 24.0, now_ms=300) == 24.0
    finally:
        store.close()


def test_delete_preference_removes_candidate() -> None:
    store = PreferenceStore()
    manager = UserPreferenceManager(store)
    try:
        manager.propose_from_text("记住常用风量 3 档", conversation_id="c", now_ms=100)
        manager.confirm_pending(conversation_id="c", now_ms=200)
        assert manager.candidate("fan_speed", 1, now_ms=201) == 3
        assert manager.delete("fan_speed") is True
        assert manager.candidate("fan_speed", 1, now_ms=202) == 1
    finally:
        store.close()


def test_conflicting_confirmed_values_are_recorded() -> None:
    store = PreferenceStore()
    manager = UserPreferenceManager(store)
    try:
        for value, now in ((22, 100), (25, 200)):
            manager.propose_from_text(
                f"记住我喜欢 {value} 度", conversation_id=str(now), now_ms=now
            )
            manager.confirm_pending(conversation_id=str(now), now_ms=now + 1)
        conflicts = store.conflicts("temperature_c")
        assert len(conflicts) == 1
        assert conflicts[0].existing_value == 22.0
        assert conflicts[0].incoming_value == 25.0
    finally:
        store.close()


def test_runtime_requires_a_second_turn_to_save_preference() -> None:
    runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
        enable_event_recommendations=False,
    )
    try:
        first = runtime.chat("记住我喜欢 24 度", debug=False)
        assert "确认保存" in first
        assert runtime.preference_manager.get("temperature_c") is None
        second = runtime.chat("确认保存偏好", debug=False)
        assert "已保存偏好" in second
        assert runtime.preference_manager.candidate("temperature_c", 20) == 24.0
    finally:
        runtime.close()


def test_preference_candidates_do_not_execute_tools() -> None:
    runtime = VehicleMindRuntime(
        llm=ScriptedLLMClient((ScriptedResponse(content="unused"),)),
        enable_event_recommendations=False,
    )
    try:
        runtime.chat("记住我喜欢 24 度", debug=False)
        runtime.chat("确认保存偏好", debug=False)
        assert runtime.tools.execution_history() == ()
        assert runtime.context_manager.get_context().vehicle.target_temperature_c == 24
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("text", "key", "value"),
    [
        ("记住常用风量 3 档", "fan_speed", 3),
        ("记住空调默认打开", "ac_enabled", True),
        ("记住常用媒体来源为网易云", "media_source", "网易云"),
        ("记住我接受主动建议", "proactive_suggestions", True),
    ],
)
def test_supported_preference_types_are_parsed(
    text: str, key: str, value: object
) -> None:
    store = PreferenceStore()
    manager = UserPreferenceManager(store)
    try:
        proposal = manager.propose_from_text(text, conversation_id="c", now_ms=100)
        assert proposal is not None
        assert proposal.key == key
        assert proposal.value == value
    finally:
        store.close()


def test_confirmation_is_bound_to_conversation() -> None:
    store = PreferenceStore()
    manager = UserPreferenceManager(store)
    try:
        manager.propose_from_text("记住我喜欢 22 度", conversation_id="c1", now_ms=100)
        assert manager.confirm_pending(conversation_id="c2", now_ms=101) is None
        assert manager.get("temperature_c", now_ms=102) is None
        assert manager.confirm_pending(conversation_id="c1", now_ms=103) is not None
    finally:
        store.close()
