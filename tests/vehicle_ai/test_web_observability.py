from __future__ import annotations

from pathlib import Path

from apps.vehicle_ai_demo.web_session import WebSession


def test_web_view_exposes_world_state_and_execution_evidence(tmp_path: Path) -> None:
    session = WebSession(
        "scripted." + "a" * 32,
        tmp_path / "web.sqlite3",
        0,
    )
    try:
        view = session.view()
        assert "world_state" in view
        assert "world_version" in view["world_state"]
        assert view["action_lifecycle"] == []
        assert "missions" in view
    finally:
        session.close()
