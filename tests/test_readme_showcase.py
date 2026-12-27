from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


def test_readme_has_robotics_agent_architecture() -> None:
    text = README.read_text(encoding="utf-8")
    assert text.startswith("# VehicleMind")
    for detail in (
        "LangGraph",
        "ObservationEnvelope",
        "WorldStateStore",
        "SkillRegistry",
        "SafetySupervisor",
        "TaskGraphExecutor",
        "ActionLifecycle",
        "```mermaid",
    ):
        assert detail in text


def test_readme_has_reproducible_entrypoints_and_evidence() -> None:
    text = README.read_text(encoding="utf-8")
    for detail in (
        "apps.vehicle_ai_demo.replay_demo",
        "modules.vehicle_ai.evaluation.closed_loop.cli",
        "apps.vehicle_ai_demo.web_demo",
        "919 passed, 2 deselected",
        "10/10",
        "80/120",
        "90/120",
        "52,872/52,872",
    ):
        assert detail in text


def test_readme_keeps_scope_clear_without_real_vehicle_claims() -> None:
    text = README.read_text(encoding="utf-8")
    assert "本地模拟器" in text
    assert "不连接真实车辆" in text
    assert "感知精度" in text
    assert "真实机器人执行" not in text


def test_readme_images_and_local_links_exist() -> None:
    text = README.read_text(encoding="utf-8")
    images = re.findall(r'<img\s+[^>]*src="([^"]+)"', text)
    for source in images:
        assert (ROOT / source).is_file(), source
    targets = re.findall(r"\[[^\]]+\]\(([^)]+)\)", text)
    for target in targets:
        if target.startswith(("https://", "http://", "#")):
            continue
        assert (ROOT / target.split("#", 1)[0]).is_file(), target


def test_readme_architecture_names_execution_layers() -> None:
    text = README.read_text(encoding="utf-8")
    for detail in (
        "Versioned WorldState",
        "TaskGraphExecutor",
        "ToolRegistry / Cockpit SDK",
        "ExecutionMonitor",
        "Replanning",
        "PendingAction",
    ):
        assert detail in text


def test_readme_evaluation_separates_simulation_and_perception() -> None:
    text = README.read_text(encoding="utf-8")
    for detail in (
        "闭环评测",
        "真实视频帧处理",
        "模拟车机执行",
        "感知精度",
        "52,872/52,872",
    ):
        assert detail in text


def test_readme_lists_all_primary_quickstart_scenarios() -> None:
    text = README.read_text(encoding="utf-8")
    for scenario in (
        "assets/scenarios/drowsy_rest_stop.yaml",
        "modules.vehicle_ai.evaluation.closed_loop.cli",
        "apps.vehicle_ai_demo.web_demo",
    ):
        assert scenario in text


def test_readme_repository_structure_lists_new_v11_modules() -> None:
    text = README.read_text(encoding="utf-8")
    for path in (
        "modules/vehicle_ai/world/",
        "modules/vehicle_ai/skills/",
        "modules/vehicle_ai/action/",
        "modules/vehicle_ai/safety/",
        "modules/vehicle_ai/task/",
    ):
        assert path in text
