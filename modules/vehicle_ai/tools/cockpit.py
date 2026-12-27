"""将车机 SDK 能力接入既有工具策略、确认和上下文链路。"""

from __future__ import annotations

import json
from functools import partial
from typing import TYPE_CHECKING

from modules.vehicle_ai.context.enums import GearState, NavigationState
from modules.vehicle_ai.tools.base import ToolDefinition, ToolResult

if TYPE_CHECKING:
    from modules.vehicle_ai.context import ContextManager
    from modules.vehicle_ai.sdk import SimulatedCockpit


def sync_cockpit(sdk: SimulatedCockpit, context: ContextManager) -> list:
    """SDK 是模拟设备状态的权威源，上下文只持有兼容的语义投影。"""
    vehicle = sdk.legacy_vehicle()
    vehicle["gear"] = GearState(vehicle["gear"])
    vehicle["navigation_state"] = NavigationState(vehicle["navigation_state"])
    return context.update_vehicle(**vehicle)


def cockpit_state(sdk: SimulatedCockpit) -> dict:
    snapshot = sdk.snapshot()
    return {key: snapshot[key] for key in ("domains", "revision", "simulation_time")}


def cockpit_message(sdk: SimulatedCockpit) -> dict:
    return {
        "role": "system",
        "content": (
            "当前车机 SDK 观测（模拟设备，不是真车）：\n"
            + json.dumps(cockpit_state(sdk), ensure_ascii=False)
            + "\n使用工具查询与执行；不得把用户描述当作设备实测状态。"
            "先查询候选 ID 再导航、拨号或发消息。多个座位或目标不明确时先澄清。"
            "区分命令受理、执行完成和状态验证。操作失败要说明部分完成情况，"
            "写入结果未知时只查询状态，禁止自动重放写操作。"
            "敏感操作交由现有确认机制；疲劳时提供休息协助，舒适设置不代表风险解除。"
        ),
    }


def navigation_candidate(messages: list[dict], poi_id: str) -> dict | None:
    """仅从本轮真实搜索工具响应绑定导航目标，不能使用模型编造的 ID。"""
    calls = {}
    candidates = []
    for message in messages:
        if message["role"] == "user":
            calls.clear()
            candidates.clear()
        for call in message.get("tool_calls", []):
            calls[call["id"]] = call["function"]["name"]
        if message["role"] != "tool":
            continue
        name = calls.get(message.get("tool_call_id"))
        if name not in {
            "search_nearby_rest_area",
            "search_poi",
            "search_charging_stations",
        }:
            continue
        result = json.loads(message["content"])
        if result["success"]:
            field = "candidates" if name == "search_nearby_rest_area" else "results"
            candidates = result["data"][field]
    return next((item for item in candidates if item["poi_id"] == poi_id), None)


def _execute(sdk, context, operation: str, **arguments) -> ToolResult:
    result = sdk.execute(operation, arguments)
    if operation == "search_nearby_rest_area" and result["success"]:
        candidates = result["data"]["candidates"]
        result["data"] = {
            **(candidates[0] if candidates else {}),
            **result["data"],
            "candidate_count": len(candidates),
            "simulated": True,
        }
    # 即使响应丢失也同步已生效的设备状态，供图工作流执行只读核验。
    sync_cockpit(sdk, context)
    return ToolResult(
        success=result["success"],
        message=result["message"],
        data=result["data"],
        error=result["error"],
    )


def build_cockpit_tools(sdk: SimulatedCockpit, context: ContextManager):
    tools = []
    for capability in sdk.capabilities():
        # 观测注入仅由仿真控制端或感知适配器调用，模型不能制造传感器事实。
        if capability["name"] == "ingest_perception":
            continue
        tools.append(
            ToolDefinition(
                name=capability["name"],
                description=capability["description"],
                category=capability["domain"],
                parameters=capability["parameters"],
                read_only=capability["read_only"],
                requires_confirmation=capability["requires_confirmation"],
                handler=partial(_execute, sdk, context, capability["name"]),
            )
        )
    tools.append(
        ToolDefinition(
            name="get_cockpit_capabilities",
            description="查询车机 SDK 支持的能力域、接口参数和确认要求。",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            handler=lambda: ToolResult(
                True, "已读取车机能力目录。", {"capabilities": sdk.capabilities()}
            ),
            category="vehicle",
            read_only=True,
        )
    )
    return tools
