from modules.vehicle_ai.context import (
    ContextManager,
)

from modules.vehicle_ai.tools.base import (
    ToolDefinition,
    ToolExecutionRecord,
    ToolResult,
)

from modules.vehicle_ai.tools.registry import (
    ConfirmationIssuer,
    ToolRegistry,
)

from modules.vehicle_ai.tools.climate import (
    build_climate_tools,
)

from modules.vehicle_ai.tools.media import (
    build_media_tools,
)

from modules.vehicle_ai.tools.navigation import (
    NavigationConfig,
    build_navigation_tools,
)

from modules.vehicle_ai.tools.vehicle import (
    build_vehicle_tools,
)


# ============================================================
# Default Tool Registry
# ============================================================


def build_default_tool_registry(
    context_manager: ContextManager,
    *,
    extra_tools: tuple[ToolDefinition, ...] = (),
    navigation_config: NavigationConfig | None = None,
    sdk=None,
) -> ToolRegistry:

    from modules.vehicle_ai.agent.policy import AgentPolicy, PolicyContext

    def policy_context(user_intent: str) -> PolicyContext:
        snapshot, qualities = context_manager.snapshot_with_quality(
            (("driver", "risk"), ("vehicle", "speed_kmh"))
        )
        return PolicyContext(
            driver_risk=snapshot.driver.risk,
            driver_quality=qualities[("driver", "risk")],
            vehicle_moving=(
                qualities[("vehicle", "speed_kmh")] == "KNOWN"
                and snapshot.vehicle.speed_kmh > 0
            ),
            user_intent=user_intent,
        )

    all_tools = (
        build_climate_tools(context_manager)
        + build_media_tools(context_manager)
        + build_navigation_tools(context_manager, config=navigation_config)
        + build_vehicle_tools(context_manager)
        + list(extra_tools)
    )

    policy = AgentPolicy.from_yaml()
    if sdk is not None:
        from dataclasses import replace
        from modules.vehicle_ai.agent.policy import ActionRisk
        from modules.vehicle_ai.tools.cockpit import build_cockpit_tools

        all_tools = build_cockpit_tools(sdk, context_manager) + list(extra_tools)
        policy = replace(
            policy,
            tool_risks={
                **policy.tool_risks,
                **{
                    tool.name: ActionRisk.READ_ONLY
                    if tool.read_only
                    else ActionRisk.CONFIRMATION_REQUIRED
                    if tool.requires_confirmation
                    else ActionRisk.REVERSIBLE_WRITE
                    for tool in all_tools
                },
            },
        )
    registry = ToolRegistry(policy, policy_context)
    for tool in all_tools:
        if sdk is None:
            tool.read_only = tool.name in {
                "get_vehicle_status",
                "get_climate_status",
                "get_media_status",
                "search_nearby_rest_area",
                "search_vehicle_knowledge",
                "query_trip_events",
            }
        registry.register(tool)

    return registry


__all__ = [
    "ToolDefinition",
    "ToolExecutionRecord",
    "ToolResult",
    "ConfirmationIssuer",
    "ToolRegistry",
    "NavigationConfig",
    "build_default_tool_registry",
]
