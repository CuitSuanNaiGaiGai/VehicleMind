"""Build a focused, evidence-grounded vehicle context message for one turn."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from modules.vehicle_ai.agent.decision_context import (
    GROUNDING_NOTE,
    attach_field_evidence,
)
from modules.vehicle_ai.agent.decision_brief import build_decision_brief

if TYPE_CHECKING:
    from modules.vehicle_ai.agent.vehicle_agent import VehicleAgent


def build_context_message(
    agent: VehicleAgent, user_text: str, debug: bool = False
) -> dict:
    """Select relevant current context and attach quality/freshness evidence."""
    manager = agent.context_manager
    selection = agent.context_selector.select(
        user_text=user_text,
        vehicle_context=manager.get_context(),
        road_quality=manager.observation_quality("road")["status"],
        driver_quality=manager.observation_quality("driver")["status"],
        vehicle_quality=manager.observation_quality("vehicle")["status"],
        field_quality=manager.field_quality,
    )
    selected_context = attach_field_evidence(selection.context, manager)
    world_store = getattr(agent, "world_state_store", None)
    world_payload = world_store.prompt_payload() if world_store is not None else None

    if debug:
        print("\n[Context Selector]")
        print("  topics:", [topic.value for topic in selection.topics])
        print("  matched:", selection.matched_keywords)
        print("  context:")
        print(
            json.dumps(
                selected_context,
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )

    if not selected_context:
        return {
            "role": "system",
            "content": (
                "CURRENT RELEVANT VEHICLE CONTEXT:\n"
                "No vehicle context is required for this request.\n\n"
                + (
                    "CURRENT WORLD STATE:\n"
                    + json.dumps(
                        world_payload, ensure_ascii=False, indent=2, default=str
                    )
                    if world_payload is not None
                    else ""
                )
            ),
        }

    context_json = json.dumps(
        selected_context,
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    decision_brief = build_decision_brief(selected_context, manager)
    decision_brief_json = json.dumps(
        decision_brief,
        ensure_ascii=False,
        indent=2,
        default=str,
    )
    world_text = (
        "\n\nCURRENT WORLD STATE:\n"
        + json.dumps(world_payload, ensure_ascii=False, indent=2, default=str)
        if world_payload is not None
        else ""
    )
    return {
        "role": "system",
        "content": (
            "CURRENT RELEVANT VEHICLE CONTEXT:\n"
            f"{context_json}\n\n"
            "DECISION BRIEF:\n"
            f"{decision_brief_json}\n\n"
            f"{world_text}"
            "Cover each relevant required point concisely. Treat ABSENT only as an "
            "observation that no driver was detected, not proof that the cabin is empty. "
            "Explain unavailable fields without guessing their values. Keep driver "
            "self-reports distinct from sensor observations.\n\n"
            "Only use this context when it is relevant to the current user request. "
            "If a domain quality is STALE, INVALID or MISSING, prior turns and "
            "stored values do not establish current facts for that domain.\n"
            f"{GROUNDING_NOTE}"
        ),
    }
