from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from modules.config.agent_dialogue import AgentDialogueConfig
from modules.vehicle_ai.agent.action_state import (
    PendingActionStore,
)
from modules.vehicle_ai.agent.confirmation import ActionConfirmationController
from modules.vehicle_ai.agent.task_state import AgentTask, TaskStatus
from modules.vehicle_ai.agent.turn import reconcile
from modules.vehicle_ai.agent.session import (
    is_pointer,
    record,
    record_final_response,
)
from modules.vehicle_ai.agent.context_message import build_context_message
from modules.vehicle_ai.agent.event_advice import build_event_advice_messages
from modules.vehicle_ai.agent.plan_flow import TaskPlanFlow
from modules.vehicle_ai.agent.pending_intent import (
    classify_pending_intent,
    requested_target,
)
from modules.vehicle_ai.agent.plan import PlanStatus
from modules.vehicle_ai.agent.dialogue_candidates import validate_pending_candidate
from modules.vehicle_ai.agent.dialogue_coordinator import DialogueCoordinator
from modules.vehicle_ai.agent.dialogue_state import DialogueSession
from modules.vehicle_ai.agent.robotics_bridge import RoboticsAgentMethods
from modules.vehicle_ai.action import (
    ActionLifecycleStore,
    ExecutionMonitor,
)
from modules.vehicle_ai.safety import SafetySupervisor
from modules.vehicle_ai.skills import SkillExecutor
from modules.vehicle_ai.world import WorldStateStore

from modules.vehicle_ai.agent.message_helpers import (
    assistant_tool_message,
    pending_action_message,
)

from modules.vehicle_ai.context import (
    ContextManager,
    ContextSelector,
)
from modules.vehicle_ai.events import VehicleEvent

from modules.vehicle_ai.llm import (
    BaseLLMClient,
)

from modules.vehicle_ai.tools import (
    ToolRegistry,
    ToolResult,
)
from modules.vehicle_ai.skills import SkillRegistry


class VehicleAgent(RoboticsAgentMethods):
    """Context-aware agent with grounded tools and an observable task lifecycle."""

    def __init__(
        self,
        llm: BaseLLMClient,
        context_manager: ContextManager,
        tool_registry: ToolRegistry,
        max_tool_rounds: int = 5,
        action_clock: Callable[[], float] = time.time,
        turn_timeout_seconds: float = 90.0,
        max_tool_calls: int = 10,
        budget_clock: Callable[[], float] = time.monotonic,
        max_task_trace_events: int = 200,
        trip_id: str | None = None,
        historical_event_sink: Callable[[dict], None] | None = None,
        dialogue_config: AgentDialogueConfig | None = None,
        checkpoint_path: str = ":memory:",
        thread_id: str | None = None,
        graph_recursion_limit: int = 256,
        sdk=None,
        skills: SkillRegistry | None = None,
        world_state_store: WorldStateStore | None = None,
        action_lifecycle: ActionLifecycleStore | None = None,
        safety_supervisor: SafetySupervisor | None = None,
        skill_executor: SkillExecutor | None = None,
        execution_monitor: ExecutionMonitor | None = None,
        mission_manager: Any | None = None,
    ):
        self.llm = llm
        self.cockpit_sdk = sdk

        self.context_manager = context_manager

        self.tool_registry = tool_registry
        self.skill_registry = skills or SkillRegistry.from_tool_registry(tool_registry)
        self.world_state_store = world_state_store
        self.action_lifecycle = action_lifecycle
        self.safety_supervisor = safety_supervisor
        self.skill_executor = skill_executor
        self.execution_monitor = execution_monitor
        self.mission_manager = mission_manager
        self._robotics_pending_actions: dict[str, str] = {}
        self.current_user_intent = ""
        self._turn_music_warning = ""
        self._turn_music_paused = False

        self.max_tool_rounds = max_tool_rounds
        self.turn_timeout_seconds = turn_timeout_seconds
        self.max_tool_calls = max_tool_calls
        self.budget_clock = budget_clock
        self.dialogue_config = dialogue_config or AgentDialogueConfig()
        self.dialogue_session = DialogueSession()
        if max_task_trace_events < 1:
            raise ValueError("max_task_trace_events must be positive")
        self.max_task_trace_events = max_task_trace_events

        self.history: list[dict] = []
        self.task = AgentTask()
        self.trace: list[dict] = []
        self.trace_sequence = 0

        self.pending_actions = PendingActionStore(clock=action_clock)
        self.confirmations = ActionConfirmationController(
            self.pending_actions,
            self.tool_registry,
            self.tool_registry.take_confirmation_issuer(),
        )
        self.context_selector = ContextSelector()
        self.trip_id = trip_id
        self.historical_event_sink = historical_event_sink
        self.plan_flow = TaskPlanFlow()
        self.dialogue = DialogueCoordinator(self, self.dialogue_config)
        from modules.vehicle_ai.agent.graph.workflow import VehicleAgentWorkflow

        self.workflow = VehicleAgentWorkflow(
            self, checkpoint_path, thread_id, graph_recursion_limit
        )
        self.graph = self.workflow.graph

    @property
    def thread_id(self) -> str:
        return self.workflow.thread_id

    def chat(self, user_text: str, debug: bool = True) -> str:
        """通过 LangGraph 推进用户任务或恢复等待中的任务。"""
        return self.workflow.chat(user_text, debug)

    def confirm_pending(self, action_id: str) -> ToolResult:
        """显式确认通过 Command(resume=...) 进入独立执行节点。"""
        return self.workflow.confirm(action_id)

    def reject_pending(self, action_id: str) -> ToolResult:
        return self.workflow.reject(action_id)

    def close(self) -> None:
        self.workflow.close()

    def _context_message(
        self,
        user_text: str,
        debug: bool = False,
    ) -> dict:
        return build_context_message(self, user_text, debug)

    def _pending_action_message(
        self,
    ) -> dict:
        return pending_action_message(self.pending_actions)

    def _assistant_tool_message(
        self,
        response,
    ) -> dict:
        return assistant_tool_message(response)

    def _ground_tool_arguments(
        self,
        tool_name: str,
        arguments: dict,
    ) -> dict:
        """Use the pending navigation's canonical POI to prevent entity drift."""

        grounded = dict(arguments)

        if tool_name == "start_navigation":
            pending = self.pending_actions.get()

            if pending is not None and pending.tool_name == "start_navigation":
                pending_poi_id = pending.arguments.get("poi_id")

                if pending_poi_id:
                    grounded["poi_id"] = pending_poi_id

        return grounded

    def _update_action_state(
        self,
        tool_name: str,
        tool_result,
    ) -> None:
        """Clear a confirmed pending action after the tool succeeds."""

        if not tool_result.success:
            return

        if tool_name == "start_navigation":
            self.pending_actions.clear()
        elif tool_name == "cancel_navigation":
            self.pending_actions.clear()

    def _confirm_pending_business(self, action_id: str) -> ToolResult:
        pending = self.pending_actions.get()
        action = (
            pending.to_dict() if pending and pending.action_id == action_id else None
        )
        if not validate_pending_candidate(self, action_id):
            result = ToolResult(
                False,
                "候选已失效，请重新查询后选择。",
                error="INVALID_CONFIRMATION",
            )
            self.task.last_tool_result = result.to_dict()
            self.task.tool_results.append(result.to_dict())
            record(
                self,
                "confirmation",
                source="confirmation_controller",
                quality="TOOL_RESULT",
                action=action,
                result=result.to_dict(),
            )
            return result
        robotics_result = self._confirm_pending_robotics(action_id, action)
        if robotics_result is not None:
            return robotics_result
        planned = self.plan_flow.begin_confirmation(self, action)
        result = self.confirmations.confirm(action_id)
        if planned:
            plan_result = self.plan_flow.finish_confirmation(self, action, result)
            if plan_result is not None:
                result = plan_result
                self.task.last_tool_result = result.to_dict()
                self.task.tool_results.append(result.to_dict())
            else:
                planned = False
        if not planned and result.error != "INVALID_CONFIRMATION":
            self.task.last_tool_result = result.to_dict()
            self.task.tool_results.append(result.to_dict())
            self.task.transition(
                TaskStatus.COMPLETED if result.success else TaskStatus.FAILED,
                result.error,
            )
        elif (
            self.task.status is TaskStatus.AWAITING_CONFIRMATION
            and self.pending_actions.get() is None
        ):
            if not self.plan_flow.cancel(
                self,
                "PENDING_EXPIRED",
                task_status=TaskStatus.AWAITING_INPUT,
            ):
                self.task.transition(TaskStatus.AWAITING_INPUT, "PENDING_EXPIRED")
        if result.data.get("outcome_unknown"):
            reconcile(
                self,
                self.task.pending_action.get("tool_name", "")
                if self.task.pending_action
                else "",
                result,
            )
        record(
            self,
            "confirmation",
            source="confirmation_controller",
            quality="TOOL_RESULT",
            action=action,
            result=result.to_dict(),
        )
        return result

    def _reject_pending_business(self, action_id: str) -> ToolResult:
        pending = self.pending_actions.get()
        action = (
            pending.to_dict() if pending and pending.action_id == action_id else None
        )
        result = self.confirmations.reject(action_id)
        if result.success and not self.plan_flow.cancel(self, "USER_CANCELLED"):
            self.task.transition(TaskStatus.CANCELLED, "USER_CANCELLED")
        record(
            self,
            "rejection",
            source="confirmation_controller",
            quality="TOOL_RESULT",
            action=action,
            result=result.to_dict(),
        )
        return result

    # Chat

    def _record_final_response(self, user_text: str, answer: str) -> str:
        return record_final_response(self, user_text, answer)

    def _prepare_request(
        self,
        user_text: str,
        debug: bool = True,
    ) -> dict | str:

        user_text = user_text.strip()

        if not user_text:
            return ""
        self.current_user_intent = user_text
        self._turn_music_warning = ""
        self._turn_music_paused = False

        pending = self.pending_actions.get()
        expired = self.task.pending_action is not None and pending is None
        plan_reference = (
            not expired
            and pending is None
            and is_pointer(user_text)
            and self.task.plan is not None
            and self.task.plan.status is PlanStatus.RUNNING
            and bool(self.task.plan.candidates)
        )
        if expired:
            if not self.plan_flow.cancel(
                self,
                "PENDING_EXPIRED",
                task_status=TaskStatus.AWAITING_INPUT,
            ):
                self.task.transition(TaskStatus.AWAITING_INPUT, "PENDING_EXPIRED")
            record(self, "pending_expired", source="pending_store", quality="EXPIRED")
        if is_pointer(user_text) and pending is None and not plan_reference:
            self.task.transition(
                TaskStatus.AWAITING_INPUT,
                "PENDING_EXPIRED" if expired else "NO_REFERENT",
            )
            record(
                self,
                "user_request",
                source="user",
                quality="SELF_REPORTED",
                text=user_text,
            )
            return (
                "待确认操作已过期，请重新选择目标。"
                if expired
                else "目前没有可确认的目标，请说明要执行什么操作。"
            )
        if (
            pending is None
            and self.task.status is TaskStatus.AWAITING_INPUT
            and not expired
        ):
            previous_topics, previous_matches = self.context_selector.detect_topics(
                self.task.goal
            )
            current_topics, current_matches = self.context_selector.detect_topics(
                user_text
            )
            previous_primary = set(previous_matches)
            current_primary = set(current_matches)
            if (
                previous_topics
                and current_topics
                and previous_primary.isdisjoint(current_primary)
            ):
                self.plan_flow.cancel(self, "NEW_TASK")
                self.task = AgentTask(goal=user_text)
        elif (
            pending is None
            and self.task.status is not TaskStatus.AWAITING_INPUT
            and not plan_reference
        ):
            self.plan_flow.cancel(self, "NEW_TASK")
            self.task = AgentTask(goal=user_text)
        elif expired and not is_pointer(user_text):
            self.plan_flow.cancel(self, "PENDING_EXPIRED")
            self.task = AgentTask(goal=user_text)
        self.task.transition(TaskStatus.RUNNING)
        record(
            self, "user_request", source="user", quality="SELF_REPORTED", text=user_text
        )
        intent = classify_pending_intent(user_text)
        if pending is not None and intent in {"reject", "change_target"}:
            previous_action = pending.to_dict()
            if not self.confirmations.reject(pending.action_id).success:
                self.task.transition(TaskStatus.AWAITING_INPUT, "PENDING_CHANGED")
                return "待确认操作已变更，请重新确认当前操作。"
            if intent == "change_target":
                record(
                    self,
                    "selection",
                    source="user",
                    quality="SELF_REPORTED",
                    action=previous_action,
                    text=user_text,
                    selected_target=requested_target(user_text),
                )
        if intent == "reject":
            if not self.plan_flow.cancel(self, "USER_CANCELLED"):
                self.task.transition(TaskStatus.CANCELLED, "USER_CANCELLED")
            record(
                self,
                "rejection",
                source="user",
                quality="SELF_REPORTED",
                action=previous_action if pending is not None else None,
                result={"success": True, "message": "用户取消待确认操作。"},
            )
            return "已取消待确认操作。"
        target = requested_target(user_text) if intent == "change_target" else None
        if intent == "change_target":
            self.task.goal = user_text
            self.task.transition(TaskStatus.RUNNING, "TARGET_CHANGED")

        self.plan_flow.begin(self, self.task.goal or user_text)

        return {"target": target}

    # ========================================================
    # Reset
    # ========================================================

    def recommend_from_event(self, event: VehicleEvent) -> str:
        """Generate one advisory reply without entering the task or tool workflow."""
        messages, evidence = build_event_advice_messages(event)
        response = self.llm.chat_with_timeout(
            messages, tools=[], timeout_seconds=self.turn_timeout_seconds
        )
        text = response.content or ""
        self.trace.append(
            {
                "sequence": self.trace_sequence,
                "kind": "event_recommendation",
                "event_id": event.event_id,
                "event_time": event.timestamp,
                "evidence": evidence,
                "historical_context": event.data.get("prior_trip_interactions", []),
                "text": text,
                "tool_calls_ignored": len(response.tool_calls),
            }
        )
        self.trace_sequence += 1
        del self.trace[: -self.max_task_trace_events]
        return text

    def reset(
        self,
    ) -> None:

        self.workflow.reset_thread()
        self.history.clear()

        self.pending_actions.clear()
        self.task = AgentTask()
        self.dialogue_session = DialogueSession()
        self.trace.clear()
        self.trace_sequence = 0
        self.current_user_intent = ""
        self._turn_music_warning = ""
        self._turn_music_paused = False
