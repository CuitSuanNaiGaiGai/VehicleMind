"""浏览器会话与真实 Graph 事件投影；确认仍交由既有安全执行层。"""

from __future__ import annotations

import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from threading import Condition, RLock, Thread
from uuid import uuid4

from apps.vehicle_ai_demo.web_model import WebDemoModel
from modules.vehicle_ai.agent.graph.business import plain
from modules.vehicle_ai.llm import build_llm_client
from modules.vehicle_ai.runtime import VehicleMindRuntime
from modules.vehicle_ai.sdk import SimulatedCockpit


PROVIDERS = {"scripted", "qwen", "glm"}
STATE_FIELDS = (
    "task",
    "pending_action",
    "history",
    "messages",
    "context",
    "arguments",
    "tool_calls",
    "tool_result",
    "budget",
    "model_rounds",
    "stop_reason",
    "graph_trace",
    "simulated_vehicle",
    "final_response",
    "confirmation_result",
)


class SessionConflictError(RuntimeError):
    """当前会话状态不允许提交该操作。"""


def valid_session_id(value: str) -> bool:
    parts = value.split(".")
    return (
        len(parts) == 2
        and parts[0] in PROVIDERS
        and len(parts[1]) == 32
        and all(char in "0123456789abcdef" for char in parts[1])
    )


class WebSession:
    def __init__(self, session_id: str, database: Path, delay_seconds: float):
        self.session_id = session_id
        self.provider = session_id.split(".")[0]
        client = (
            WebDemoModel(delay_seconds, sdk_mode=True)
            if self.provider == "scripted"
            else build_llm_client(self.provider)
        )
        self.sdk = SimulatedCockpit(
            database.with_name(database.stem + "-sdk.sqlite3"), session_id
        )
        self.runtime = VehicleMindRuntime(
            client,
            checkpoint_path=database,
            thread_id=f"web:{session_id}",
            enable_event_recommendations=False,
            sdk=self.sdk,
            max_tool_rounds=12,
            max_tool_calls=20,
        )
        self.delay_seconds = delay_seconds
        self.condition = Condition(RLock())
        self.events: deque[dict] = deque(maxlen=256)
        self.sequence = 0
        self.busy = False
        self.speech_utterance: str | None = None
        self.active_node: str | None = None
        self.last_error: str | None = None
        self.worker: Thread | None = None
        self.token = uuid4().hex
        self.stream_id = uuid4().hex
        graph = self.runtime.agent.graph
        snapshot = graph.get_state(self.runtime.agent.workflow.config)
        self.state = deepcopy(snapshot.values)
        self.next_nodes = list(snapshot.next)
        self.active_node = self.next_nodes[0] if self.next_nodes else None
        topology = graph.get_graph()
        self.topology = {
            "nodes": list(topology.nodes),
            "edges": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "conditional": edge.conditional,
                }
                for edge in topology.edges
            ],
        }
        self.runtime.agent.workflow.stream_listener = self.on_graph_event
        self._unsubscribe = self.sdk.subscribe(
            lambda event: self.emit("cockpit", self.sdk.snapshot())
        )

    def view(self, *, include_graph: bool = True, include_cockpit: bool = True) -> dict:
        with self.condition:
            pending = deepcopy(self.state.get("pending_action"))
            if pending:
                pending["expires_at"] = (
                    pending["created_at"] + pending["expires_after_seconds"]
                )
                pending["expired"] = time.time() >= pending["expires_at"]
            return plain(
                {
                    "session_id": self.session_id,
                    "last_event_id": self.sequence,
                    "stream_id": self.stream_id,
                    "thread_id": self.runtime.agent.thread_id,
                    "provider": self.provider,
                    "demo_delay_seconds": self.delay_seconds
                    if self.provider == "scripted"
                    else None,
                    "busy": self.busy,
                    "active_node": self.active_node,
                    "last_error": self.last_error,
                    "missions": self.runtime.mission_manager.view(),
                    "world_state": self.runtime.world_state_store.prompt_payload(),
                    "action_lifecycle": [
                        item.to_dict()
                        for item in self.runtime.action_lifecycle.records()[-20:]
                    ],
                    "next": self.next_nodes,
                    "pending_action": pending,
                    "conversation": [
                        {
                            "role": "user"
                            if event["kind"] == "user_request"
                            else "assistant",
                            "content": event.get("text")
                            if event["kind"] not in {"confirmation", "rejection"}
                            else event.get("result", {}).get("message"),
                        }
                        for event in self.state.get("agent_trace", [])
                        if event["kind"]
                        in {"user_request", "agent_reply", "confirmation", "rejection"}
                    ],
                    "state": {
                        key: deepcopy(self.state[key])
                        for key in STATE_FIELDS
                        if key in self.state
                    },
                    **({"graph": self.topology} if include_graph else {}),
                    **(
                        {"capabilities": self.sdk.capabilities()}
                        if include_graph
                        else {}
                    ),
                    **({"cockpit": self.sdk.snapshot()} if include_cockpit else {}),
                }
            )

    def emit(self, kind: str, payload: dict) -> None:
        with self.condition:
            self.sequence += 1
            self.events.append(
                {
                    "id": self.sequence,
                    "kind": kind,
                    "timestamp": time.time(),
                    "payload": plain(deepcopy(payload)),
                }
            )
            self.condition.notify_all()

    def on_graph_event(self, kind: str, payload: dict) -> None:
        with self.condition:
            if kind == "state":
                self.state = deepcopy(payload)
                self.emit(
                    "state", self.view(include_graph=False, include_cockpit=False)
                )
                return
            starting = "input" in payload
            waiting = bool(payload.get("interrupts"))
            self.active_node = payload["name"] if starting or waiting else None
            self.emit(
                "node",
                {
                    "name": payload["name"],
                    "execution_id": payload["id"],
                    "phase": "start"
                    if starting
                    else "waiting"
                    if waiting
                    else "error"
                    if payload.get("error")
                    else "finish",
                    "error": str(payload["error"]) if payload.get("error") else None,
                },
            )

    def submit(self, kind: str, payload: dict) -> int:
        if kind not in {"chat", "voice", "confirm", "reject", "recover"}:
            raise ValueError("不支持的操作类型")
        key = "text" if kind in {"chat", "voice"} else "action_id"
        limit = 1000 if kind == "voice" else 4000 if kind == "chat" else 128
        if kind != "recover" and (
            not isinstance(payload.get(key), str)
            or not payload[key].strip()
            or len(payload[key]) > limit
        ):
            raise ValueError(f"缺少有效 {key}")
        with self.condition:
            if self.busy:
                raise SessionConflictError("本会话正在执行，请等待当前操作结束")
            if kind in {"confirm", "reject"}:
                pending = self.state.get("pending_action")
                if not pending or pending["action_id"] != payload["action_id"]:
                    raise SessionConflictError("待确认动作已变化，请核对当前动作")
                if (
                    time.time()
                    >= pending["created_at"] + pending["expires_after_seconds"]
                ):
                    raise SessionConflictError("待确认动作已过期，请重新请求")
            waiting = "await_confirmation" in self.next_nodes
            if kind == "recover" and (not self.next_nodes or waiting):
                raise SessionConflictError(
                    "当前没有可恢复的执行，待确认动作请确认或拒绝"
                )
            if kind in {"chat", "voice"} and self.next_nodes and not waiting:
                raise SessionConflictError("请先恢复中断执行，再发送新请求")
            self.busy = True
            self.last_error = None
            self.active_node = None
            self.emit(
                "operation_start", {"operation": kind, "text": payload.get("text")}
            )
            event_id = self.sequence
            self.worker = Thread(
                target=self._execute, args=(kind, payload), daemon=True
            )
            self.worker.start()
            return event_id

    def _execute(self, kind: str, payload: dict) -> None:
        try:
            agent = self.runtime.agent
            result: str | dict
            if kind in {"chat", "voice"}:
                if kind == "voice":
                    self.sdk.ingest(
                        "hmi",
                        {"recognized_text": payload["text"]},
                        simulated=not payload.get("real_audio", False),
                    )
                result = self.runtime.chat(payload["text"], debug=False)
            elif kind == "confirm":
                result = agent.confirm_pending(payload["action_id"]).to_dict()
            elif kind == "reject":
                result = agent.reject_pending(payload["action_id"]).to_dict()
            else:
                result = agent.workflow.recover().get("final_response", "")
            self.emit("response", {"operation": kind, "result": result})
        except Exception as error:
            # 不切换模型或重放操作，保留 checkpoint 供显式恢复。
            self._operation_error(error)
        finally:
            try:
                snapshot = self.runtime.agent.graph.get_state(
                    self.runtime.agent.workflow.config
                )
                with self.condition:
                    self.state = deepcopy(snapshot.values)
                    self.next_nodes = list(snapshot.next)
            except Exception as error:
                self._operation_error(error)
            finally:
                with self.condition:
                    self.active_node = self.next_nodes[0] if self.next_nodes else None
                    self.busy = False
                    self.emit("operation_end", self.view(include_graph=False))

    def _operation_error(self, error: Exception) -> None:
        with self.condition:
            self.last_error = str(error)
            self.emit("operation_error", {"message": self.last_error})

    def close(self):
        if self.worker:
            self.worker.join()
        self.runtime.close()
        self._unsubscribe()
        self.sdk.close()

    def simulate(self, payload: dict) -> dict:
        from apps.vehicle_ai_demo.web_simulation import apply_simulation

        with self.condition:
            if self.busy:
                raise SessionConflictError("请等待当前执行结束后调整仿真环境")
            apply_simulation(self.runtime, payload)
            snapshot = self.view(include_graph=False)
            self.emit("simulation", snapshot)
            return snapshot


class SessionRegistry:
    def __init__(self, database: Path, delay_seconds: float, provider: str):
        self.database, self.delay_seconds, self.provider = (
            database,
            delay_seconds,
            provider,
        )
        self.sessions: dict[str, WebSession] = {}
        self.lock = RLock()

    def new_id(self, provider: str | None = None) -> str:
        selected = self.provider if provider is None else provider
        if not isinstance(selected, str) or selected not in PROVIDERS:
            raise ValueError("模型只能选择 scripted、qwen 或 glm")
        return f"{selected}.{uuid4().hex}"

    def get(self, session_id: str) -> WebSession:
        if not valid_session_id(session_id):
            raise ValueError("无效的会话 ID")
        with self.lock:
            if session_id not in self.sessions:
                if len(self.sessions) >= 64:
                    raise SessionConflictError("演示服务会话已达上限，请重启服务")
                self.sessions[session_id] = WebSession(
                    session_id, self.database, self.delay_seconds
                )
            return self.sessions[session_id]

    def close(self):
        for session in self.sessions.values():
            session.close()
