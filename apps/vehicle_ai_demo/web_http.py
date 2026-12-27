"""本地 HTTP 与 SSE 接口；浏览器只提交意图和当前动作 ID。"""

from __future__ import annotations

import json
import logging
import secrets
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from apps.vehicle_ai_demo.web_session import (
    SessionConflictError,
    SessionRegistry,
    valid_session_id,
)
from modules.vehicle_ai.sdk.operations import SDKError
from apps.vehicle_ai_demo.web_speech import SpeechRecognizer, SpeechError


UI_ROOT = Path(__file__).with_name("web_ui")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/speech.js": ("speech.js", "text/javascript; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/graph.js": ("graph.js", "text/javascript; charset=utf-8"),
    "/cockpit.js": ("cockpit.js", "text/javascript; charset=utf-8"),
}
POST_FIELDS = {
    "/api/session": {"provider"},
    "/api/chat": {"text"},
    "/api/voice": {"text"},
    "/api/voice-transcript": {"text", "utterance_id"},
    "/api/confirm": {"action_id"},
    "/api/reject": {"action_id"},
    "/api/recover": set(),
    "/api/simulation": {
        "action",
        "seconds",
        "enabled",
        "tool",
        "mode",
        "command",
        "mission_id",
    },
}
LOGGER = logging.getLogger(__name__)


class RequestError(ValueError):
    """携带明确 HTTP 状态与错误码的请求错误。"""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code


def _reject_json_constant(value: str):
    raise ValueError(f"JSON 不支持 {value}")


class DemoHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, registry: SessionRegistry):
        self.registry = registry
        self.speech = SpeechRecognizer()
        super().__init__(address, DemoHandler)


class DemoHandler(BaseHTTPRequestHandler):
    server: DemoHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        # 高频 SSE 与状态读取不刷屏；错误通过操作事件显示在界面。
        pass

    def _json(self, status: int, payload: dict, cookie: str | None = None):
        data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.send_header("X-Content-Type-Options", "nosniff")
        if cookie:
            self.send_header(
                "Set-Cookie",
                f"vm_session={cookie}; Path=/; HttpOnly; SameSite=Strict; Max-Age=604800",
            )
        self.end_headers()
        self.wfile.write(data)

    def _session_id(self) -> str:
        cookies = SimpleCookie(self.headers.get("Cookie", ""))
        item = cookies.get("vm_session")
        if item is None or not valid_session_id(item.value):
            raise RequestError(401, "SESSION_REQUIRED", "请先打开演示首页建立会话")
        return item.value

    def _error(self, status: int, code: str, message: str):
        self._json(status, {"error": message, "code": code})

    def _handle_error(self, error: Exception):
        if isinstance(error, (BrokenPipeError, ConnectionResetError)):
            return
        if getattr(self, "_sse_started", False):
            LOGGER.exception("SSE 连接异常，等待客户端重新连接")
            return
        if isinstance(error, SpeechError):
            self._error(422, "SPEECH_ERROR", str(error))
        elif isinstance(error, RequestError):
            self._error(error.status, error.code, str(error))
        elif isinstance(error, SDKError):
            self._error(
                400 if error.code == "INVALID_ARGUMENT" else 409, error.code, str(error)
            )
        elif isinstance(error, SessionConflictError):
            self._error(409, "SESSION_CONFLICT", str(error))
        elif isinstance(error, (ValueError, CookieError)):
            self._error(400, "INVALID_REQUEST", str(error))
        elif isinstance(error, TimeoutError):
            self._error(408, "REQUEST_TIMEOUT", "请求读取超时，请重新提交")
        else:
            LOGGER.exception("Web 接口执行失败")
            self._error(500, "INTERNAL_ERROR", "服务内部错误，请查看终端日志")

    def do_GET(self):
        if not self._valid_host():
            self._error(403, "HOST_FORBIDDEN", "仅允许本地演示地址")
            return
        path = urlsplit(self.path).path
        try:
            if path in ASSETS:
                filename, content_type = ASSETS[path]
                data = (UI_ROOT / filename).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; object-src 'none'; frame-ancestors 'none'",
                )
                self.end_headers()
                self.wfile.write(data)
            elif path == "/api/bootstrap":
                cookies = SimpleCookie(self.headers.get("Cookie", ""))
                item = cookies.get("vm_session")
                session_id = (
                    item.value
                    if item and valid_session_id(item.value)
                    else self.server.registry.new_id()
                )
                session = self.server.registry.get(session_id)
                self._json(
                    200,
                    {
                        **session.view(),
                        "token": session.token,
                        "speech": self.server.speech.status(),
                    },
                    cookie=session_id,
                )
            elif path == "/api/events":
                self._events()
            elif path == "/api/state":
                self._json(200, self.server.registry.get(self._session_id()).view())
            else:
                self._error(404, "NOT_FOUND", "页面不存在")
        except Exception as error:
            self._handle_error(error)

    def _write_event(self, kind: str, payload: dict, event_id: int | None = None):
        body = json.dumps(payload, ensure_ascii=False, default=str)
        prefix = f"id: {event_id}\n" if event_id is not None else ""
        self.wfile.write(f"{prefix}event: {kind}\ndata: {body}\n\n".encode("utf-8"))

    def _events(self):
        session = self.server.registry.get(self._session_id())
        query = parse_qs(urlsplit(self.path).query)
        cursor = int(self.headers.get("Last-Event-ID", query.get("cursor", ["0"])[0]))
        if cursor < 0:
            raise ValueError("无效的事件位置")
        with session.condition:
            resync = cursor > session.sequence or bool(
                session.events and cursor < session.events[0]["id"] - 1
            )
            if resync:
                cursor = session.sequence
            snapshot = {**session.view(include_graph=False), "resync": resync}
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True
        self._sse_started = True
        self._write_event("snapshot", snapshot)
        self.wfile.flush()
        if resync:
            return
        while True:
            resync_snapshot = None
            with session.condition:
                pending = [event for event in session.events if event["id"] > cursor]
                if not pending:
                    session.condition.wait(timeout=10)
                    pending = [
                        event for event in session.events if event["id"] > cursor
                    ]
                # 连接缓慢导致事件窗口越界时，要求浏览器重新获取完整状态。
                if pending and pending[0]["id"] > cursor + 1:
                    resync_snapshot = {
                        **session.view(include_graph=False),
                        "resync": True,
                    }
            if resync_snapshot is not None:
                self._write_event("snapshot", resync_snapshot)
                self.wfile.flush()
                return
            if not pending:
                self.wfile.write(b": heartbeat\n\n")
            for event in pending:
                self._write_event("update", event, event["id"])
                cursor = event["id"]
            self.wfile.flush()

    def _read_payload(self, path: str) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise RequestError(415, "JSON_REQUIRED", "请求必须使用 JSON")
        if self.headers.get("Transfer-Encoding"):
            raise RequestError(400, "INVALID_LENGTH", "请求必须提供明确的内容长度")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise RequestError(411, "LENGTH_REQUIRED", "请求缺少内容长度")
        if not raw_length.isascii() or not raw_length.isdecimal():
            raise RequestError(400, "INVALID_LENGTH", "请求内容长度无效")
        length = int(raw_length)
        if length > 16384:
            raise RequestError(413, "PAYLOAD_TOO_LARGE", "请求不能超过 16 KiB")
        if length == 0:
            raise RequestError(400, "EMPTY_BODY", "请求内容不能为空")
        self.connection.settimeout(10)
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise RequestError(400, "INCOMPLETE_BODY", "请求内容不完整")
        try:
            payload = json.loads(
                raw.decode("utf-8"), parse_constant=_reject_json_constant
            )
        except (ValueError, UnicodeError) as error:
            raise RequestError(
                400, "INVALID_JSON", "请求必须是有效的 UTF-8 JSON"
            ) from error
        if not isinstance(payload, dict):
            raise RequestError(400, "INVALID_PAYLOAD", "请求必须是 JSON 对象")
        if set(payload) - POST_FIELDS[path]:
            raise RequestError(400, "UNKNOWN_FIELDS", "请求包含该接口不支持的字段")
        if path == "/api/session" and "provider" in payload:
            if not isinstance(payload["provider"], str):
                raise RequestError(400, "INVALID_PROVIDER", "模型名称必须是字符串")
        return payload

    def do_POST(self):
        try:
            if not self._valid_host():
                self._error(403, "HOST_FORBIDDEN", "仅允许本地演示地址")
                return
            host = self.headers.get("Host", "")
            if self.headers.get("Origin") not in {None, f"http://{host}"}:
                self._error(403, "ORIGIN_FORBIDDEN", "拒绝跨来源请求")
                return
            path = urlsplit(self.path).path
            if path not in POST_FIELDS and path != "/api/transcribe":
                self._error(404, "NOT_FOUND", "接口不存在")
                return
            session = self.server.registry.get(self._session_id())
            if self.headers.get("X-VehicleMind-Token") != session.token:
                self._error(403, "TOKEN_INVALID", "会话令牌无效，请刷新页面")
                return
            if path == "/api/transcribe":
                raw_length = self.headers.get("Content-Length", "")
                if (
                    self.headers.get("Transfer-Encoding")
                    or not raw_length.isascii()
                    or not raw_length.isdecimal()
                ):
                    raise RequestError(411, "LENGTH_REQUIRED", "音频需要明确长度")
                length = int(raw_length)
                if not 0 < length <= 5 * 1024 * 1024:
                    raise RequestError(
                        413, "AUDIO_TOO_LARGE", "音频必须为 1 字节至 5 MiB"
                    )
                if self.headers.get_content_type() not in {
                    "audio/webm",
                    "audio/ogg",
                    "audio/mp4",
                    "audio/wav",
                }:
                    raise RequestError(415, "AUDIO_REQUIRED", "不支持的音频类型")
                self.connection.settimeout(15)
                audio = self.rfile.read(length)
                if len(audio) != length:
                    raise RequestError(400, "INCOMPLETE_BODY", "音频内容不完整")
                result = self.server.speech.transcribe(audio)
                utterance_id = secrets.token_urlsafe(24)
                with session.condition:
                    session.speech_utterance = utterance_id
                self._json(200, {**result, "utterance_id": utterance_id})
                return
            payload = self._read_payload(path)
            if path == "/api/simulation":
                self._json(200, session.simulate(payload))
            elif path == "/api/session":
                with session.condition:
                    if session.busy:
                        raise SessionConflictError("请等待当前操作结束后创建新会话")
                    session_id = self.server.registry.new_id(payload.get("provider"))
                    created = self.server.registry.get(session_id)
                self._json(
                    200, {**created.view(), "token": created.token}, cookie=session_id
                )
            else:
                kind = path.rsplit("/", 1)[1]
                if kind == "voice-transcript":
                    with session.condition:
                        if not payload.get("utterance_id") or payload[
                            "utterance_id"
                        ] != getattr(session, "speech_utterance", None):
                            raise RequestError(
                                409,
                                "STALE_UTTERANCE",
                                "识别结果已使用或已失效，请重新录音",
                            )
                        payload["real_audio"] = True
                        event_id = session.submit("voice", payload)
                        session.speech_utterance = None
                else:
                    event_id = session.submit(kind, payload)
                self._json(202, {"accepted": True, "event_id": event_id})
        except Exception as error:
            self._handle_error(error)

    def _valid_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}
