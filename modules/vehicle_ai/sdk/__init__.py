"""独立会话、事务持久化的本地座舱仿真SDK。"""

import json
import math
import sqlite3
import threading
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any

from .catalog import capabilities, initial_state
from .navigation import emit
from .receipts import record_failure
from .operations import (
    SDKError,
    advance_state,
    dispatch,
    focus,
    pause_for_call,
    require,
)
from modules.vehicle_ai.simulation import (
    FaultInjector,
    SimulationTimeline,
    SimulationTimelineEvent,
)


def validate(value, spec):
    kind = spec["type"]
    valid = (
        isinstance(value, str)
        if kind == "string"
        else isinstance(value, bool)
        if kind == "boolean"
        else isinstance(value, int) and not isinstance(value, bool)
        if kind == "integer"
        else isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
    require(valid, "INVALID_ARGUMENT", "参数类型错误")
    if "enum" in spec:
        require(value in spec["enum"], "INVALID_ARGUMENT", "参数不在支持范围内")
    for key, predicate in [
        ("minimum", lambda x: value >= x),
        ("maximum", lambda x: value <= x),
        ("exclusiveMinimum", lambda x: value > x),
        ("minLength", lambda x: len(value) >= x),
        ("maxLength", lambda x: len(value) <= x),
    ]:
        if key in spec:
            require(predicate(spec[key]), "INVALID_ARGUMENT", "参数超出范围")


class SimulatedCockpit:
    """通过显式时钟驱动；查询保持纯读取，所有成功写入具有原子收据。"""

    def __init__(
        self,
        database: str | Path = ":memory:",
        session_id: str = "default",
        seed: int = 1,
    ):
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id不能为空")
        if str(database) != ":memory:":
            Path(database).expanduser().parent.mkdir(parents=True, exist_ok=True)
            database = Path(database).expanduser()
        self.session_id = session_id
        self._lock = threading.RLock()
        self._listeners: list = []
        self._fault_injector = FaultInjector(seed)
        self._simulation_timeline = SimulationTimeline()
        self._db = sqlite3.connect(
            str(database), check_same_thread=False, isolation_level=None
        )
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS cockpit_sessions (session TEXT PRIMARY KEY, state TEXT NOT NULL, revision INTEGER NOT NULL, clock REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS cockpit_commands (session TEXT, id TEXT, fingerprint TEXT, receipt TEXT, PRIMARY KEY(session,id));
            CREATE TABLE IF NOT EXISTS cockpit_events (seq INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, payload TEXT);
        """)
        self._db.execute(
            "INSERT OR IGNORE INTO cockpit_sessions VALUES (?, ?, 0, 0)",
            (session_id, json.dumps(initial_state(), ensure_ascii=False)),
        )
        self._catalog = {c["name"]: c for c in capabilities()}
        self._closed = False

    def capabilities(self):
        return deepcopy(list(self._catalog.values()))

    def _load(self):
        row = self._db.execute(
            "SELECT state, revision, clock FROM cockpit_sessions WHERE session=?",
            (self.session_id,),
        ).fetchone()
        return json.loads(row[0]), row[1], row[2]

    def _save(self, state, revision, clock, event):
        domain_events = state.pop("_domain_events", [])
        for item in domain_events:
            item.setdefault("simulation_time", clock)
            item["revision"] = revision
            self._db.execute(
                "INSERT INTO cockpit_events(session,payload) VALUES (?,?)",
                (self.session_id, json.dumps(item, ensure_ascii=False)),
            )
        event["domain_events"] = domain_events
        self._db.execute(
            "UPDATE cockpit_sessions SET state=?,revision=?,clock=? WHERE session=?",
            (json.dumps(state, ensure_ascii=False), revision, clock, self.session_id),
        )
        event.update(revision=revision, simulation_time=clock)
        self._db.execute(
            "INSERT INTO cockpit_events(session,payload) VALUES (?,?)",
            (self.session_id, json.dumps(event, ensure_ascii=False)),
        )

    def _publish(self, event):
        for item in event.get("domain_events", []):
            self._publish(item)
        for listener in tuple(self._listeners):
            try:
                listener(deepcopy(event))
            except Exception:
                # 订阅者异常不能改变已提交的设备执行结果。
                continue

    def snapshot(self):
        with self._lock:
            self._db.execute("BEGIN")
            try:
                state, rev, clock = self._load()
                commands = [
                    json.loads(r[0])
                    for r in self._db.execute(
                        "SELECT receipt FROM cockpit_commands WHERE session=? ORDER BY rowid DESC LIMIT 100",
                        (self.session_id,),
                    )
                ][::-1]
                events = [
                    json.loads(r[0])
                    for r in self._db.execute(
                        "SELECT payload FROM cockpit_events WHERE session=? ORDER BY seq DESC LIMIT 100",
                        (self.session_id,),
                    )
                ][::-1]
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        return dict(
            domains=state,
            revision=rev,
            simulation_time=clock,
            commands=commands,
            events=events,
        )

    def execute(self, name: str, arguments: dict, command_id: str | None = None):
        event = None
        identifier = command_id or uuid.uuid4().hex
        fingerprint = None
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                require(
                    isinstance(name, str) and name in self._catalog,
                    "UNSUPPORTED_CAPABILITY",
                    "不支持的能力",
                )
                require(
                    isinstance(arguments, dict), "INVALID_ARGUMENT", "参数必须为字典"
                )
                require(
                    command_id is None
                    or isinstance(command_id, str)
                    and 0 < len(command_id) <= 200,
                    "INVALID_ARGUMENT",
                    "指令标识无效",
                )
                cap = self._catalog[name]
                fingerprint = json.dumps(
                    [name, arguments], sort_keys=True, ensure_ascii=False
                )
                specs = cap["parameters"]["properties"]
                require(
                    not (arguments.keys() - specs.keys()),
                    "INVALID_ARGUMENT",
                    "存在未知参数",
                )
                a = {}
                for k, spec in specs.items():
                    require(
                        k in arguments or "default" in spec,
                        "INVALID_ARGUMENT",
                        "缺少参数：" + k,
                    )
                    a[k] = arguments.get(k, spec.get("default"))
                    validate(a[k], spec)
                fingerprint = json.dumps([name, a], sort_keys=True, ensure_ascii=False)
                identifier = command_id or uuid.uuid4().hex
                old = self._db.execute(
                    "SELECT fingerprint, receipt FROM cockpit_commands WHERE session=? AND id=?",
                    (self.session_id, identifier),
                ).fetchone()
                if old:
                    require(
                        old[0] == fingerprint,
                        "IDEMPOTENCY_CONFLICT",
                        "同一指令标识不能用于不同参数",
                    )
                    self._db.execute("COMMIT")
                    return json.loads(old[1])
                fault_entry = self._fault_injector.pop(name)
                fault = fault_entry.mode if fault_entry is not None else None
                if fault_entry is not None:
                    self._simulation_timeline.append(
                        SimulationTimelineEvent.create(
                            int(self._load()[2]),
                            "fault_triggered",
                            {
                                "seed": self._fault_injector.seed,
                                "target": name,
                                "mode": fault_entry.mode,
                                "remaining": fault_entry.remaining,
                            },
                        )
                    )
                if fault in {"TIMEOUT_BEFORE", "DEVICE_UNAVAILABLE"}:
                    raise SDKError(fault, "设备尚未执行指令")
                state, rev, clock = self._load()
                data = dispatch(state, name, a)
                result = dict(
                    success=True,
                    message="查询完成" if cap["read_only"] else "指令已执行并核验",
                    data=data,
                    error=None,
                )
                if not cap["read_only"]:
                    rev += 1
                    receipt = dict(
                        command_id=identifier,
                        name=name,
                        revision=rev,
                        simulation_time=clock,
                        status="committed",
                    )
                    data.update(
                        receipt=receipt, verified_state=deepcopy(state[cap["domain"]])
                    )
                    if fault == "TIMEOUT_AFTER":
                        result.update(
                            success=False,
                            message="响应超时，设备执行结果需要查询核验",
                            error="TIMEOUT_AFTER",
                        )
                        data["outcome_unknown"] = True
                        data.pop("verified_state")
                        receipt["status"] = "outcome_unknown"
                    event = dict(
                        type="command",
                        name=name,
                        command_id=identifier,
                        domain=cap["domain"],
                    )
                    self._save(state, rev, clock, event)
                    self._db.execute(
                        "INSERT INTO cockpit_commands VALUES (?,?,?,?)",
                        (
                            self.session_id,
                            identifier,
                            fingerprint,
                            json.dumps(result, ensure_ascii=False),
                        ),
                    )
                self._db.execute("COMMIT")
            except SDKError as exc:
                self._db.execute("ROLLBACK")
                failure = dict(success=False, message=str(exc), data={}, error=exc.code)
                if fingerprint is not None and not self._catalog[name]["read_only"]:
                    failure, event = record_failure(
                        self, name, identifier, fingerprint, failure
                    )
                result = failure
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        if event:
            self._publish(event)
        return result

    def advance(self, seconds: float):
        validate(seconds, {"type": "number", "minimum": 0, "maximum": 31536000})
        return self._control(
            "advance", lambda s: advance_state(s, seconds, self._load()[2]), seconds
        )

    def _control(self, kind, operation, seconds=0):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                state, rev, clock = self._load()
                operation(state)
                event = dict(type=kind)
                self._save(state, rev + 1, clock + seconds, event)
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        self._publish(event)
        return self.snapshot()

    def ingest(self, domain: str, values: dict[str, Any], *, simulated: bool = True):
        """显式注入环境输入；每个域只接受列出的外部可控字段。"""
        specs: dict[str, dict[str, dict[str, Any]]] = {
            "vehicle": {
                "speed_kmh": {"type": "number", "minimum": 0, "maximum": 250},
                "gear": {"type": "string", "enum": ["P", "R", "N", "D"]},
            },
            "energy": {
                "plugged_in": {"type": "boolean"},
                "battery_percent": {"type": "number", "minimum": 0, "maximum": 100},
            },
            "hmi": {
                "recognized_text": {"type": "string", "minLength": 1, "maxLength": 1000}
            },
            "climate": {
                "current_temperature_c": {
                    "type": "number",
                    "minimum": -40,
                    "maximum": 80,
                }
            },
            "communication": {
                "incoming_contact_id": {"type": "string", "minLength": 1}
            },
            "perception": {
                "kind": {"type": "string", "minLength": 1, "maxLength": 100},
                "value": {"type": "string", "maxLength": 1000},
            },
        }
        require(
            domain in specs and isinstance(values, dict) and bool(values),
            "INVALID_ARGUMENT",
            "环境域或输入无效",
        )
        require(
            not values.keys() - specs[domain].keys(), "INVALID_ARGUMENT", "未知环境字段"
        )
        for k, v in values.items():
            validate(v, specs[domain][k])

        def apply(s):
            if domain == "hmi":
                text = values["recognized_text"]
                s["hmi"]["recognized_text"] = text
                s["hmi"]["recognized_events"] = (
                    s["hmi"]["recognized_events"]
                    + [dict(text=text, simulated=simulated)]
                )[-100:]
                emit(s, "asr_recognized", "hmi", text=text, simulated=simulated)
            elif domain == "climate":
                for z in s[domain]["zones"].values():
                    z["current_temperature_c"] = values["current_temperature_c"]
            elif domain == "communication":
                dispatch(s, "place_call", {"contact_id": values["incoming_contact_id"]})
                s[domain]["call"].update(direction="incoming", state="ringing")
                pause_for_call(s)
            elif domain == "perception":
                require(
                    set(values) == {"kind", "value"},
                    "INVALID_ARGUMENT",
                    "感知输入需要kind和value",
                )
                dispatch(s, "ingest_perception", values)
            else:
                s[domain].update(values)
                v = s["vehicle"]
                require(
                    not v["speed_kmh"] or v["gear"] in {"D", "R"},
                    "SAFETY_INTERLOCK",
                    "行驶必须使用D或R挡",
                )
                if v["speed_kmh"] or v["gear"] != "P":
                    require(
                        not v["trunk_open"]
                        and not any(v["doors"].values())
                        and v["locked"]
                        and not s["energy"]["plugged_in"],
                        "SAFETY_INTERLOCK",
                        "车身或充电状态不允许行驶",
                    )
                if not s["energy"]["plugged_in"]:
                    s["energy"]["charging"] = False
                e = s["energy"]
                e["range_km"] = (
                    e["battery_percent"] / 100 * e["capacity_kwh"] / e["energy_per_km"]
                )
            focus(s)

        return self._control("environment:" + domain, apply)

    def inject_fault(self, name: str, mode: str, count: int = 1):
        require(name in self._catalog, "UNSUPPORTED_CAPABILITY", "不支持的能力")
        require(
            mode in {"TIMEOUT_BEFORE", "TIMEOUT_AFTER", "DEVICE_UNAVAILABLE"},
            "INVALID_ARGUMENT",
            "故障模式无效",
        )
        require(
            type(count) is int and count > 0,
            "INVALID_ARGUMENT",
            "故障次数必须是正整数",
        )
        with self._lock:
            self._fault_injector.inject(name, mode, count=count)
            self._simulation_timeline.append(
                SimulationTimelineEvent.create(
                    int(self._load()[2]),
                    "fault_injected",
                    {
                        "seed": self._fault_injector.seed,
                        "target": name,
                        "mode": mode,
                        "count": count,
                    },
                )
            )

    def simulation_timeline(self) -> list[dict]:
        return self._simulation_timeline.to_dict()

    def legacy_vehicle(self):
        s = self.snapshot()["domains"]
        v, c, m, n = (s[k] for k in ["vehicle", "climate", "media", "navigation"])
        return dict(
            speed_kmh=v["speed_kmh"],
            gear=v["gear"],
            cabin_temperature_c=c["zones"]["driver"]["current_temperature_c"],
            target_temperature_c=c["zones"]["driver"]["target_temperature_c"],
            ac_enabled=c["enabled"],
            driver_window_open=v["windows"]["driver"] > 0,
            passenger_window_open=v["windows"]["passenger"] > 0,
            media_playing=m["playing"],
            media_title=m["title"],
            volume=m["volume"],
            navigation_state=n["state"],
            navigation_destination_id=n["destination"]["poi_id"]
            if n["destination"]
            else None,
            navigation_destination=n["destination"]["name"]
            if n["destination"]
            else None,
        )

    def subscribe(self, listener):
        with self._lock:
            self._listeners.append(listener)

        def unsubscribe():
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return unsubscribe

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._db.close()

    def __del__(self):
        """在测试或异常路径未显式关闭时释放模拟车机连接。"""
        try:
            self.close()
        except Exception:
            pass
