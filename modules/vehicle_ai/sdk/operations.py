"""领域指令执行和显式仿真时钟演进。"""

from copy import deepcopy
from .catalog import CONTACTS, POIS, TRACKS
from .navigation import emit, progress, routes, start, waypoint


class SDKError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require(condition, code, message):
    if not condition:
        raise SDKError(code, message)


def parked(s):
    require(
        s["vehicle"]["speed_kmh"] == 0 and s["vehicle"]["gear"] == "P",
        "SAFETY_INTERLOCK",
        "车辆必须停车并挂入P挡",
    )


def focus(s):
    s["hmi"]["audio_focus"] = (
        "call"
        if s["communication"]["call"]
        else "voice"
        if s["hmi"]["speaking"]
        else "media"
        if s["media"]["playing"]
        else "none"
    )


def contact(identifier):
    matches = [c for c in CONTACTS if c["contact_id"] == identifier]
    require(matches, "NOT_FOUND", "联系人不存在")
    return deepcopy(matches[0])


def poi(identifier):
    matches = [p for p in POIS if p["poi_id"] == identifier]
    require(matches, "NOT_FOUND", "目的地不存在")
    return deepcopy(matches[0])


def pause_for_call(s):
    m = s["media"]
    if m["playing"]:
        m["resume_token"] = m["user_revision"]
        m["playing"] = False


def dispatch(s, name, a):
    v, c, m, n = (s[k] for k in ["vehicle", "climate", "media", "navigation"])
    if name.startswith("get_"):
        result = deepcopy(s[name[4:-7]])
        if name == "get_vehicle_status":
            result.update(legacy_aliases(s))
        elif name == "get_media_status":
            result.update(media_playing=m["playing"], media_title=m["title"])
        elif name == "get_climate_status":
            result.update(
                cabin_temperature_c=c["zones"]["driver"]["current_temperature_c"],
                target_temperature_c=c["zones"]["driver"]["target_temperature_c"],
                ac_enabled=c["enabled"],
            )
        return result
    if name == "search_nearby_rest_area":
        q = a["preferred_area"].casefold()
        return {
            "candidates": [
                deepcopy(p)
                for p in POIS
                if p["kind"] == "rest_area"
                and p["distance_km"] <= a["max_distance_km"]
                and (not q or q in str(p).casefold())
            ][: a["limit"]]
        }
    if name in {
        "search_poi",
        "search_media",
        "search_contacts",
        "search_charging_stations",
    }:
        source = (
            TRACKS
            if name == "search_media"
            else CONTACTS
            if name == "search_contacts"
            else POIS
        )
        q = a.get("query", "").casefold()
        rows = [
            deepcopy(p)
            for p in source
            if (not q or q in str(p).casefold())
            and (name != "search_charging_stations" or p.get("kind") == "charger")
        ]
        return {"results": rows[: a.get("limit", 20)]}
    if name == "plan_route":
        return {"routes": routes(poi(a["poi_id"]))}
    if name == "set_driver_window":
        v["windows"]["driver"] = 100 if a["open"] else 0
    elif name == "set_window":
        v["windows"][a["window"]] = a["position"]
    elif name == "set_door":
        parked(s)
        require(not a["open"] or not v["locked"], "SAFETY_INTERLOCK", "请先解锁车门")
        v["doors"][a["door"]] = a["open"]
    elif name == "set_locks":
        if not a["locked"]:
            parked(s)
        require(
            not a["locked"] or not any(v["doors"].values()),
            "SAFETY_INTERLOCK",
            "车门未关闭",
        )
        v["locked"] = a["locked"]
    elif name == "set_trunk":
        parked(s)
        v["trunk_open"] = a["open"]
    elif name in {"set_lights", "set_wipers"}:
        v[name[4:]] = a["mode"]
    elif name in {"set_temperature", "set_zone_temperature"}:
        for z in [a["zone"]] if "zone" in a else list(c["zones"]):
            c["zones"][z]["target_temperature_c"] = a["temperature_c"]
    elif name == "set_ac":
        c["enabled"] = a["enabled"]
    elif name == "set_fan":
        c["fan_speed"] = a["speed"]
    elif name in {"set_recirculation", "set_defrost"}:
        c[name[4:]] = a["enabled"]
    elif name.startswith("set_seat_"):
        key = name[9:]
        if key == "position":
            parked(s)
        seat = s["comfort"]["seats"][a["seat"]]
        seat[key] = a.get("position", a.get("level"))
        if key in {"heat", "ventilation"} and a["level"]:
            seat["ventilation" if key == "heat" else "heat"] = 0
    elif name == "set_ambient_light":
        s["comfort"]["ambient"] = deepcopy(a)
    elif name == "start_navigation":
        choices = routes(poi(a["poi_id"]))
        selected = (
            choices[:1]
            if a["route_id"] == "fastest"
            else [r for r in choices if r["route_id"] == a["route_id"]]
        )
        require(selected, "INVALID_ARGUMENT", "路线不属于指定目的地")
        start(n, selected[0])
        e = s["energy"]
        e["energy_per_km"] = selected[0]["energy_per_km"]
        e["range_km"] = (
            e["battery_percent"] / 100 * e["capacity_kwh"] / e["energy_per_km"]
        )
    elif name == "add_waypoint":
        require(n["state"] == "ACTIVE", "INVALID_STATE", "请先启动导航")
        waypoint(n, poi(a["poi_id"]))
    elif name == "cancel_navigation":
        n.update(
            segments=[],
            completed_waypoints=[],
            state="IDLE",
            destination=None,
            waypoints=[],
            remaining_km=0.0,
            progress=0.0,
            route_distance_km=0.0,
        )
    elif name in {
        "play_music",
        "pause_music",
        "resume_media",
        "set_media_source",
        "queue_media",
    }:
        if name == "play_music":
            matches = [t for t in TRACKS if a["query"].casefold() in str(t).casefold()]
            require(matches, "NOT_FOUND", "模拟曲库没有匹配歌曲")
            t = matches[0]
            m.update(
                title=t["title"],
                track_id=t["track_id"],
                position_seconds=0.0,
                playing=True,
            )
        elif name == "pause_music":
            m["playing"] = False
        elif name == "resume_media":
            require(m["track_id"], "INVALID_STATE", "尚未选择歌曲")
            m["playing"] = True
        elif name == "set_media_source":
            m.update(
                source=a["source"],
                playing=False,
                title=None,
                track_id=None,
                position_seconds=0.0,
                queue=[],
            )
        else:
            require(
                any(t["track_id"] == a["track_id"] for t in TRACKS),
                "NOT_FOUND",
                "歌曲不存在",
            )
            m["queue"].append(a["track_id"])
        m["user_revision"] += 1
        m["resume_token"] = None
        if s["communication"]["call"]:
            m["playing"] = False
    elif name == "set_volume":
        m["volume"] = a["volume"]
    elif name == "set_charging_plan":
        s["energy"].update(a)
    elif name == "set_charging":
        parked(s)
        require(
            not a["enabled"] or s["energy"]["plugged_in"],
            "INVALID_STATE",
            "充电枪尚未连接",
        )
        s["energy"]["charging"] = a["enabled"]
    elif name == "place_call":
        require(not s["communication"]["call"], "INVALID_STATE", "当前已有通话")
        s["communication"]["call"] = dict(
            contact=contact(a["contact_id"]),
            direction="outgoing",
            state="active",
            duration_seconds=0.0,
        )
        if s["hmi"]["speaking"]:
            emit(
                s, "voice_interrupted", "hmi", text=s["hmi"]["speaking"], reason="call"
            )
            s["hmi"].update(speaking=None, speech_remaining_seconds=0.0)
        pause_for_call(s)
    elif name == "hang_up":
        require(s["communication"]["call"], "INVALID_STATE", "当前没有通话")
        s["communication"]["call"] = None
        if m["resume_token"] == m["user_revision"]:
            m["playing"] = True
        m["resume_token"] = None
    elif name == "speak":
        require(not s["communication"]["call"], "AUDIO_FOCUS_BUSY", "通话占用音频焦点")
        s["hmi"].update(
            speaking=a["text"], speech_remaining_seconds=max(1, len(a["text"]) / 4)
        )
    elif name == "interrupt_voice":
        if s["hmi"]["speaking"]:
            emit(
                s, "voice_interrupted", "hmi", text=s["hmi"]["speaking"], reason="user"
            )
        s["hmi"].update(speaking=None, speech_remaining_seconds=0.0)
    elif name == "notify":
        s["hmi"]["notifications"] = (s["hmi"]["notifications"] + [a["text"]])[-100:]
    elif name == "save_profile":
        s["profile"]["saved"][a["name"]] = deepcopy(
            {k: s[k] for k in ["climate", "comfort"]}
        )
        for zone in s["profile"]["saved"][a["name"]]["climate"]["zones"].values():
            zone.pop("current_temperature_c", None)
    elif name == "restore_profile":
        parked(s)
        require(a["name"] in s["profile"]["saved"], "NOT_FOUND", "配置不存在，请先保存")
        readings = {
            k: z["current_temperature_c"] for k, z in s["climate"]["zones"].items()
        }
        s.update(deepcopy(s["profile"]["saved"][a["name"]]))
        for k, value in readings.items():
            s["climate"]["zones"][k]["current_temperature_c"] = value
        s["profile"]["active"] = a["name"]
    elif name == "ingest_perception":
        s["perception"]["latest"][a["kind"]] = a["value"]
        s["perception"]["history"] = (s["perception"]["history"] + [deepcopy(a)])[-100:]
    else:
        from .extensions import execute_extension

        result = execute_extension(s, name, a)
        focus(s)
        return {**legacy_aliases(s), **result}
    focus(s)
    return legacy_aliases(s)


def advance_state(s, seconds, clock=0):
    """读取不驱动时间；温控、路线、媒体和电池只在此推进。"""
    for z in s["climate"]["zones"].values():
        delta = z["target_temperature_c"] - z["current_temperature_c"]
        rate = 0.02 * s["climate"]["fan_speed"] if s["climate"]["enabled"] else 0
        z["current_temperature_c"] += max(-rate * seconds, min(rate * seconds, delta))
    distance = s["vehicle"]["speed_kmh"] * seconds / 3600
    e, m = (s[k] for k in ["energy", "media"])
    progress(s, distance, clock, s["vehicle"]["speed_kmh"])
    e["battery_percent"] = max(
        0,
        e["battery_percent"] - distance * e["energy_per_km"] / e["capacity_kwh"] * 100,
    )
    if e["charging"]:
        # 计划时间采用仿真日内小时，跨日累加可充电时段。
        def eligible(t):
            days, remainder = divmod(t, 86400)
            start = e["start_hour"] * 3600
            return days * (86400 - start) + max(0, remainder - start)

        charging_seconds = eligible(clock + seconds) - eligible(clock)
        e["battery_percent"] = min(
            max(e["target_percent"], e["battery_percent"]),
            e["battery_percent"]
            + e["power_kw"] * charging_seconds / 3600 / e["capacity_kwh"] * 100,
        )
        if e["battery_percent"] >= e["target_percent"]:
            e["charging"] = False
    e["range_km"] = e["battery_percent"] / 100 * e["capacity_kwh"] / e["energy_per_km"]
    h = s["hmi"]
    voice_blocked = min(seconds, h["speech_remaining_seconds"]) if h["speaking"] else 0
    if m["playing"] and not s["communication"]["call"]:
        m["position_seconds"] += seconds - voice_blocked
        while m["track_id"]:
            duration = next(
                t["duration_seconds"] for t in TRACKS if t["track_id"] == m["track_id"]
            )
            if m["position_seconds"] < duration:
                break
            if not m["queue"]:
                m.update(playing=False, position_seconds=float(duration))
                break
            t = next(t for t in TRACKS if t["track_id"] == m["queue"].pop(0))
            m.update(
                track_id=t["track_id"],
                title=t["title"],
                position_seconds=m["position_seconds"] - duration,
            )
    if s["communication"]["call"] and s["communication"]["call"]["state"] == "active":
        s["communication"]["call"]["duration_seconds"] += seconds
    h["speech_remaining_seconds"] = max(0, h["speech_remaining_seconds"] - seconds)
    if not h["speech_remaining_seconds"] and h["speaking"]:
        emit(
            s,
            "voice_completed",
            "hmi",
            text=h["speaking"],
            simulation_time=clock + voice_blocked,
        )
        h["speaking"] = None
    focus(s)


def legacy_aliases(s):
    """保留原有工具回读字段，供已有计划核验器使用。"""
    v, c, m, n = (s[k] for k in ["vehicle", "climate", "media", "navigation"])
    return dict(
        navigation_state=n["state"],
        navigation_destination_id=n["destination"]["poi_id"]
        if n["destination"]
        else None,
        navigation_destination=n["destination"]["name"] if n["destination"] else None,
        media_playing=m["playing"],
        media_title=m["title"],
        volume=m["volume"],
        driver_window_open=v["windows"]["driver"] > 0,
        passenger_window_open=v["windows"]["passenger"] > 0,
        cabin_temperature_c=c["zones"]["driver"]["current_temperature_c"],
        target_temperature_c=c["zones"]["driver"]["target_temperature_c"],
        ac_enabled=c["enabled"],
    )
