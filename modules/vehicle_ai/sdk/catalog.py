"""座舱能力目录、参数约束和确定性初始数据。"""

from copy import deepcopy


def field(kind, default=None, **bounds):
    result = {"type": kind, **bounds}
    if default is not None:
        result["default"] = default
    return result


STR = field("string", minLength=1, maxLength=1000)
BOOL = field("boolean")
PERCENT = field("number", minimum=0, maximum=100)
ZONE = field("string", enum=["driver", "passenger", "rear"])
SEAT = field("string", enum=["driver", "passenger", "rear_left", "rear_right"])
TEMP = field("number", minimum=16, maximum=32)
LEVEL = field("integer", minimum=0, maximum=3)
LIMIT = field("integer", 5, minimum=1, maximum=20)
DOMAINS = (
    "vehicle",
    "climate",
    "comfort",
    "navigation",
    "media",
    "energy",
    "communication",
    "hmi",
    "profile",
    "perception",
)


def capabilities():
    """所有参数都是标量，便于现有工具验证器直接消费。"""
    result = []

    def add(name, domain, description, parameters=None, confirm=False, read=False):
        parameters = parameters or {}
        result.append(
            dict(
                name=name,
                domain=domain,
                description=description,
                parameters={
                    "type": "object",
                    "properties": deepcopy(parameters),
                    "required": [
                        k for k, v in parameters.items() if "default" not in v
                    ],
                    "additionalProperties": False,
                },
                read_only=read,
                requires_confirmation=confirm,
            )
        )

    for domain in DOMAINS:
        add(f"get_{domain}_status", domain, f"读取{domain}实时状态", read=True)
    rows = [
        (
            "set_air_direction",
            "climate",
            {
                "zone": ZONE,
                "direction": field(
                    "string", enum=["face", "feet", "face_feet", "windshield"]
                ),
            },
            False,
        ),
        ("answer_call", "communication", {}, False),
        ("draft_message", "communication", {"contact_id": STR, "text": STR}, False),
        ("send_draft", "communication", {"message_id": STR}, True),
        ("switch_user", "profile", {"user_id": STR}, True),
        ("assign_occupant", "profile", {"seat": SEAT, "user_id": STR}, True),
        (
            "set_window",
            "vehicle",
            {
                "window": field(
                    "string", enum=["driver", "passenger", "rear_left", "rear_right"]
                ),
                "position": PERCENT,
            },
            True,
        ),
        ("set_driver_window", "vehicle", {"open": BOOL}, True),
        (
            "set_door",
            "vehicle",
            {
                "door": field(
                    "string", enum=["driver", "passenger", "rear_left", "rear_right"]
                ),
                "open": BOOL,
            },
            True,
        ),
        ("set_locks", "vehicle", {"locked": BOOL}, True),
        ("set_trunk", "vehicle", {"open": BOOL}, True),
        (
            "set_lights",
            "vehicle",
            {"mode": field("string", enum=["off", "auto", "low", "high"])},
            False,
        ),
        (
            "set_wipers",
            "vehicle",
            {"mode": field("string", enum=["off", "auto", "low", "high"])},
            False,
        ),
        ("set_temperature", "climate", {"temperature_c": TEMP}, False),
        (
            "set_zone_temperature",
            "climate",
            {"zone": ZONE, "temperature_c": TEMP},
            False,
        ),
        ("set_ac", "climate", {"enabled": BOOL}, False),
        (
            "set_fan",
            "climate",
            {"speed": field("integer", minimum=0, maximum=7)},
            False,
        ),
        ("set_recirculation", "climate", {"enabled": BOOL}, False),
        ("set_defrost", "climate", {"enabled": BOOL}, False),
        ("set_seat_position", "comfort", {"seat": SEAT, "position": PERCENT}, True),
        ("set_seat_heat", "comfort", {"seat": SEAT, "level": LEVEL}, False),
        ("set_seat_ventilation", "comfort", {"seat": SEAT, "level": LEVEL}, False),
        (
            "set_ambient_light",
            "comfort",
            {
                "color": field(
                    "string", enum=["blue", "white", "red", "amber", "green", "purple"]
                ),
                "brightness": PERCENT,
            },
            False,
        ),
        (
            "start_navigation",
            "navigation",
            {"poi_id": STR, "route_id": field("string", "fastest")},
            True,
        ),
        ("cancel_navigation", "navigation", {}, True),
        ("add_waypoint", "navigation", {"poi_id": STR}, True),
        ("play_music", "media", {"query": STR}, False),
        ("pause_music", "media", {}, False),
        ("resume_media", "media", {}, False),
        ("queue_media", "media", {"track_id": STR}, False),
        (
            "set_media_source",
            "media",
            {"source": field("string", enum=["local", "radio", "bluetooth"])},
            False,
        ),
        (
            "set_volume",
            "media",
            {"volume": field("integer", minimum=0, maximum=100)},
            False,
        ),
        (
            "set_charging_plan",
            "energy",
            {
                "target_percent": field("number", minimum=20, maximum=100),
                "start_hour": field("integer", minimum=0, maximum=23),
            },
            False,
        ),
        ("set_charging", "energy", {"enabled": BOOL}, False),
        ("place_call", "communication", {"contact_id": STR}, True),
        ("hang_up", "communication", {}, False),
        ("send_message", "communication", {"contact_id": STR, "text": STR}, True),
        ("speak", "hmi", {"text": STR}, False),
        ("interrupt_voice", "hmi", {}, False),
        ("notify", "hmi", {"text": STR}, False),
        ("save_profile", "profile", {"name": STR}, False),
        ("restore_profile", "profile", {"name": STR}, True),
        ("ingest_perception", "perception", {"kind": STR, "value": STR}, False),
    ]
    for name, domain, parameters, confirm in rows:
        add(name, domain, "模拟座舱操作：" + name, parameters, confirm)
    for name, domain, params in [
        (
            "search_nearby_rest_area",
            "navigation",
            {
                "preferred_area": field("string", "", maxLength=1000),
                "max_distance_km": field("number", 100, exclusiveMinimum=0),
                "limit": LIMIT,
            },
        ),
        ("plan_route", "navigation", {"poi_id": STR}),
        ("search_poi", "navigation", {"query": STR, "limit": LIMIT}),
        ("search_media", "media", {"query": STR, "limit": LIMIT}),
        ("search_contacts", "communication", {"query": STR}),
        ("search_charging_stations", "energy", {"limit": LIMIT}),
    ]:
        add(name, domain, "模拟座舱操作：" + name, params, read=True)
    return result


POIS = [
    dict(
        poi_id="rest_area_001",
        name="West Lake Rest Area",
        display_name_zh="西湖服务区",
        aliases=["西湖服务区", "西湖休息区"],
        distance_km=6.8,
        eta_minutes=8,
        kind="rest_area",
    ),
    dict(
        poi_id="rest_area_002",
        name="Riverside Service Area",
        display_name_zh="河滨服务区",
        aliases=["河滨服务区"],
        distance_km=12.4,
        eta_minutes=15,
        kind="rest_area",
    ),
    dict(
        poi_id="charger_001",
        name="湖畔充电站",
        display_name_zh="湖畔充电站",
        aliases=["充电站"],
        distance_km=3.2,
        eta_minutes=5,
        kind="charger",
        power_kw=120,
    ),
]
TRACKS = [
    dict(track_id="track_001", title="晴天", artist="模拟音乐库", duration_seconds=240),
    dict(track_id="track_002", title="夜曲", artist="模拟音乐库", duration_seconds=210),
    dict(
        track_id="track_003", title="轻音乐", artist="模拟音乐库", duration_seconds=300
    ),
]
CONTACTS = [
    dict(contact_id="contact_001", name="家人", number="10001"),
    dict(contact_id="contact_002", name="同事", number="10002"),
]


def initial_state():
    return dict(
        vehicle=dict(
            speed_kmh=0.0,
            gear="P",
            windows={k: 0 for k in ["driver", "passenger", "rear_left", "rear_right"]},
            doors={
                k: False for k in ["driver", "passenger", "rear_left", "rear_right"]
            },
            locked=True,
            trunk_open=False,
            lights="auto",
            wipers="off",
        ),
        climate=dict(
            enabled=True,
            fan_speed=2,
            recirculation=False,
            defrost=False,
            zones={
                k: dict(
                    current_temperature_c=26.0,
                    target_temperature_c=22.0,
                    air_direction="face",
                )
                for k in ["driver", "passenger", "rear"]
            },
        ),
        comfort=dict(
            seats={k: dict(position=50, heat=0, ventilation=0) for k in SEAT["enum"]},
            ambient=dict(color="blue", brightness=50),
        ),
        navigation=dict(
            route_id=None,
            energy_per_km=0.15,
            energy_kwh=0.0,
            segments=[],
            completed_waypoints=[],
            state="IDLE",
            destination=None,
            waypoints=[],
            remaining_km=0.0,
            progress=0.0,
            route_distance_km=0.0,
        ),
        media=dict(
            playing=False,
            title=None,
            track_id=None,
            source="local",
            volume=30,
            queue=[],
            position_seconds=0.0,
            user_revision=0,
            resume_token=None,
        ),
        energy=dict(
            battery_percent=72.0,
            range_km=360.0,
            capacity_kwh=75.0,
            energy_per_km=0.15,
            plugged_in=False,
            charging=False,
            power_kw=60.0,
            target_percent=80.0,
            start_hour=0,
        ),
        communication=dict(call=None, messages=[], next_message_id=1),
        hmi=dict(
            recognized_text=None,
            recognized_events=[],
            audio_focus="none",
            speaking=None,
            speech_remaining_seconds=0.0,
            notifications=[],
        ),
        profile=dict(
            active=None,
            saved={},
            users=[
                dict(user_id="user_001", name="驾驶员"),
                dict(user_id="user_002", name="乘客"),
            ],
            current_user_id="user_001",
            occupants={
                "driver": "user_001",
                "passenger": "user_002",
                "rear_left": None,
                "rear_right": None,
            },
        ),
        perception=dict(latest={}, history=[]),
    )
