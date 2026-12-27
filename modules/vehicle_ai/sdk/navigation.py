"""确定性路线备选及有序途经点演进。"""

from copy import deepcopy


def emit(s, kind, domain, **details):
    s.setdefault("_domain_events", []).append(dict(type=kind, domain=domain, **details))


def routes(p):
    """模拟快速路线与节能路线，距离估算使用固定公开系数。"""
    return [
        dict(
            route_id=key + "_" + p["poi_id"],
            destination=deepcopy(p),
            distance_km=p["distance_km"] * factor,
            eta_minutes=p["eta_minutes"] * eta,
            energy_kwh=p["distance_km"] * factor * rate,
            energy_per_km=rate,
        )
        for key, factor, eta, rate in [("fastest", 1, 1, 0.15), ("eco", 0.9, 1.2, 0.12)]
    ]


def start(n, route):
    n.update(
        state="ACTIVE",
        destination=deepcopy(route["destination"]),
        route_id=route["route_id"],
        energy_per_km=route["energy_per_km"],
        energy_kwh=route["energy_kwh"],
        remaining_km=route["distance_km"],
        route_distance_km=route["distance_km"],
        progress=0.0,
        waypoints=[],
        completed_waypoints=[],
        segments=[
            dict(
                poi=deepcopy(route["destination"]),
                remaining_km=route["distance_km"],
                waypoint=False,
            )
        ],
    )


def waypoint(n, p):
    """途经点按添加顺序排列在终点之前；每段长度使用目录估算距离。"""
    n["waypoints"].append(deepcopy(p))
    n["segments"].insert(
        len(n["segments"]) - 1,
        dict(poi=deepcopy(p), remaining_km=p["distance_km"], waypoint=True),
    )
    n["remaining_km"] += p["distance_km"]
    n["route_distance_km"] += p["distance_km"]
    n["energy_kwh"] += p["distance_km"] * n["energy_per_km"]
    n["progress"] = 1 - n["remaining_km"] / n["route_distance_km"]


def progress(s, distance, clock, speed):
    n = s["navigation"]
    if n["state"] != "ACTIVE":
        return
    travelled = 0.0
    while n["segments"] and distance > 0:
        segment = n["segments"][0]
        used = min(distance, segment["remaining_km"])
        segment["remaining_km"] -= used
        distance -= used
        travelled += used
        if segment["remaining_km"] > 1e-9:
            break
        n["segments"].pop(0)
        when = clock + travelled / speed * 3600
        if segment["waypoint"]:
            stop = n["waypoints"].pop(0)
            n["completed_waypoints"].append(stop)
            emit(
                s,
                "waypoint_arrived",
                "navigation",
                poi_id=stop["poi_id"],
                simulation_time=when,
            )
        else:
            n["state"] = "ARRIVED"
            emit(
                s,
                "navigation_arrived",
                "navigation",
                poi_id=segment["poi"]["poi_id"],
                simulation_time=when,
            )
    n["remaining_km"] = sum(seg["remaining_km"] for seg in n["segments"])
    n["progress"] = 1 - n["remaining_km"] / n["route_distance_km"]
