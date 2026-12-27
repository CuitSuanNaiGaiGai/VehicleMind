"""离线座舱场景的显式请求计划；每一步仍由 LangGraph 调用真实 SDK 工具。"""

from __future__ import annotations

import json
import re


def request_plan(text: str) -> list[tuple[str, dict]]:
    if text.startswith("车机操作："):
        request = json.loads(text.removeprefix("车机操作："))
        if (
            set(request) != {"tool", "arguments"}
            or not isinstance(request["tool"], str)
            or not isinstance(request["arguments"], dict)
        ):
            raise ValueError("车机操作需要工具名和参数对象")
        if request["tool"] == "ingest_perception":
            raise ValueError("感知观测请使用仿真控制台注入")
        if request["tool"] == "start_navigation":
            poi_id = request["arguments"].get("poi_id")
            if not isinstance(poi_id, str) or not poi_id.strip():
                raise ValueError("导航需要有效的地点 ID")
            return [
                ("search_poi", {"query": poi_id}),
                (request["tool"], request["arguments"]),
            ]
        return [(request["tool"], request["arguments"])]
    # 当前没有任务调度器，延时请求必须明确拒绝，避免提前操作。
    if re.search(
        r"(?:[一二两三四五六七八九十百\d]+(?:秒钟?|分钟?|小时|天)(?:之?后|以后)|定时|稍后|待会|等会|明天|今晚|点钟|\d[:：]\d)",
        text,
    ):
        raise ValueError("当前不支持定时车机操作，请到时直接发出操作请求。")
    # 数值只从设备参数槽位提取，避免将时间、序号等数字当作目标值。
    digits = {c: i for i, c in enumerate("零一二三四五六七八九")}

    def slot_number(kind: str):
        value_pattern = r"-?\d+(?:\.\d+)?|[一二三四五六七八九]?十[一二三四五六七八九]?|[零一二两三四五六七八九]"
        match = re.search(
            rf"{kind}(?:设置|调节|调|设置为|设为|调到|调至|到|为|设定为|设置到|调整到|调整为|调整至|设置成|调成|设到|设成|设定到|\s)*\s*({value_pattern})(?![\d零一二两三四五六七八九十百])",
            text,
        )
        if match is None:
            return None
        value = match[1]
        if "十" in value:
            left, right = value.split("十")
            return float(
                (digits[left] if left else 1) * 10 + (digits[right] if right else 0)
            )
        if value == "两":
            return 2.0
        return float(digits[value]) if value in digits else float(value)

    temperature = slot_number("温度")
    volume = slot_number("音量")
    if "除雾" in text or "起雾" in text:
        return [
            ("set_defrost", {"enabled": "关闭" not in text}),
            ("get_climate_status", {}),
        ]
    if "副驾" in text and any(word in text for word in ("冷", "温度", "加热")):
        number = temperature
        plan = []
        comfort_request = "冷" in text and "温度" not in text and "加热" not in text
        if number is not None or comfort_request:
            plan.append(
                (
                    "set_zone_temperature",
                    {
                        "zone": "passenger",
                        "temperature_c": number if number is not None else 26,
                    },
                )
            )
        if "加热" in text or comfort_request:
            turn_off = re.search(
                r"(?:关闭|停止|取消|不要|别)(?:副驾)?(?:座椅)?加热|加热(?:关掉|关闭|取消)",
                text,
            )
            plan.append(
                ("set_seat_heat", {"seat": "passenger", "level": 0 if turn_off else 2})
            )
        plan.append(("get_climate_status", {}))
        return plan
    if "充电站" in text:
        return [
            ("get_energy_status", {}),
            ("search_charging_stations", {}),
            ("plan_route", {"poi_id": "$charger"}),
            ("start_navigation", {"poi_id": "$charger"}),
        ]
    if "服务区" in text or "休息区" in text:
        if any(
            phrase in text for phrase in ("不要导航", "先别导航", "只搜索", "只查询")
        ):
            return [("search_nearby_rest_area", {})]
        return [
            ("search_nearby_rest_area", {}),
            ("start_navigation", {"poi_id": "$rest"}),
        ]
    if "挂断" in text:
        return [("hang_up", {}), ("get_media_status", {})]
    if "接听" in text:
        return [("answer_call", {}), ("get_communication_status", {})]
    if "打电话" in text or "拨打" in text:
        if "家人" not in text and "同事" not in text:
            raise ValueError("请说明给家人还是同事打电话，或先查询联系人。")
        return [
            ("search_contacts", {"query": "家人" if "家人" in text else "同事"}),
            ("place_call", {"contact_id": "$contact"}),
        ]
    if "配置" in text and ("保存" in text or "恢复" in text):
        name = text.replace("保存", "").replace("恢复", "").replace("配置", "").strip()
        if not name:
            raise ValueError("请提供配置名称，例如保存通勤配置。")
        return [
            ("save_profile" if "保存" in text else "restore_profile", {"name": name})
        ]
    if "音乐" in text:
        if any(word in text for word in ("暂停", "关闭", "停止")):
            return [("pause_music", {})]
        if "恢复" in text or "继续" in text:
            return [("resume_media", {})]
        return [
            (
                "play_music",
                {
                    "query": "轻音乐"
                    if "轻" in text
                    else text.replace("播放", "").strip()
                },
            )
        ]
    if "车窗" in text and any(word in text for word in ("打开", "关闭")):
        if "副驾" in text:
            return [
                (
                    "set_window",
                    {"window": "passenger", "position": 100 if "打开" in text else 0},
                )
            ]
        if "驾驶员" not in text and "主驾" not in text:
            raise ValueError("请说明要操作哪个车窗：主驾、副驾、左后或右后。")
        return [("set_driver_window", {"open": "打开" in text})]
    if "温度" in text:
        number = temperature
        return (
            [("set_temperature", {"temperature_c": number})]
            if number is not None
            else [("get_climate_status", {})]
        )
    if "音量" in text:
        number = volume
        return (
            [("set_volume", {"volume": int(number)})]
            if number is not None
            else [("get_media_status", {})]
        )
    if "电量" in text or "续航" in text:
        return [("get_energy_status", {})]
    if "状态" in text or "车况" in text:
        return [("get_vehicle_status", {})]
    if "能力" in text or "接口" in text:
        return [("get_cockpit_capabilities", {})]
    raise ValueError(
        "离线场景支持分区舒适、除雾、补能导航、休息协助、通话、媒体和偏好恢复。也可在 SDK 能力页选择操作；开放式对话请选择 Qwen 或 GLM 新建会话。"
    )


def resolve_arguments(arguments: dict, results: list[dict]) -> dict:
    resolved = dict(arguments)
    for key, value in arguments.items():
        if value not in ("$rest", "$charger", "$contact"):
            continue
        index, field, identity = {
            "$rest": (0, "candidates", "poi_id"),
            "$charger": (1, "results", "poi_id"),
            "$contact": (0, "results", "contact_id"),
        }[value]
        candidates = results[index]["data"][field]
        if not candidates:
            raise ValueError("未找到匹配候选，尚未执行后续操作。")
        resolved[key] = candidates[0][identity]
    return resolved


def summarize(results: list[dict]) -> str:
    last = results[-1]
    if not last["success"]:
        return f"{last['message']}（{last['error']}）。已完成的操作保留，后续操作停止。"
    lines = [f"已完成 {len(results)} 个工具步骤，状态来自模拟车机回读。"]
    data = last["data"]
    observed = data.get("verified_state", data)
    if "battery_percent" in data:
        lines.append(
            f"当前电量 {data['battery_percent']:.1f}%，预计续航 {data['range_km']:.1f} 公里。"
        )
    if "zones" in observed:
        for zone, values in observed["zones"].items():
            label = {"driver": "主驾", "passenger": "副驾", "rear": "后排"}[zone]
            lines.append(
                f"{label}当前 {values['current_temperature_c']:.1f}°C，目标 {values['target_temperature_c']:.1f}°C。"
            )
    if "speed_kmh" in observed:
        lines.append(f"车速 {observed['speed_kmh']} km/h，挡位 {observed['gear']}。")
    if "navigation_state" in data and (
        "receipt" not in data or "destination" in observed
    ):
        lines.append(f"导航状态：{data['navigation_state']}。")
    if "media_playing" in data and ("receipt" not in data or "playing" in observed):
        lines.append(
            f"媒体{'正在播放' if data['media_playing'] else '已暂停'}：{data.get('media_title') or '尚未选择曲目'}。"
        )
    if "receipt" in data:
        lines.append(
            f"执行结果：{data['receipt']['status']}；设备版本 {data['receipt']['revision']}。"
        )
    return "\n".join(lines)
