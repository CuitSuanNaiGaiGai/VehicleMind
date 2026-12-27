"""分区送风、来电接听、消息草稿及本地乘员身份。"""

from copy import deepcopy
from .operations import SDKError, contact, parked, require


def execute_extension(s, name, a):
    if name == "set_air_direction":
        s["climate"]["zones"][a["zone"]]["air_direction"] = a["direction"]
    elif name == "answer_call":
        call = s["communication"]["call"]
        require(
            call and call["state"] == "ringing", "INVALID_STATE", "当前没有待接来电"
        )
        call["state"] = "active"
    elif name in {"draft_message", "send_message"}:
        comm = s["communication"]
        item = dict(
            message_id="message_" + str(comm["next_message_id"]),
            contact=contact(a["contact_id"]),
            text=a["text"],
            direction="outgoing",
            status="draft" if name == "draft_message" else "sent",
        )
        comm["next_message_id"] += 1
        comm["messages"] = (comm["messages"] + [item])[-100:]
        return deepcopy(item)
    elif name == "send_draft":
        matches = [
            m
            for m in s["communication"]["messages"]
            if m["message_id"] == a["message_id"]
        ]
        require(matches, "NOT_FOUND", "草稿不存在")
        require(matches[0]["status"] == "draft", "INVALID_STATE", "该消息已经发送")
        matches[0]["status"] = "sent"
        return deepcopy(matches[0])
    elif name in {"switch_user", "assign_occupant"}:
        p = s["profile"]
        require(
            any(u["user_id"] == a["user_id"] for u in p["users"]),
            "NOT_FOUND",
            "用户不存在",
        )
        seat = "driver" if name == "switch_user" else a["seat"]
        if seat == "driver":
            parked(s)
            p["current_user_id"] = a["user_id"]
        for occupied, user in p["occupants"].items():
            if user == a["user_id"]:
                if occupied == "driver":
                    parked(s)
                    if seat != "driver":
                        p["current_user_id"] = None
                p["occupants"][occupied] = None
        p["occupants"][seat] = a["user_id"]
    else:
        raise SDKError("UNSUPPORTED_CAPABILITY", "不支持的扩展能力")
    return {}
