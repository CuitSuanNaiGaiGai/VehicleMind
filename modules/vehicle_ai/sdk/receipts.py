"""失败指令收据保留；失败不改变会话版本和设备状态。"""

import json


def record_failure(sdk, name, identifier, fingerprint, result):
    db = sdk._db
    db.execute("BEGIN IMMEDIATE")
    try:
        old = db.execute(
            "SELECT fingerprint,receipt FROM cockpit_commands WHERE session=? AND id=?",
            (sdk.session_id, identifier),
        ).fetchone()
        if old:
            db.execute("COMMIT")
            if old[0] == fingerprint:
                return json.loads(old[1]), None
            return dict(
                success=False,
                message="同一指令标识不能用于不同参数",
                data={},
                error="IDEMPOTENCY_CONFLICT",
            ), None
        _, revision, clock = sdk._load()
        receipt = dict(
            command_id=identifier,
            name=name,
            revision=revision,
            simulation_time=clock,
            status="failed",
            error=result["error"],
        )
        result["data"]["receipt"] = receipt
        event = dict(
            type="command_failed", domain=sdk._catalog[name]["domain"], **receipt
        )
        db.execute(
            "INSERT INTO cockpit_commands VALUES (?,?,?,?)",
            (
                sdk.session_id,
                identifier,
                fingerprint,
                json.dumps(result, ensure_ascii=False),
            ),
        )
        db.execute(
            "INSERT INTO cockpit_events(session,payload) VALUES (?,?)",
            (sdk.session_id, json.dumps(event, ensure_ascii=False)),
        )
        db.execute("COMMIT")
        return result, event
    except BaseException:
        db.execute("ROLLBACK")
        raise
