from __future__ import annotations

from modules.vehicle_ai.mission.models import MissionStatus


MISSION_TRANSITIONS: dict[MissionStatus, set[MissionStatus]] = {
    MissionStatus.CREATED: {MissionStatus.PROPOSED, MissionStatus.CANCELLED},
    MissionStatus.PROPOSED: {
        MissionStatus.ACCEPTED,
        MissionStatus.CANCELLED,
        MissionStatus.EXPIRED,
    },
    MissionStatus.ACCEPTED: {
        MissionStatus.RUNNING,
        MissionStatus.PAUSED,
        MissionStatus.CANCELLED,
    },
    MissionStatus.RUNNING: {
        MissionStatus.PAUSED,
        MissionStatus.BLOCKED,
        MissionStatus.WAITING_USER,
        MissionStatus.RECOVERING,
        MissionStatus.SUCCEEDED,
        MissionStatus.FAILED,
        MissionStatus.CANCELLED,
        MissionStatus.EXPIRED,
    },
    MissionStatus.PAUSED: {
        MissionStatus.RUNNING,
        MissionStatus.WAITING_USER,
        MissionStatus.CANCELLED,
        MissionStatus.EXPIRED,
    },
    MissionStatus.BLOCKED: {
        MissionStatus.RUNNING,
        MissionStatus.WAITING_USER,
        MissionStatus.FAILED,
        MissionStatus.CANCELLED,
    },
    MissionStatus.WAITING_USER: {
        MissionStatus.WAITING_USER,
        MissionStatus.RUNNING,
        MissionStatus.RECOVERING,
        MissionStatus.SUCCEEDED,
        MissionStatus.FAILED,
        MissionStatus.CANCELLED,
    },
    MissionStatus.RECOVERING: {
        MissionStatus.RUNNING,
        MissionStatus.WAITING_USER,
        MissionStatus.SUCCEEDED,
        MissionStatus.FAILED,
        MissionStatus.CANCELLED,
    },
    MissionStatus.SUCCEEDED: set(),
    MissionStatus.FAILED: set(),
    MissionStatus.CANCELLED: set(),
    MissionStatus.EXPIRED: set(),
}
