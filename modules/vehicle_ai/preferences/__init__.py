"""用户偏好持久化和确认门。"""

from modules.vehicle_ai.preferences.manager import UserPreferenceManager
from modules.vehicle_ai.preferences.models import (
    PreferenceConflict,
    PreferenceProposal,
    PreferenceRecord,
)
from modules.vehicle_ai.preferences.store import PreferenceStore

__all__ = [
    "PreferenceConflict",
    "PreferenceProposal",
    "PreferenceRecord",
    "PreferenceStore",
    "UserPreferenceManager",
]
