from __future__ import annotations

from dataclasses import dataclass
from tempfile import TemporaryDirectory

from modules.vehicle_ai.evaluation.closed_loop.runner import ClosedLoopRunner
from modules.vehicle_ai.events.events import EventPriority, EventType, VehicleEvent
from modules.vehicle_ai.mission import (
    MissionManager,
    MissionStatus,
    MissionStore,
    ProactiveMissionAgent,
)
from modules.vehicle_ai.mission.policies import MissionProposal
from modules.vehicle_ai.world import WorldStateStore


@dataclass
class MissionEvalResult:
    scenario_id: str
    passed: bool
    details: dict


class MissionScenarioRunner:
    """运行 v1.2 Mission 生命周期的确定性评测。"""

    def _event(self) -> VehicleEvent:
        return VehicleEvent(
            type=EventType.HIGH_RISK_DETECTED,
            priority=EventPriority.CRITICAL,
            source="cabin_perception",
            message="疲劳风险",
            data={"risk": "HIGH"},
        )

    def run_all(self) -> list[MissionEvalResult]:
        results = []
        results.append(self._proactive("M01"))
        results.append(self._accept("M02"))
        results.append(self._reject("M03"))
        results.append(self._persist("M04"))
        results.append(self._pause_resume("M05"))
        results.append(self._cancel("M06"))
        results.append(self._world_change("M07"))
        results.append(self._closed_loop("M08", "R04"))
        results.append(self._closed_loop("M09", "R08"))
        results.append(self._closed_loop("M10", "R03"))
        results.append(self._duplicate("M11"))
        results.append(self._task_continue("M12"))
        return results

    @staticmethod
    def _result(scenario_id: str, passed: bool, **details) -> MissionEvalResult:
        return MissionEvalResult(scenario_id, passed, details)

    def _manager(self):
        store = MissionStore()
        return store, MissionManager(store, WorldStateStore())

    def _proactive(self, scenario_id: str):
        store, manager = self._manager()
        try:
            mission = ProactiveMissionAgent(manager).on_event(self._event())
            return self._result(
                scenario_id,
                mission is not None and mission.status is MissionStatus.PROPOSED,
                mission_id=mission.mission_id if mission else None,
            )
        finally:
            store.close()

    def _accept(self, scenario_id: str):
        store, manager = self._manager()
        try:
            mission = manager.create_proposal(
                MissionProposal("RestStopMission", "休息", 100, "疲劳")
            )
            accepted = manager.accept(mission.mission_id)
            return self._result(scenario_id, accepted.status is MissionStatus.RUNNING)
        finally:
            store.close()

    def _reject(self, scenario_id: str):
        store, manager = self._manager()
        try:
            mission = ProactiveMissionAgent(manager).on_event(self._event())
            cancelled = manager.cancel(mission.mission_id)
            return self._result(
                scenario_id, cancelled.status is MissionStatus.CANCELLED
            )
        finally:
            store.close()

    def _persist(self, scenario_id: str):
        with TemporaryDirectory() as directory:
            database = f"{directory}/missions.sqlite3"
            store = MissionStore(database)
            manager = MissionManager(store, WorldStateStore())
            try:
                mission = ProactiveMissionAgent(manager).on_event(self._event())
                mission_id = mission.mission_id
            finally:
                store.close()
            reopened = MissionStore(database)
            try:
                loaded = reopened.get(mission_id)
                return self._result(
                    scenario_id,
                    loaded is not None and loaded.task_id is not None,
                    task_id=loaded.task_id if loaded else None,
                )
            finally:
                reopened.close()

    def _pause_resume(self, scenario_id: str):
        store, manager = self._manager()
        try:
            mission = manager.create_proposal(
                MissionProposal("RestStopMission", "休息", 100, "疲劳")
            )
            manager.accept(mission.mission_id)
            manager.pause(mission.mission_id)
            resumed = manager.resume(mission.mission_id)
            return self._result(scenario_id, resumed.status is MissionStatus.RUNNING)
        finally:
            store.close()

    def _cancel(self, scenario_id: str):
        return self._reject(scenario_id)

    def _world_change(self, scenario_id: str):
        store, manager = self._manager()
        try:
            mission = manager.create_proposal(
                MissionProposal("RestStopMission", "休息", 100, "疲劳")
            )
            manager.accept(mission.mission_id)
            manager.world_store.mark_source_stale("vehicle_state")
            blocked = manager.resume(mission.mission_id)
            return self._result(
                scenario_id, blocked.status is MissionStatus.WAITING_USER
            )
        finally:
            store.close()

    def _closed_loop(self, scenario_id: str, closed_loop_id: str):
        from modules.vehicle_ai.evaluation.closed_loop.scenarios import load_scenarios

        scenario = next(
            item for item in load_scenarios() if item.scenario_id == closed_loop_id
        )
        result = ClosedLoopRunner().run(scenario)
        return self._result(scenario_id, result.passed, source=closed_loop_id)

    def _duplicate(self, scenario_id: str):
        store, manager = self._manager()
        try:
            proactive = ProactiveMissionAgent(manager)
            first = proactive.on_event(self._event())
            second = proactive.on_event(self._event())
            return self._result(scenario_id, first is not None and second is None)
        finally:
            store.close()

    def _task_continue(self, scenario_id: str):
        store, manager = self._manager()
        try:
            mission = ProactiveMissionAgent(manager).on_event(self._event())
            response = manager.handle_text("接受建议")
            current = manager.get(mission.mission_id) if mission is not None else None
            return self._result(
                scenario_id,
                current is not None
                and current.status is MissionStatus.RUNNING
                and "已接受" in response,
            )
        finally:
            store.close()
