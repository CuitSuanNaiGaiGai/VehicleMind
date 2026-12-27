from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fault:
    target: str
    mode: str
    remaining: int = 1


class FaultInjector:
    """按工具名注入一次性确定性故障。"""

    def __init__(self) -> None:
        self._faults: dict[str, Fault] = {}

    def inject(self, target: str, mode: str, *, count: int = 1) -> None:
        if not target or not mode or type(count) is not int or count < 1:
            raise ValueError("invalid fault injection")
        self._faults[target] = Fault(target, mode, count)

    def pop(self, target: str) -> Fault | None:
        fault = self._faults.get(target)
        if fault is None:
            return None
        if fault.remaining <= 1:
            self._faults.pop(target, None)
        else:
            self._faults[target] = Fault(fault.target, fault.mode, fault.remaining - 1)
        return fault
