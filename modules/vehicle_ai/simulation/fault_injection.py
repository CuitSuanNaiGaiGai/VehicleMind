from __future__ import annotations

import random

from dataclasses import dataclass


@dataclass(frozen=True)
class Fault:
    target: str
    mode: str
    remaining: int = 1
    step: int = 0


class FaultInjector:
    """按工具名注入一次性确定性故障。"""

    def __init__(self, seed: int = 1) -> None:
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self.seed = seed
        self.step = 0
        self._faults: dict[str, Fault] = {}

    def inject(
        self, target: str, mode: str, *, count: int = 1, at_step: int = 0
    ) -> None:
        if (
            not target
            or not mode
            or type(count) is not int
            or count < 1
            or type(at_step) is not int
            or at_step < 0
        ):
            raise ValueError("invalid fault injection")
        self._faults[target] = Fault(target, mode, count, at_step)

    def plan(
        self,
        targets: list[str],
        modes: list[str],
        *,
        count: int,
        start_step: int = 0,
    ) -> list[Fault]:
        if not targets or not modes or type(count) is not int or count < 1:
            raise ValueError("invalid fault plan")
        generator = random.Random(self.seed)
        planned = []
        for offset in range(count):
            fault = Fault(
                generator.choice(targets),
                generator.choice(modes),
                1,
                start_step + offset,
            )
            self._faults[fault.target] = fault
            planned.append(fault)
        return planned

    def advance(self, steps: int = 1) -> None:
        if type(steps) is not int or steps < 0:
            raise ValueError("steps must be a nonnegative integer")
        self.step += steps

    def pop(self, target: str) -> Fault | None:
        fault = self._faults.get(target)
        if fault is None:
            return None
        if fault.step > self.step:
            return None
        if fault.remaining <= 1:
            self._faults.pop(target, None)
        else:
            self._faults[target] = Fault(
                fault.target, fault.mode, fault.remaining - 1, fault.step
            )
        return fault

    def pending(self) -> list[Fault]:
        return sorted(self._faults.values(), key=lambda item: (item.step, item.target))
