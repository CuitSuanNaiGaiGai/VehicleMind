from __future__ import annotations

from modules.vehicle_ai.task.models import Task, TaskStep, TaskStepStatus


class TaskGraph:
    """对 Task 的步骤依赖执行确定性校验。"""

    def __init__(self, task: Task) -> None:
        self.task = task
        self.validate()

    def validate(self) -> None:
        ids = [step.step_id for step in self.task.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("task step ids must be unique")
        known = set(ids)
        for step in self.task.steps:
            if set(step.depends_on) - known:
                raise ValueError(f"step {step.step_id} has unknown dependency")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(step_id: str) -> None:
            if step_id in visiting:
                raise ValueError("task graph contains a cycle")
            if step_id in visited:
                return
            visiting.add(step_id)
            for dependency in self.task.step(step_id).depends_on:
                visit(dependency)
            visiting.remove(step_id)
            visited.add(step_id)

        for step_id in ids:
            visit(step_id)

    def ready_steps(self) -> list[TaskStep]:
        ready: list[TaskStep] = []
        for step in self.task.steps:
            if step.status is not TaskStepStatus.PENDING:
                continue
            dependencies = [self.task.step(item) for item in step.depends_on]
            if all(item.status is TaskStepStatus.SUCCEEDED for item in dependencies):
                ready.append(step)
        return ready

    def complete(self) -> bool:
        return bool(self.task.steps) and all(
            step.status in {TaskStepStatus.SUCCEEDED, TaskStepStatus.SKIPPED}
            or (step.status is TaskStepStatus.FAILED and step.replaced_by is not None)
            for step in self.task.steps
        )
