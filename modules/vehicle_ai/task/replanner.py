from __future__ import annotations

from copy import deepcopy

from modules.vehicle_ai.task.models import Task, TaskStep, TaskStepStatus, TaskStatus


class TaskReplanner:
    """在恢复预算内替换失败步骤。"""

    def replan_step(
        self,
        task: Task,
        *,
        failed_step_id: str,
        replacement: TaskStep,
        reason: str,
    ) -> Task:
        if task.recovery_count >= task.recovery_budget:
            task.status = TaskStatus.SAFE_STOPPED
            task.reason = "RECOVERY_BUDGET_EXCEEDED"
            return task
        failed = task.step(failed_step_id)
        failed.status = TaskStepStatus.FAILED
        failed.failure_reason = reason
        failed.replaced_by = replacement.step_id
        task.recovery_count += 1
        task.steps.append(deepcopy(replacement))
        task.status = TaskStatus.PLANNED
        task.current_step = None
        task.reason = "REPLANNED"
        return task
