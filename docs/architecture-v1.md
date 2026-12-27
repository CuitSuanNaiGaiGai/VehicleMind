# Robotics Agent Architecture v1

## 目标

Architecture v1 将当前 VehicleMind 从“语义 Context 加 LLM 工具循环”收敛为可审计的闭环执行系统。

```text
Sensor Adapter
    -> ObservationEnvelope
    -> Versioned World State
    -> Event and Hazard Detection
    -> Task Manager
    -> Task Graph
    -> Typed Skill
    -> Safety Supervisor
    -> Action Lifecycle
    -> Execution Monitor
    -> World State Update
    -> Replanning or Completion
```

LLM 负责理解请求、生成任务候选、选择技能和解释结果。确定性代码负责观测质量、状态合并、技能前置条件、安全策略、确认、动作生命周期、结果验证和失败恢复。

## 现有模块到 v1 的映射

| v1 层 | 复用现有模块 | v1 变化 |
|---|---|---|
| Sensor Adapter | `modules/cabin/perception_service.py`、`modules/driving/perception_service.py`、`modules/vehicle_ai/replay/runner.py` | 所有输入先转换为统一 ObservationEnvelope |
| ObservationEnvelope | `modules/observation.py`、`modules/vehicle_ai/context/quality.py` | 保留来源、时间、序号、模型和置信度，明确无置信度情况 |
| World State | `modules/vehicle_ai/context/models.py`、`context_manager.py` | 新增版本、历史、实体轨迹、冲突和过期源 |
| Event and Hazard | `modules/vehicle_ai/events/` | 从字段变化扩展为 World State 事件和风险事件 |
| Task Manager | `modules/vehicle_ai/agent/task_state.py` | 新增任务级取消、重规划和闭环状态 |
| Task Graph | `modules/vehicle_ai/agent/plan.py`、`plan_flow.py` | 保留旧计划兼容层，新增依赖和步骤状态 |
| Skill Registry | `modules/vehicle_ai/tools/registry.py` | ToolDefinition 保留，增加 SkillDefinition 兼容层 |
| Safety Supervisor | `modules/vehicle_ai/agent/policy.py`、`PendingAction` | 统一前置条件、确认、状态新鲜度和安全停止 |
| Action Lifecycle | `modules/vehicle_ai/agent/action_state.py`、`GraphStorage` | 统一 planned 到 reconciled 的状态和收据 |
| Execution Monitor | `ToolResult`、`observe_tool`、`reconcile` | 统一成功、失败、未知结果和回读 |
| Simulation | `modules/vehicle_ai/sdk/`、`replay/` | 扩展为可注入故障和闭环场景的仿真环境 |

## 模块布局

```text
modules/vehicle_ai/world/
    observation.py
    quality.py
    source.py
    entities.py
    state.py
    store.py
    conflicts.py

modules/vehicle_ai/skills/
    models.py
    registry.py
    preconditions.py
    effects.py
    executor.py

modules/vehicle_ai/action/
    models.py
    lifecycle.py
    monitor.py
    receipts.py

modules/vehicle_ai/safety/
    rules.py
    supervisor.py

modules/vehicle_ai/task/
    models.py
    graph.py
    planner.py
    replanner.py
    executor.py

modules/vehicle_ai/evaluation/closed_loop/
    runner.py
    metrics.py
    report.py
```

## 设计原则

### 观测必须保留来源

每个观测都必须包含 source、capture timestamp、receive timestamp、sequence、validity、quality reason 和可用的 confidence。底层没有可靠置信度时记录 `None`，不生成伪置信度。

### 状态必须版本化

每次有效状态合并产生递增 `world_version`。状态更新不能依赖简单的最后写入覆盖。合并需要考虑来源、时间戳、序号和置信度，并把无法消解的分歧记录为 StateConflict。

### 动作必须可验证

写动作必须绑定 action_id、幂等键、canonical parameters、world_version 和 expiration。确认凭据和执行结果都必须能追溯到具体动作。

### LLM 不拥有执行权限

LLM 只能提出技能调用。Skill Registry、Safety Supervisor 和 Action Executor 共同决定动作是否可以执行。

### 失败必须显式结束或重规划

工具异常、未知结果、过期状态和安全拒绝不能通过自然语言掩盖。每个失败都必须进入 failed、outcome_unknown、safe_stop 或 replanning 状态。

## 当前阶段不引入的框架

v1 保持 Python、LangGraph、SQLite、现有感知服务、Cockpit SDK 和回放评测。ROS 2、VLA、CARLA 和行为树留到真实硬件、复杂多进程通信、三维真值或任务分支复杂度确实需要时再评估。
