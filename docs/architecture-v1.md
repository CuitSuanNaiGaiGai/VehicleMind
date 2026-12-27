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

## 正常 LangGraph 对话路径

普通对话的高风险和技能调用现在优先经过以下链路。

```text
LLM tool call
    -> ToolNodes
    -> VehicleAgent.execute_robotics_tool
    -> TaskGraphExecutor
    -> SkillRegistry
    -> SafetySupervisor
    -> ActionLifecycleStore
    -> SkillExecutor
    -> ToolRegistry compatibility backend
    -> ExecutionMonitor
    -> WorldStateStore
```

PendingAction 继续作为用户确认和 LangGraph interrupt 的外部接口。确认恢复时，`VehicleAgent._confirm_pending_business` 优先查找 v1 动作记录，并使用同一个 TaskGraph、SkillExecutor、ActionLifecycle 和 ExecutionMonitor 完成执行。没有 v1 依赖的旧测试或独立构造路径才会回退到原有 ToolRegistry 入口。

旧 ToolRegistry 入口也注册了 SafetySupervisor guard。直接调用 ToolRegistry 时，安全判断仍然先于 handler 执行。SkillExecutor 已经通过 SafetySupervisor 检查时使用内部 checked 标志，避免重复执行同一套规则。

## 正常对话上下文

`build_context_message` 继续生成兼容的 ContextManager 投影，同时优先追加 `CURRENT WORLD STATE`。World State 片段包含：

- `world_version`
- driver、vehicle、road 和 navigation
- road_entities
- stale_sources
- invalid_sources
- active_events
- conflicts
- 字段级 source、sequence、timestamp_ms 和 confidence

ContextManager 仍用于兼容旧 Prompt 和旧评测。WorldStateStore 是 v1 事实来源，当前还没有删除旧投影。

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

## Mission-Centric v1.2

v1.2 在闭环执行器之上增加持久化 Mission 层。

```text
EventBus
    -> MissionEventPolicy
    -> ProactiveMissionAgent
    -> MissionManager
    -> MissionStore(SQLite)
    -> TaskGraph
```

Mission 是跨轮次的任务容器，保存 mission_id、mission_type、goal、status、priority、task_id、trigger_event_id、recovery_budget、user_intervention_required 和 metadata。每次状态变化都写入 MissionTimeline。

当前主动策略包括：

- `HIGH_RISK_DETECTED` 创建 `RestStopMission` 提案
- 相同类型的活动 Mission 去重
- 用户接受后进入 RUNNING
- 用户可以暂停、恢复、取消和查看当前任务
- 恢复前重新检查 WorldState stale_sources

Mission 不直接调用工具。接受后的任务仍然要经过 TaskGraph、SkillRegistry、SafetySupervisor、ActionLifecycle 和 ExecutionMonitor。

## UserPreference

UserPreference 使用与 Mission 和 ActionLifecycle 相同的 SQLite checkpoint 文件。解析到的偏好先写入待确认候选表，只有相同 conversation_id 下收到明确确认后，才写入偏好表。

```text
用户表达偏好
    -> PreferenceProposal
    -> 等待明确确认
    -> PreferenceStore(SQLite)
    -> candidate(key, default)
    -> Task/Mission 参数候选
```

当前支持常用温度、常用风量、空调开关、媒体来源和主动建议开关。每条记录保留 source、updated_at_ms、expires_at_ms 和 conversation_id。覆盖同一 key 的不同确认值时保留 PreferenceConflict。过期偏好不会返回给候选参数查询，删除操作会移除候选。

偏好不会直接调用工具，也不会改变 SafetySupervisor 的判断。它只能为上层任务提供候选参数，最终参数仍需经过 TaskGraph、SkillRegistry、SafetySupervisor 和现有确认机制。当前温度偏好还没有绑定到未合并的 ComfortMission 分支，后续在该 PR 合并后接入其目标温度候选选择。
